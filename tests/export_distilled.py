"""Compare the converted decoder with the published FP32 architecture.

Requires PyTorch in addition to the exporter dependencies.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import coremltools as ct
import numpy as np
import torch
from torch import nn
from export_distilled import load_weights


def reference(weights, sample_rate):
    class Snake(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.alpha = nn.Parameter(torch.ones(1, channels, 1))

        def forward(self, x):
            return (
                x
                + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).square()
            )

    class Residual(nn.Module):
        def __init__(self, c, d):
            super().__init__()
            self.layers = nn.Sequential(
                Snake(c),
                nn.Conv1d(c, c, 7, padding=3 * d, dilation=d),
                Snake(c),
                nn.Conv1d(c, c, 1),
            )

        def forward(self, x):
            return x + self.layers(x)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            width = weights["intro.weight"].shape[0]
            self.projection = nn.Conv1d(32, 1024, 1)
            self.intro = nn.Conv1d(1024, width, 7, padding=3)
            self.blocks = nn.ModuleList()
            for i, s in enumerate((12, 10, 4 if sample_rate == 24000 else 8, 2)):
                before, after = width // 2**i, width // 2 ** (i + 1)
                self.blocks.append(
                    nn.Sequential(
                        Snake(before),
                        nn.ConvTranspose1d(
                            before, after, 2 * s, stride=s, padding=s // 2
                        ),
                        *(Residual(after, d) for d in (1, 3, 9)),
                    )
                )
            self.post = nn.Sequential(
                Snake(width // 16), nn.Conv1d(width // 16, 1, 7, padding=3), nn.Tanh()
            )

        def forward(self, x):
            x = self.intro(self.projection(x))
            for block in self.blocks:
                x = block(x)
            return self.post(x)

    model = Decoder().eval()
    model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    return model


def check(source, bundle):
    torch.set_num_threads(2)
    manifest = json.loads((bundle / "manifest.json").read_text())
    model = ct.models.CompiledMLModel(
        str(bundle / "decoder.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE
    )
    full = ct.models.CompiledMLModel(
        str(bundle / manifest["full_model"]), compute_units=ct.ComputeUnit.CPU_AND_NE
    )
    ref = reference(load_weights(source / "model.safetensors"), manifest["sample_rate"])
    rng = np.random.default_rng(42)
    tile, halo, hop = manifest["tile"], manifest["halo"], manifest["hop"]
    results = []
    for length in (1, 7, 24, 32, 33, 64, 91):
        latent = rng.normal(0, 0.5, (1, 32, length)).astype(np.float32)
        with torch.no_grad():
            expected = ref(torch.from_numpy(latent)).numpy().reshape(-1)
        actual = np.zeros(length * hop, dtype=np.float32)
        start = 0
        while start < length:
            window = 0 if start == 0 else min(length - tile, start - halo)
            end = length if window + tile >= length else window + tile - halo
            count = min(tile, length - window)
            x = np.zeros((1, 32, 1, tile), dtype=np.float16)
            x[0, :, 0, :count] = latent[0, :, window : window + count]
            selected = full if count == tile else model
            y = selected.predict({"x": x, "length": np.array([count], dtype=np.int32)})[
                "y"
            ].reshape(-1)
            actual[start * hop : end * hop] = y[
                (start - window) * hop : (end - window) * hop
            ]
            start = end
        error = actual - expected
        snr = float(
            10
            * np.log10(
                np.sum(expected.astype(np.float64) ** 2)
                / np.sum(error.astype(np.float64) ** 2)
            )
        )
        results.append(
            dict(frames=length, snr_db=snr, max_error=float(np.max(np.abs(error))))
        )
        print(results[-1], flush=True)
        assert np.isfinite(actual).all() and snr > 25, results[-1]
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("bundle", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = check(a.source, a.bundle)
    if a.output:
        a.output.write_text(json.dumps(result, indent=2) + "\n")
