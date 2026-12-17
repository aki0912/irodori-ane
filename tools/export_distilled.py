"""Export DeNA's distilled DACVAE decoder as a masked fixed-window Core ML graph."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import numpy as np

from export_codec import quantize_conv_weight

TILE = 32
HALO = 8
SOURCE_HASHES = {
    (384, 24000): "a98f9ec9cfe69da02fd3bd514d5e0d84deabd20798e9bcdff5a2685dbf72992e",
    (768, 24000): "e641adf608fa26b55074c3eea7e713e8987d0cd1d5ce23e46b74f823033ba28d",
}


def load_weights(path):
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + size])
    result = {}
    for name, item in header.items():
        if name == "__metadata__":
            continue
        dtype = {"F32": "<f4", "F16": "<f2"}[item["dtype"]]
        first, last = item["data_offsets"]
        result[name] = (
            np.frombuffer(raw[8 + size + first : 8 + size + last], dtype=dtype)
            .reshape(item["shape"])
            .astype(np.float32)
        )
    return result


def decoder_program(weights, sample_rate, tile=TILE, masked=True, quantize=False):
    strides = (12, 10, 4 if sample_rate == 24000 else 8, 2)

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, 32, 1, tile), dtype=types.fp16),
            mb.TensorSpec(shape=(1,), dtype=types.int32),
        ],
        opset_version=ct.target.iOS18,
    )
    def program(x, length):
        scale = 1

        def mask(value):
            if not masked:
                return value
            valid = mb.less(
                x=np.arange(tile * scale, dtype=np.int32).reshape(1, 1, 1, -1),
                y=mb.mul(x=length, y=np.int32(scale)),
            )
            return mb.mul(x=value, y=mb.cast(x=valid, dtype="fp16"))

        def weight(name):
            return weights[name].astype(np.float16)

        def snake(value, name):
            alpha = weight(name + ".alpha").reshape(1, -1, 1, 1)
            wave = mb.sin(x=mb.mul(x=value, y=alpha))
            return mask(
                mb.add(
                    x=value,
                    y=mb.mul(
                        x=mb.mul(x=wave, y=wave),
                        y=(1 / (alpha.astype(np.float32) + 1e-9)).astype(np.float16),
                    ),
                )
            )

        def conv_weight(w):
            # Keep the final mono projection in FP16, as for the 48 kHz codec.
            return quantize_conv_weight(w) if quantize and w.shape[0] > 1 else w

        def conv(value, name, dilation=1):
            w = weight(name + ".weight")[:, :, None, :]
            pad = (w.shape[-1] - 1) * dilation // 2
            return mask(
                mb.conv(
                    x=value,
                    weight=conv_weight(w),
                    bias=weight(name + ".bias"),
                    pad_type="custom",
                    pad=[0, 0, pad, pad],
                    dilations=[1, dilation],
                )
            )

        def up(value, name, stride):
            nonlocal scale
            w = weight(name + ".weight")
            ci, co, taps = w.shape
            phase = np.zeros((co, stride, ci, 3), dtype=np.float16)
            for r in range(stride):
                for offset in (-1, 0, 1):
                    tap = r + stride // 2 - offset * stride
                    if 0 <= tap < taps:
                        phase[:, r, :, offset + 1] = w[:, :, tap].T
            width = tile * scale
            value = mb.conv(
                x=value,
                weight=conv_weight(phase.reshape(co * stride, ci, 1, 3)),
                bias=np.repeat(weight(name + ".bias"), stride),
                pad_type="custom",
                pad=[0, 0, 1, 1],
            )
            value = mb.reshape(x=value, shape=[1, co, stride, width])
            value = mb.transpose(x=value, perm=[0, 1, 3, 2])
            scale *= stride
            return mask(mb.reshape(x=value, shape=[1, co, 1, tile * scale]))

        hidden = conv(mask(x), "projection")
        hidden = conv(hidden, "intro")
        for i, stride in enumerate(strides):
            prefix = f"blocks.{i}"
            hidden = up(snake(hidden, prefix + ".0"), prefix + ".1", stride)
            for unit, dilation in enumerate((1, 3, 9)):
                residual = prefix + f".{unit + 2}.layers"
                branch = conv(snake(hidden, residual + ".0"), residual + ".1", dilation)
                branch = conv(snake(branch, residual + ".2"), residual + ".3")
                hidden = mask(mb.add(x=hidden, y=branch))
        hidden = conv(snake(hidden, "post.0"), "post.1")
        return mb.tanh(x=hidden, name="y")

    return program


def export(source, destination, weights="fp16"):
    if weights not in ("fp16", "int8"):
        raise ValueError("weights must be fp16 or int8")
    config = json.loads((source / "config.json").read_text())
    sample_rate = config["sample_rate"]
    checkpoint = source / "model.safetensors"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != SOURCE_HASHES.get((config["width"], sample_rate)):
        raise ValueError(
            "checkpoint or configuration differs from the published DeNA 24 kHz decoder"
        )
    tensors = load_weights(checkpoint)
    if not all(np.isfinite(value).all() for value in tensors.values()):
        raise ValueError("checkpoint contains non-finite weights")
    width = tensors["intro.weight"].shape[0]
    manifest = dict(
        version=1,
        type="distilled_codec",
        sample_rate=sample_rate,
        tile=TILE,
        halo=HALO,
        hop=sample_rate // 25,
        width=width,
        model="decoder.mlmodelc",
        full_model="decoder_full.mlmodelc",
        weight_precision=weights,
        source_sha256=digest,
    )
    if destination.exists():
        if json.loads((destination / "manifest.json").read_text()) == manifest and all(
            (destination / manifest[key]).is_dir() for key in ("model", "full_model")
        ):
            print(f"already exported {destination}")
            return
        raise ValueError(f"{destination} already exists with different contents")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".distilled-"
    ) as temporary:
        output = Path(temporary) / "bundle"
        output.mkdir()
        for name, masked in (("decoder", True), ("decoder_full", False)):
            model = ct.convert(
                decoder_program(tensors, sample_rate, masked=masked, quantize=weights == "int8"),
                source="milinternal",
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=ct.precision.FLOAT16,
                skip_model_load=True,
            )
            package = Path(temporary) / (name + ".mlpackage")
            model.save(str(package))
            subprocess.run(
                ["xcrun", "coremlcompiler", "compile", str(package), str(output)],
                check=True,
            )
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(destination)
    print(f"exported {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", choices=["fp16", "int8"], default="fp16")
    args = parser.parse_args()
    export(args.source, args.output, args.weights)
