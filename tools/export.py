import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
import gguf
import numpy as np


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weight(tensors, name, shape):
    tensor = tensors[name]
    if tuple(reversed(tensor.shape.tolist())) != shape:
        raise ValueError(f"{name} has unexpected shape {tensor.shape}")
    values = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
    return values.reshape(shape).astype(np.float16).reshape(*shape, 1, 1)


def program(tensors, block, dim, tile, kind):
    prefix = f"dit.blk.{block}."
    if kind == "qkvg":
        weights = np.concatenate(
            [weight(tensors, prefix + name, (dim, dim))
             for name in ("attn_q", "attn_k", "attn_v", "attn_gate")], axis=0)

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, dim, 1, tile), dtype=types.fp16)],
                    opset_version=ct.target.iOS18)
        def result(x):
            return mb.conv(x=x, weight=weights, name="y")
    else:
        hidden = int(tensors[prefix + "ffn_gate"].shape[1])
        gate_weight = weight(tensors, prefix + "ffn_gate", (hidden, dim))
        up_weight = weight(tensors, prefix + "ffn_up", (hidden, dim))
        down_weight = weight(tensors, prefix + "ffn_down", (dim, hidden))

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, dim, 1, tile), dtype=types.fp16)],
                    opset_version=ct.target.iOS18)
        def result(x):
            gate = mb.conv(x=x, weight=gate_weight)
            up = mb.conv(x=x, weight=up_weight)
            activated = mb.mul(x=mb.mul(x=gate, y=mb.sigmoid(x=gate)), y=up)
            return mb.conv(x=activated, weight=down_weight, name="y")
    return result


def export(source, destination, tile):
    reader = gguf.GGUFReader(str(source))
    flow = reader.fields["irodori-tts.flow"].contents()
    if tile is None:
        tile = 128 if flow == "meanflow" else 192
    if not 4 <= tile <= 2048:
        raise ValueError("tile must be between 4 and 2048")
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    manifest = {
        "version": 1,
        "sha256": file_hash(source),
        "flow": flow,
        "layers": int(reader.fields["irodori-tts.dit.num_layers"].contents()),
        "dim": int(reader.fields["irodori-tts.dit.dim"].contents()),
        "tile": tile,
    }
    if manifest["flow"] not in ("meanflow", "rf_velocity"):
        raise ValueError("only MeanFlow and rectified flow models are supported")
    names = [f"{kind}_{block}" for block in range(manifest["layers"])
             for kind in ("qkvg", "ffn")]
    if destination.exists():
        existing = json.loads((destination / "manifest.json").read_text())
        if existing == manifest and all((destination / f"{name}.mlmodelc").is_dir() for name in names):
            print(f"already exported {destination}", flush=True)
            return
        raise ValueError(f"{destination} exists with different or incomplete contents")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        output = Path(temporary) / "bundle"
        output.mkdir()
        for block in range(manifest["layers"]):
            for kind in ("qkvg", "ffn"):
                name = f"{kind}_{block}"
                model = ct.convert(
                    program(tensors, block, manifest["dim"], tile, kind),
                    source="milinternal", convert_to="mlprogram",
                    minimum_deployment_target=ct.target.iOS18,
                    compute_precision=ct.precision.FLOAT16, skip_model_load=True)
                package = Path(temporary) / f"{name}.mlpackage"
                model.save(str(package))
                subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(output)], check=True)
                if not (output / f"{name}.mlmodelc").is_dir():
                    raise RuntimeError(f"compiler did not produce {name}.mlmodelc")
                print(f"compiled {source.stem} {name}", flush=True)
                shutil.rmtree(package)
                del model
                gc.collect()
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(destination)
    print(f"exported {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Export Irodori DiT projections for Core ML.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tile", type=int, help="rows per prediction (MF 128, v5 192)")
    arguments = parser.parse_args()
    export(arguments.model, arguments.output or arguments.model.with_suffix(".ane"), arguments.tile)


if __name__ == "__main__":
    main()
