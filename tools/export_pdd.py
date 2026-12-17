"""Replace the v5 DiT with official DeNA PDD weights, preserving shared GGUF tensors."""

import argparse
import hashlib
import json
import re
import struct
import tempfile
from pathlib import Path

import gguf
import numpy as np


def source_name(name):
    if name.startswith("dit.cond."):
        return f"cond_module.{int(name.rsplit('.', 1)[1]) * 2}.weight"
    if not name.startswith("dit.blk."):
        return name.removeprefix("dit.") + (".weight" if name == "dit.out_norm" else "")
    _, _, block, tail = name.split(".", 3)
    simple = {
        "attn_q": "attention.wq.weight",
        "attn_k": "attention.wk.weight",
        "attn_v": "attention.wv.weight",
        "attn_o": "attention.wo.weight",
        "attn_gate": "attention.gate.weight",
        "q_norm": "attention.q_norm.weight",
        "k_norm": "attention.k_norm.weight",
        "ffn_gate": "mlp.w1.weight",
        "ffn_down": "mlp.w2.weight",
        "ffn_up": "mlp.w3.weight",
    }
    if tail in simple:
        tail = simple[tail]
    elif re.fullmatch(r"attn_[kv]_(text|speaker|caption|style|prefix)", tail):
        _, kv, kind = tail.split("_")
        kind = {"caption": "voice", "prefix": "latent"}.get(kind, kind)
        tail = f"attention.w{kv}_{kind}.weight"
    else:
        match = re.fullmatch(
            r"(attn|ffn)_ada\.(shift|scale|gate)\.(down|up)(?:\.(weight|bias))?", tail
        )
        if not match:
            raise ValueError(f"unmapped tensor {name}")
        layer, operation, direction, suffix = match.groups()
        layer = {"attn": "attention_adaln", "ffn": "mlp_adaln"}[layer]
        tail = f"{layer}.{operation}_{direction}.{suffix or 'weight'}"
    return f"blocks.{block}.{tail}"


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        with self.path.open("rb") as stream:
            self.offset = 8 + struct.unpack("<Q", stream.read(8))[0]
            self.header = json.loads(stream.read(self.offset - 8))
        for key, item in self.header.items():
            if (
                key != "__metadata__"
                and self.offset + item["data_offsets"][1] > self.path.stat().st_size
            ):
                raise ValueError("truncated safetensors file")

    def tensor(self, name):
        info = self.header[name]
        if info["dtype"] != "F32":
            raise ValueError(f"{name} must be F32")
        return np.memmap(
            self.path,
            dtype="<f4",
            mode="r",
            offset=self.offset + info["data_offsets"][0],
            shape=tuple(info["shape"]),
        )


def _convert(base, checkpoint, output, steps):
    checkpoint = Checkpoint(checkpoint)
    reader = gguf.GGUFReader(base)
    if reader.fields["irodori-tts.flow"].contents() != "rf_velocity":
        raise ValueError("base must be the v5 rectified-flow GGUF")
    writer = gguf.GGUFWriter(output, "irodori-tts")
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        value = field.contents()
        if key == "general.name":
            value = f"Irodori-TTS-v5-Small-PDD-{steps}step"
        elif key == "irodori-tts.sampler.default_steps":
            value = steps
        writer.add_key_value(
            key,
            value,
            field.types[0],
            field.types[-1] if len(field.types) > 1 else None,
        )
    writer.add_uint32("irodori-tts.pdd_steps", steps)
    writer.add_string(
        "irodori-tts.pdd_source", f"dena-ai/Irodori-TTS-v5-Small-PDD-{steps}step"
    )
    replacements = {}
    for tensor in reader.tensors:
        shape = tuple(reversed(tensor.shape.tolist()))
        if tensor.name.startswith("dit."):
            key = source_name(tensor.name)
            value = checkpoint.tensor(key)
            if tensor.name in ("dit.out_proj.weight", "dit.out_proj.bias"):
                shape = (shape[0] * steps, *shape[1:])
            if tuple(value.shape) != shape or not np.isfinite(value).all():
                raise ValueError(
                    f"{key}: invalid shape or non-finite weights, expected {shape}, got {value.shape}"
                )
            replacements[tensor.name] = key
            dtype = tensor.tensor_type
            if dtype not in (
                gguf.GGMLQuantizationType.F32,
                gguf.GGMLQuantizationType.Q8_0,
            ):
                raise ValueError(f"unsupported base quantization {dtype}")
            size = (
                value.size * 4
                if dtype == gguf.GGMLQuantizationType.F32
                else value.size // 32 * 34
            )
            writer.add_tensor_info(
                tensor.name, shape, np.dtype("float32"), size, raw_dtype=dtype
            )
        else:
            writer.add_tensor_info(
                tensor.name,
                shape,
                np.dtype("float32"),
                tensor.data.nbytes,
                raw_dtype=tensor.tensor_type,
            )
    expected = {
        key
        for key in checkpoint.header
        if key.startswith(
            ("blocks.", "cond_module.", "in_proj.", "out_proj.", "out_norm.")
        )
    }
    if set(replacements.values()) != expected:
        raise ValueError(
            f"checkpoint DiT coverage mismatch {expected.symmetric_difference(replacements.values())}"
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in reader.tensors:
        if tensor.name in replacements:
            data = np.asarray(checkpoint.tensor(replacements[tensor.name]))
            data = gguf.quants.quantize(data, tensor.tensor_type)
        else:
            data = tensor.data
        writer.write_tensor_data(data)
    writer.close()
    result = gguf.GGUFReader(output)
    for tensor, actual in zip(reader.tensors, result.tensors):
        if tensor.name not in replacements and not np.array_equal(
            tensor.data, actual.data
        ):
            raise ValueError(f"copied tensor changed: {tensor.name}")
    print(
        f"{Path(output).name}: {len(replacements)} DiT tensors replaced, shared tensors verified"
    )


def convert(base, checkpoint, output, steps):
    output = Path(output)
    if output.exists():
        raise ValueError("output already exists")
    with tempfile.TemporaryDirectory(prefix=".pdd-", dir=output.parent) as folder:
        temporary = Path(folder) / output.name
        _convert(base, checkpoint, temporary, steps)
        temporary.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--base", type=Path, default=Path("models/v5.gguf"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int, choices=(2, 4))
    parser.add_argument("--sha256", help="expected official checkpoint SHA-256")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    if args.sha256:
        with args.checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != args.sha256:
            parser.error("checkpoint SHA-256 mismatch")
    convert(args.base, args.checkpoint, args.output, args.steps)


if __name__ == "__main__":
    main()
