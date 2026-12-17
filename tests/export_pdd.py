"""Check PDD head layout, quantization, metadata and unchanged shared weights."""

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export_pdd import convert, source_name


class PDDExport(unittest.TestCase):
    def test_mapping(self):
        cases = {
            "dit.cond.2": "cond_module.4.weight",
            "dit.blk.11.ffn_up": "blocks.11.mlp.w3.weight",
            "dit.blk.1.attn_k_caption": "blocks.1.attention.wk_voice.weight",
            "dit.blk.2.attn_v_prefix": "blocks.2.attention.wv_latent.weight",
            "dit.blk.3.attn_ada.scale.up.bias": "blocks.3.attention_adaln.scale_up.bias",
        }
        for actual, expected in cases.items():
            self.assertEqual(source_name(actual), expected)
        with self.assertRaises(ValueError):
            source_name("dit.blk.0.unknown")

    def test_roundtrip(self):
        for steps in (2, 4):
            with self.subTest(steps=steps), tempfile.TemporaryDirectory() as folder:
                folder = Path(folder)
                base, checkpoint, output = (
                    folder / name
                    for name in ("base.gguf", "source.safetensors", "pdd.gguf")
                )
                writer = gguf.GGUFWriter(base, "irodori-tts")
                writer.add_string("irodori-tts.flow", "rf_velocity")
                writer.add_uint32("irodori-tts.sampler.default_steps", 40)
                shared = np.arange(32, dtype=np.float32)
                writer.add_tensor("shared", shared)
                writer.add_tensor(
                    "dit.out_proj.weight",
                    gguf.quants.quantize(
                        np.ones((32, 32), dtype=np.float32),
                        gguf.GGMLQuantizationType.Q8_0,
                    ),
                    raw_dtype=gguf.GGMLQuantizationType.Q8_0,
                )
                writer.add_tensor("dit.out_proj.bias", shared)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_tensors_to_file()
                writer.close()
                weights = (
                    np.arange(steps * 32 * 32, dtype=np.float32).reshape(steps * 32, 32)
                    / 1000
                )
                bias = np.arange(steps * 32, dtype=np.float32)
                header, data = {}, b""
                for key, value in (
                    ("out_proj.weight", weights),
                    ("out_proj.bias", bias),
                ):
                    start = len(data)
                    data += value.tobytes()
                    header[key] = {
                        "dtype": "F32",
                        "shape": list(value.shape),
                        "data_offsets": [start, len(data)],
                    }
                metadata = json.dumps(header).encode()
                checkpoint.write_bytes(
                    struct.pack("<Q", len(metadata)) + metadata + data
                )
                with self.assertRaises(ValueError):
                    convert(base, checkpoint, output, 4 if steps == 2 else 2)
                self.assertFalse(output.exists())
                convert(base, checkpoint, output, steps)
                reader = gguf.GGUFReader(output)
                self.assertEqual(
                    reader.fields["irodori-tts.pdd_steps"].contents(), steps
                )
                self.assertEqual(
                    reader.fields["irodori-tts.sampler.default_steps"].contents(), steps
                )
                tensors = {t.name: t for t in reader.tensors}
                np.testing.assert_array_equal(tensors["shared"].data, shared)
                np.testing.assert_array_equal(tensors["dit.out_proj.bias"].data, bias)
                expected = gguf.quants.quantize(weights, gguf.GGMLQuantizationType.Q8_0)
                np.testing.assert_array_equal(
                    tensors["dit.out_proj.weight"].data, expected
                )


if __name__ == "__main__":
    unittest.main()
