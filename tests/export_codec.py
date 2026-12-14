"""Check phase upsampling against a direct transposed convolution."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import export_codec as codec


def transpose_convolution(x, weights, bias, stride):
    channels_out = weights.shape[1]
    output = np.zeros((channels_out, (x.shape[1] + 1) * stride))
    for time in range(x.shape[1]):
        for tap in range(2 * stride):
            output[:, time * stride + tap] += x[:, time] @ weights[:, :, 0, tap]
    begin = stride // 2
    return output[:, begin:begin + x.shape[1] * stride] + bias[:, None]


def phase_convolution(x, weights, bias, stride):
    kernel = codec.phase_weights(weights, stride)[:, :, 0, :]
    padded = np.pad(x, ((0, 0), (1, 1)))
    output = np.empty((kernel.shape[0], x.shape[1] + 1))
    for time in range(output.shape[1]):
        output[:, time] = np.einsum("ock,ck->o", kernel, padded[:, time:time + 2])
    output += np.repeat(bias, stride)[:, None]
    output = output.reshape(weights.shape[1], stride, -1).transpose(0, 2, 1)
    output = output.reshape(weights.shape[1], -1)
    begin = stride // 2
    return output[:, begin:begin + x.shape[1] * stride]


rng = np.random.default_rng(42)
comparisons = 0
for stride in (10, 12):
    weights = rng.normal(size=(3, 2, 1, 2 * stride)).astype(np.float16).astype(np.float64)
    bias = rng.normal(size=2).astype(np.float16).astype(np.float64)
    for width in (1, 2, 7, 24, 288):
        random = rng.normal(size=(3, width))
        first = np.zeros_like(random)
        first[:, 0] = (1, 2, 3)
        last = np.zeros_like(random)
        last[:, -1] = (3, 2, 1)
        for x in (random, first, last):
            np.testing.assert_allclose(phase_convolution(x, weights, bias, stride),
                                       transpose_convolution(x, weights, bias, stride),
                                       rtol=1e-12, atol=1e-12)
            comparisons += 1


def values(_, name):
    if name.endswith(".up.weight"):
        return rng.normal(size=(rate * 2, 2, 3)).astype(np.float16)
    if name.endswith(".up.bias"):
        return np.zeros(2, dtype=np.float16)
    if name.endswith((".alpha", ".inv_alpha")):
        return np.ones(2 if ".res." in name else 3, dtype=np.float16)
    if name.endswith(".weight"):
        return np.zeros((7 if ".conv1." in name else 1, 2, 2), dtype=np.float16)
    return np.zeros(2, dtype=np.float16)


for index, rate in enumerate((12, 10)):
    stage = codec.Stage(index, 24, rate, 3, 2, 4)
    with patch.object(codec, "values", values):
        for enabled in (False, True):
            for quantize in (False, True):
                program = codec.stage_program({}, stage, phase_upsampling=enabled, quantize_weights=quantize)
                function = program.functions["main"]
                assert tuple(function.outputs[0].shape) == (1, 2, 1, 24 * rate)
                ops = [op.op_type for op in function.operations]
                assert ops.count("conv_transpose") == (0 if enabled else 1)
                expected_w8 = (7 if enabled else 6) if quantize else 0
                assert ops.count("constexpr_blockwise_shift_scale") == expected_w8

print(f"OK phase upsampling agrees in {comparisons} random and boundary cases, both stage graphs checked")
