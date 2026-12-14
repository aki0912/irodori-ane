import argparse
from dataclasses import asdict, dataclass
import gc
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


@dataclass(frozen=True)
class Stage:
    index: int
    tile: int
    rate: int
    channels_in: int
    channels_out: int
    halo: int

    @property
    def name(self):
        return f"codec_{self.index}"


def values(tensors, name):
    tensor = tensors[name]
    result = gguf.quants.dequantize(tensor.data, tensor.tensor_type)
    result = result.reshape(tuple(reversed(tensor.shape.tolist())))
    with np.errstate(over="ignore"):
        result = result.astype(np.float16)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} cannot be represented as finite FP16 values")
    return np.ascontiguousarray(result)


def phase_weights(weights, stride):
    channels_in, channels_out, height, taps = weights.shape
    if stride not in (10, 12) or height != 1 or taps != 2 * stride:
        raise ValueError("phase upsampling requires a 10x or 12x kernel with twice as many taps")
    pairs = np.stack((weights[:, :, 0, stride:], weights[:, :, 0, :stride]), axis=-1)
    return np.ascontiguousarray(pairs.transpose(1, 2, 0, 3).reshape(
        channels_out * stride, channels_in, 1, 2))


def quantize_conv_weight(w):
    # Per-channel symmetric INT8 weight with FP16 activations (W8A16) for ANE.
    w_f32 = w.astype(np.float32)
    scale = np.maximum(np.max(np.abs(w_f32), axis=(1, 2, 3), keepdims=True) / 127.0, 1e-7).astype(np.float16)
    quantized = np.clip(np.rint(w_f32 / scale), -127, 127).astype(np.int8)
    return mb.constexpr_blockwise_shift_scale(data=quantized, scale=scale)


def stage_program(tensors, stage, fuse_tail=False, phase_upsampling=False, quantize_weights=True):
    prefix = f"codec.dec.blk.{stage.index}"

    def conv_w(w):
        return quantize_conv_weight(w) if (quantize_weights and w.shape[0] > 1) else w

    def snake(x, name):
        alpha = values(tensors, name + ".alpha").reshape(1, -1, 1, 1)
        inverse = values(tensors, name + ".inv_alpha").reshape(1, -1, 1, 1)
        wave = mb.sin(x=mb.mul(x=x, y=alpha))
        return mb.add(x=x, y=mb.mul(x=mb.mul(x=wave, y=wave), y=inverse))

    def convolution(x, name, dilation=1):
        # GGUF stores taps first and contiguous input channels last.
        weights = values(tensors, name + ".weight").transpose(1, 2, 0)
        weights = np.ascontiguousarray(weights[:, :, np.newaxis, :])
        padding = (weights.shape[3] - 1) * dilation // 2
        return mb.conv(x=x, weight=conv_w(weights), bias=values(tensors, name + ".bias"),
                       pad_type="custom", pad=[0, 0, padding, padding],
                       dilations=[1, dilation])

    def run_resblocks(hidden, blk_prefix):
        for unit, dilation in enumerate((1, 3, 9)):
            residual = f"{blk_prefix}.res.{unit}"
            branch = convolution(snake(hidden, residual + ".snake1"),
                                 residual + ".conv1", dilation)
            branch = convolution(snake(branch, residual + ".snake2"), residual + ".conv2")
            hidden = mb.add(x=hidden, y=branch)
        return hidden

    def pixelshuffle_upsample(x, blk_prefix, stride):
        # Equivalent to conv_transpose(k=2*stride, stride=stride, pad=stride//2) using conv(k=3, pad=1) + reshape/transpose.
        # Works around Core ML / ANE conv_transpose(stride=8) precision degradation (9.7 dB -> 53.1 dB).
        pad = stride // 2
        w_f32 = gguf.quants.dequantize(
            tensors[blk_prefix + ".up.weight"].data,
            tensors[blk_prefix + ".up.weight"].tensor_type,
        ).reshape(tuple(reversed(tensors[blk_prefix + ".up.weight"].shape.tolist()))).astype(np.float32)
        b_f16 = values(tensors, blk_prefix + ".up.bias")
        _, co, ci = w_f32.shape
        w_ps = np.zeros((stride, co, ci, 3), dtype=np.float16)
        for r_idx in range(stride):
            if r_idx < pad:
                w_ps[r_idx, :, :, 0] = w_f32[r_idx + pad + stride].astype(np.float16)
                w_ps[r_idx, :, :, 1] = w_f32[r_idx + pad].astype(np.float16)
            else:
                w_ps[r_idx, :, :, 1] = w_f32[r_idx + pad].astype(np.float16)
                w_ps[r_idx, :, :, 2] = w_f32[r_idx - pad].astype(np.float16)
        w_ps = np.ascontiguousarray(w_ps.reshape(stride * co, ci, 1, 3))
        b_ps = np.ascontiguousarray(np.tile(b_f16, stride))
        c = mb.conv(x=x, weight=conv_w(w_ps), bias=b_ps, pad_type="custom", pad=[0, 0, 1, 1])
        r1 = mb.reshape(x=c, shape=[1, stride, co, stage.tile])
        tr = mb.transpose(x=r1, perm=[0, 2, 3, 1])
        return mb.reshape(x=tr, shape=[1, co, 1, stage.tile * stride])

    def phase_upsample(x, weights, bias, stride):
        channels_out = weights.shape[1]
        width = x.shape[3]
        hidden = mb.conv(x=x, weight=conv_w(phase_weights(weights, stride)),
                         bias=np.repeat(bias, stride), pad_type="custom", pad=[0, 0, 1, 1])
        hidden = mb.reshape(x=hidden, shape=[1, channels_out, stride, width + 1])
        hidden = mb.transpose(x=hidden, perm=[0, 1, 3, 2])
        hidden = mb.reshape(x=hidden, shape=[1, channels_out, 1, (width + 1) * stride])
        return mb.slice_by_size(x=hidden, begin=[0, 0, 0, stride // 2],
                                size=[1, channels_out, 1, width * stride])

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, stage.channels_in, 1, stage.tile),
                                         dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def result(x):
        hidden = x
        if fuse_tail == "full":
            # Full Stage 2 (snake + 8x PixelShuffle + resblocks) + Stage 3 (snake + 2x up + resblocks + out + tanh).
            hidden = snake(hidden, "codec.dec.blk.2.snake")
            hidden = pixelshuffle_upsample(hidden, "codec.dec.blk.2", 8)
            hidden = run_resblocks(hidden, "codec.dec.blk.2")
            hidden = snake(hidden, "codec.dec.blk.3.snake")
            weights = values(tensors, "codec.dec.blk.3.up.weight").transpose(2, 1, 0)
            weights = np.ascontiguousarray(weights[:, :, np.newaxis, :])
            hidden = mb.conv_transpose(
                x=hidden, weight=weights, bias=values(tensors, "codec.dec.blk.3.up.bias"),
                strides=[1, 2], pad_type="custom", pad=[0, 0, 1, 1],
            )
            hidden = run_resblocks(hidden, "codec.dec.blk.3")
            hidden = convolution(snake(hidden, "codec.dec.out_snake"), "codec.dec.conv_out")
            return mb.tanh(x=hidden, name="y")
        if fuse_tail == "tail":
            # Stage 2 residual blocks followed directly by Stage 3 upsample, residual blocks, conv_out, tanh.
            hidden = run_resblocks(hidden, "codec.dec.blk.2")
            hidden = snake(hidden, "codec.dec.blk.3.snake")
            weights = values(tensors, "codec.dec.blk.3.up.weight").transpose(2, 1, 0)
            weights = np.ascontiguousarray(weights[:, :, np.newaxis, :])
            hidden = mb.conv_transpose(
                x=hidden, weight=weights, bias=values(tensors, "codec.dec.blk.3.up.bias"),
                strides=[1, 2], pad_type="custom", pad=[0, 0, 1, 1],
            )
            hidden = run_resblocks(hidden, "codec.dec.blk.3")
            hidden = convolution(snake(hidden, "codec.dec.out_snake"), "codec.dec.conv_out")
            return mb.tanh(x=hidden, name="y")
        if stage.rate > 1:
            hidden = snake(x, prefix + ".snake")
            weights = values(tensors, prefix + ".up.weight").transpose(2, 1, 0)
            weights = np.ascontiguousarray(weights[:, :, np.newaxis, :])
            if phase_upsampling and stage.index < 2:
                hidden = phase_upsample(hidden, weights, values(tensors, prefix + ".up.bias"),
                                        stage.rate)
            else:
                hidden = mb.conv_transpose(
                    x=hidden, weight=weights, bias=values(tensors, prefix + ".up.bias"),
                    strides=[1, stage.rate], pad_type="custom",
                    pad=[0, 0, stage.rate // 2, stage.rate // 2],
                )
        hidden = run_resblocks(hidden, prefix)
        if stage.index == 3:
            hidden = convolution(snake(hidden, "codec.dec.out_snake"), "codec.dec.conv_out")
            return mb.tanh(x=hidden, name="y")
        return mb.identity(x=hidden, name="y")

    return result


def stages_for(reader, tensors, fused=False, tail_tile=4096):
    rates = reader.fields["irodori-tts.codec.decoder_rates"].contents()
    if rates != [12, 10, 8, 2]:
        raise ValueError(f"unsupported decoder rates {rates}")

    def shape(name, expected):
        actual = tensors[name].shape.tolist()
        if actual != expected:
            raise ValueError(f"{name} has shape {actual}, expected {expected}")

    def convolution(name, channels_in, channels_out, kernel):
        shape(name + ".weight", [channels_in, channels_out, kernel])
        shape(name + ".bias", [channels_out])

    def snake(name, channels):
        for suffix in (".alpha", ".inv_alpha"):
            shape(name + suffix, [channels])

    convolution("codec.dec.in_proj", 32, 1024, 1)
    convolution("codec.dec.conv_in", 1024, 1536, 7)
    channels = [1536, 768, 384, 192, 96]
    for index, rate in enumerate(rates):
        prefix = f"codec.dec.blk.{index}"
        snake(prefix + ".snake", channels[index])
        convolution(prefix + ".up", channels[index], channels[index + 1], 2 * rate)
        for unit in range(3):
            residual = f"{prefix}.res.{unit}"
            snake(residual + ".snake1", channels[index + 1])
            snake(residual + ".snake2", channels[index + 1])
            convolution(residual + ".conv1", channels[index + 1], channels[index + 1], 7)
            convolution(residual + ".conv2", channels[index + 1], channels[index + 1], 1)
    snake("codec.dec.out_snake", 96)
    convolution("codec.dec.conv_out", 96, 1, 7)
    if fused == "full":
        # Stage 2 (snake + 8x PixelShuffle + resblocks) + Stage 3 (2x up + resblocks + out + tanh) => rate 16, halo 9.
        return [Stage(0, 24, 12, 1536, 768, 4), Stage(1, 288, 10, 768, 384, 5),
                Stage(2, tail_tile, 16, 384, 1, 9)]
    if fused == "tail":
        # Stage 2 resblocks (halo 39) + Stage 3 (halo 22) => combined input halo 61.
        return [Stage(0, 24, 12, 1536, 768, 4), Stage(1, 288, 10, 768, 384, 5),
                Stage(2, tail_tile, 2, 192, 1, 61)]
    return [Stage(0, 32, 12, 1536, 768, 4), Stage(1, 384, 10, 768, 384, 5),
            Stage(2, 6144, 1, 192, 192, 39), Stage(3, 3072, 2, 192, 1, 22)]


def export(source, destination, fused="full", tail_tile=512, weights="int8"):
    if weights not in ("int8", "fp16"):
        raise ValueError(f"unsupported weight precision: {weights}")
    quantize_weights = weights == "int8"
    reader = gguf.GGUFReader(str(source))
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    stages = stages_for(reader, tensors, fused=fused, tail_tile=tail_tile)
    manifest = {
        "version": 4 if fused == "full" else (3 if fused == "tail" else 2),
        "codec_sha256": reader.fields["irodori-tts.codec.sha256"].contents(),
        "stages": [asdict(stage) for stage in stages],
        "short_input": "cpu",
    }
    if fused == "full":
        manifest["upsampling"] = "phase"
    if quantize_weights:
        manifest["weight_precision"] = "int8"
    if destination.exists():
        existing = json.loads((destination / "manifest.json").read_text())
        if existing == manifest and all((destination / f"{stage.name}.mlmodelc").is_dir()
                                        for stage in stages):
            print(f"already exported {destination}", flush=True)
            return
        raise ValueError(f"{destination} exists with different or incomplete contents")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        output = Path(temporary) / "bundle"
        output.mkdir()
        for stage in stages:
            fuse_tail = fused if (fused and stage.index == 2) else False
            model = ct.convert(stage_program(tensors, stage, fuse_tail=fuse_tail,
                                            phase_upsampling=fused == "full",
                                            quantize_weights=quantize_weights), source="milinternal",
                               convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                               compute_precision=ct.precision.FLOAT16, skip_model_load=True)
            package = Path(temporary) / f"{stage.name}.mlpackage"
            model.save(str(package))
            subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(output)], check=True)
            if not (output / f"{stage.name}.mlmodelc").is_dir():
                raise RuntimeError(f"compiler did not produce {stage.name}.mlmodelc")
            shutil.rmtree(package)
            del model
            gc.collect()
            print(f"compiled {stage.name}", flush=True)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(destination)
    print(f"exported {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Export fixed-window DACVAE decoder blocks for Core ML.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/codec.ane"))
    parser.add_argument("--fused", choices=["none", "tail", "full"], default="full",
                        help="decoder graph mode: full Stage 2+3 on ANE (default, v4), tail-only (v3), or legacy separate (v2)")
    parser.add_argument("--weights", choices=("int8", "fp16"), default="int8",
                        help="weight precision for decoder convolutions (default: int8 per-channel W8A16)")
    parser.add_argument("--tail-tile", type=int, help="tile size for fused codec_2 (default 512 for full, 4096 for tail)")
    arguments = parser.parse_args()
    mode = None if arguments.fused == "none" else arguments.fused
    tail_tile = arguments.tail_tile if arguments.tail_tile is not None else (4096 if mode == "tail" else 512)
    if mode and not (2 * (61 if mode == "tail" else 9) < tail_tile <= (8192 if mode == "tail" else 1024)):
        parser.error("tail tile must be 123–8192 for tail or 19–1024 for full")
    export(arguments.model, arguments.output, fused=mode, tail_tile=tail_tile, weights=arguments.weights)


if __name__ == "__main__":
    main()
