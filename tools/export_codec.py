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


def stage_program(tensors, stage):
    prefix = f"codec.dec.blk.{stage.index}"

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
        return mb.conv(x=x, weight=weights, bias=values(tensors, name + ".bias"),
                       pad_type="custom", pad=[0, 0, padding, padding],
                       dilations=[1, dilation])

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, stage.channels_in, 1, stage.tile),
                                         dtype=types.fp16)],
                opset_version=ct.target.iOS18)
    def result(x):
        hidden = x
        if stage.rate > 1:
            hidden = snake(x, prefix + ".snake")
            weights = values(tensors, prefix + ".up.weight").transpose(2, 1, 0)
            weights = np.ascontiguousarray(weights[:, :, np.newaxis, :])
            hidden = mb.conv_transpose(
                x=hidden, weight=weights, bias=values(tensors, prefix + ".up.bias"),
                strides=[1, stage.rate], pad_type="custom",
                pad=[0, 0, stage.rate // 2, stage.rate // 2],
            )
        for unit, dilation in enumerate((1, 3, 9)):
            residual = f"{prefix}.res.{unit}"
            branch = convolution(snake(hidden, residual + ".snake1"),
                                 residual + ".conv1", dilation)
            branch = convolution(snake(branch, residual + ".snake2"), residual + ".conv2")
            hidden = mb.add(x=hidden, y=branch)
        if stage.index == 3:
            hidden = convolution(snake(hidden, "codec.dec.out_snake"), "codec.dec.conv_out")
            return mb.tanh(x=hidden, name="y")
        return mb.identity(x=hidden, name="y")

    return result


def stages_for(reader, tensors):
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
    stages = [Stage(0, 32, 12, 1536, 768, 4), Stage(1, 384, 10, 768, 384, 5),
              Stage(2, 6144, 1, 192, 192, 39), Stage(3, 3072, 2, 192, 1, 22)]
    return stages


def export(source, destination):
    reader = gguf.GGUFReader(str(source))
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    stages = stages_for(reader, tensors)
    manifest = {
        "version": 2,
        "codec_sha256": reader.fields["irodori-tts.codec.sha256"].contents(),
        "stages": [asdict(stage) for stage in stages],
        "short_input": "cpu",
    }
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
            model = ct.convert(stage_program(tensors, stage), source="milinternal",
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
    arguments = parser.parse_args()
    export(arguments.model, arguments.output)


if __name__ == "__main__":
    main()
