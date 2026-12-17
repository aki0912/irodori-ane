"""Prepare standard PDD2, the high-mode decoder, or a selected DeNA 24 kHz profile."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import gguf

from export import export_full
from export_distilled import SOURCE_HASHES, export as export_decoder
from export_pdd import convert


PDD = {
    "pdd2": (
        2,
        384,
        "13233a00063cfd5fd7b8252fcc9a489771fba70e",
        "d4743f3fd21c94ac15458dd920a7ba5c62a19f872676c2a886f3f2539fcb05e7",
    ),
    "pdd4": (
        4,
        768,
        "a18e2a2f21398e3b870af86110804d551a6d216c",
        "d012100123a4ac959a6911d3137a015a8dffd00d639e0e6050193442f96a6ddd",
    ),
}
DECODER = "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder/resolve/6f0939ff6f9b87319d0d813390e1b08f8cdf64b1"
CONFIG = {
    384: "b79afb60d29567b90a40c1dabd7e084dda34bdb1d37345f79e224352fcfaf2b5",
    768: "553e6fa105ff9eaeb6edbe88791e3e9cf48f76b3ab1595c6fa27deaaf390b991",
}
BASE_SHA = "b7e32a22df96c0de6c720b8f1fefcb44e4f4f2660e8e55d1ca310e703ac6cda7"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def fetch(folder, source, filename, digest):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if not path.exists():
        part = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "--disable",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--fail",
                "--location",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(part),
                f"https://huggingface.co/{source}/{filename}",
            ],
            check=True,
        )
        verify(part, digest)
        part.rename(path)
    else:
        verify(path, digest)
    return path


def prepare(name, root, base, cache, weights=None):
    steps, width, revision, digest = PDD[name]
    if weights is None:
        weights = "int8" if name == "pdd2" else "fp16"
    root.mkdir(parents=True, exist_ok=True)
    model = root / f"{name}.gguf"
    if not model.exists():
        if not base.is_file():
            raise FileNotFoundError(
                "Run build/irodori-ane pull v5 or pass --base with the v5 Q8_0 GGUF"
            )
        verify(base, BASE_SHA)
        source = f"dena-ai/Irodori-TTS-v5-Small-PDD-{steps}step/resolve/{revision}"
        checkpoint = fetch(cache / name, source, "model.safetensors", digest)
        convert(base, checkpoint, model, steps)
    else:
        field = gguf.GGUFReader(model).fields.get("irodori-tts.pdd_steps")
        if field is None or field.contents() != steps:
            raise ValueError(
                f"existing {model.name} does not match the requested profile"
            )
    export_full(model, model.with_suffix(".ane"))
    prepare_decoder(width, root, cache, weights)
    if name == "pdd2" and weights == "fp16":
        print("Prepared pdd2 with the optional FP16 decoder. Use --model pdd2 --decoder DIR with w384-24k.ane.")
    else:
        print(f"Prepared {name}. Check with build/irodori-ane doctor --model {name}")


def prepare_decoder(width, root, cache, weights="fp16"):
    key = f"w{width}-24k"
    folder = cache / key
    suffix = "-w8a16" if weights == "int8" else ""
    target = root / f"{key}{suffix}.ane"
    if target.exists():
        manifest = json.loads((target / "manifest.json").read_text())
        if (
            manifest.get("source_sha256") != SOURCE_HASHES[width, 24000]
            or manifest.get("weight_precision") != weights
            or manifest.get("width") != width
            or manifest.get("sample_rate") != 24000
            or not all(
                (target / filename).is_dir()
                for filename in ("decoder.mlmodelc", "decoder_full.mlmodelc")
            )
        ):
            raise ValueError(f"existing {target.name} is incomplete or incompatible")
    else:
        fetch(folder, f"{DECODER}/{key}", "config.json", CONFIG[width])
        fetch(
            folder, f"{DECODER}/{key}", "model.safetensors", SOURCE_HASHES[width, 24000]
        )
        export_decoder(folder, target, weights)
    print(f"Prepared {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--mode", choices=["standard", "high"],
        help="standard prepares PDD2 with W8A16 w384; high prepares only W8A16 w768 for v5-mf",
    )
    selection.add_argument("--model", choices=PDD)
    selection.add_argument(
        "--decoder", choices=["w384", "w768"], help="prepare only a 24 kHz decoder for v5-mf or PDD2 (w384)"
    )
    parser.add_argument("--base", type=Path, default=Path("models/v5.gguf"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.environ.get("IRODORI_MODEL_DIR") or "models"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        help="keep source checkpoints in this directory and resume downloads",
    )
    parser.add_argument(
        "--weights", choices=["fp16", "int8"],
        help="decoder weight precision (default int8 for pdd2, fp16 for pdd4 or --decoder)",
    )
    args = parser.parse_args()
    if args.mode and args.weights is not None:
        parser.error("--mode cannot be combined with --weights")
    if args.model == "pdd4" and args.weights == "int8":
        parser.error("pdd4 requires FP16. Use --mode high for v5-mf with W8A16 w768.")

    def run(cache):
        if args.mode == "standard":
            prepare("pdd2", args.output, args.base, cache, "int8")
        elif args.mode == "high":
            prepare_decoder(768, args.output, cache, "int8")
            print("Prepared the high-mode decoder for v5-mf.")
        elif args.decoder:
            prepare_decoder(int(args.decoder[1:]), args.output, cache, args.weights or "fp16")
        else:
            prepare(args.model, args.output, args.base, cache, args.weights)

    if args.cache:
        run(args.cache)
    else:
        with tempfile.TemporaryDirectory(prefix="irodori-pdd-") as tmp:
            run(Path(tmp))
