"""Exercise a published v4 codec upgrade offline using the release archives."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


parser = argparse.ArgumentParser()
parser.add_argument("binary", type=Path)
parser.add_argument("old_codec", type=Path)
parser.add_argument("archives", type=Path)
parser.add_argument("gguf", type=Path)
args = parser.parse_args()


def setup(source, error=None):
    run = subprocess.run([args.binary, "setup", "--from", source],
                         env=dict(os.environ, IRODORI_MODEL_DIR=str(root)),
                         capture_output=True, text=True, timeout=240)
    if error:
        assert run.returncode and error in run.stderr, run
    else:
        assert not run.returncode and "OK" in run.stdout, run
    assert not list(root.glob(".setup-*"))


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    codec = root / "codec.ane"
    backup = root / "codec-before-0.3.0.ane"
    shutil.copyfile(args.gguf, root / "mf.gguf")
    setup(args.archives)
    assert not backup.exists()
    assert json.loads((codec / "manifest.json").read_text())["upsampling"] == "phase"
    codec.rename(root / "fresh")
    subprocess.run(["ditto", "-x", "-k", args.old_codec, root], check=True)
    previous = codec.stat().st_ino
    (root / "codec.ane.zip").write_bytes(b"bad archive")
    setup(root, "invalid archive")
    assert codec.stat().st_ino == previous and not backup.exists()
    backup.mkdir()
    setup(args.archives, "cannot reserve codec backup")
    assert codec.stat().st_ino == previous and not list(backup.iterdir())
    backup.rmdir()
    setup(args.archives)
    assert backup.stat().st_ino == previous
    assert (codec / "manifest.json").read_bytes() == (root / "fresh/manifest.json").read_bytes()
    upgraded = codec.stat().st_ino
    setup(root)
    assert codec.stat().st_ino == upgraded and backup.stat().st_ino == previous
    print("OK fresh install, invalid archive, backup collision, upgrade and repeat setup")
