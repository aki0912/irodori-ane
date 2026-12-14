"""Exercise a published bundle upgrade offline using the release archives."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


parser = argparse.ArgumentParser()
parser.add_argument("binary", type=Path)
parser.add_argument("old_codec", type=Path, help="Previous official codec.ane directory or .zip")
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
    return run


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp).resolve()
    codec = root / "codec.ane"
    mf = root / "mf.ane"
    shutil.copyfile(args.gguf, root / "mf.gguf")
    setup(args.archives)
    c_manifest = json.loads((codec / "manifest.json").read_text())
    m_manifest = json.loads((mf / "manifest.json").read_text())
    assert c_manifest["upsampling"] == "phase"
    assert c_manifest["weight_precision"] == "int8"
    assert m_manifest["weight_precision"] == "int8"
    codec.rename(root / "fresh")
    if args.old_codec.is_dir():
        shutil.copytree(args.old_codec, codec)
    else:
        subprocess.run(["ditto", "-x", "-k", args.old_codec, root], check=True)
    previous = codec.stat().st_ino
    (root / "codec.ane.zip").write_bytes(b"bad archive")
    setup(root, "invalid archive")
    assert codec.stat().st_ino == previous
    run = setup(args.archives)
    assert "Upgraded codec.ane" in run.stdout, run.stdout
    assert (codec / "manifest.json").read_bytes() == (root / "fresh/manifest.json").read_bytes()
    upgraded = codec.stat().st_ino
    assert upgraded != previous
    setup(root)
    assert codec.stat().st_ino == upgraded
    print("OK fresh install, invalid archive, in-place upgrade and repeat setup")
