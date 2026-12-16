"""Check setup without the network or real model files."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1] if len(sys.argv) > 1 else "build/irodori-ane").resolve()


def check(*args, contains, success=False):
    proc = subprocess.run([binary, *args], cwd=root, env=environment, text=True,
                          capture_output=True, timeout=15)
    assert (proc.returncode == 0) == success and contains in proc.stdout + proc.stderr, proc


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    target = root / "test models"
    environment = dict(os.environ, IRODORI_MODEL_DIR=str(target))
    check("models", contains="missing or incomplete", success=True)
    check("doctor", contains="setup --mode standard")
    check("doctor", "--mode", "high", contains="setup --mode high")
    check("bench", "--mode", "high", "--model", "mf", contains="--mode cannot")
    check("setup", "--mode", "high", "--all", contains="--mode cannot")
    check("setup", "--mode", "invalid", contains="--mode must be")
    check("worker", contains="setup --mode standard")
    check("worker", "--mode", "high", contains="setup --mode high")
    check("doctor", "--all", contains="missing or incomplete")
    check("say", "こんにちは", "-o", "test.wav", contains="irodori-ane setup")
    check("setup", "--model", "v5", "--all", contains="choose --model or --all")
    check("setup", "--from", "absent", contains="local directory")
    assert not target.exists()
    archive = root / "codec.ane.zip"
    archive.write_bytes(b"invalid")
    check("setup", "--from", ".", contains="invalid archive")
    assert not list(target.iterdir())
    codec = target / "codec.ane"
    codec.mkdir()
    (codec / "manifest.json").write_bytes(b"existing")
    check("setup", "--from", ".", contains="unexpected contents")
    assert list(target.iterdir()) == [codec]
    assert (codec / "manifest.json").read_bytes() == b"existing"
    assert archive.read_bytes() == b"invalid"
    environment["IRODORI_MODEL_DIR"] = "relative"
    check("models", contains="absolute path")
print("OK: offline setup checks")
