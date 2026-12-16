"""Check CLI input validation, with optional real synthesis and silent playback checks."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import wave


def check(binary, synthesize):
    def run(*args, text="", env=None, error=None):
        result = subprocess.run([str(binary), "say", *map(str, args)], input=text,
                                text=True, capture_output=True, env=env, timeout=180)
        if error is None:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode != 0 and error in result.stderr, result.stderr
        return result

    assert "stdin" in run("--help").stdout
    for n in ("0", "-1", "101", "2.5", "3x"):
        result = subprocess.run([str(binary), "bench", "--runs", n], text=True, capture_output=True)
        assert result.returncode != 0 and "--runs" in result.stderr, result
    run("--cpu", "--decoder", "unused.ane", "x", error="--decoder requires Core ML")
    run("--decoder", "", "x", error="--decoder needs")
    for arg in (["--all"], ["--model", "pdd4"], ["--model", "v5"]):
        result = subprocess.run([str(binary), "bench", *arg, "--decoder", "unused.ane"], text=True, capture_output=True)
        assert result.returncode != 0 and "--decoder requires v5-mf" in result.stderr, result
    run("--mode", "unknown", "x", error="--mode must be")
    for args in (["--cpu"], ["--model", "mf"], ["--decoder", "x"], ["--ane", "x"]):
        run("--mode", "high", *args, "x", error="--mode cannot")
    run(error="text is empty")
    run("--text", " \n\t", error="text is empty")
    run("--text", "one", "--text", "two", error="choose one text input")
    run("one", "two", error="choose one text input")
    run("--model", "mf", "--model", "v5", error="give the model once")
    run("--text", "one", "--file", "missing.txt", error="choose one text input")
    run("--text", "one", "-o", "", error="output filename is empty")
    run(text="x" * (1024 * 1024 + 1), error="text exceeds 1 MiB")
    with tempfile.TemporaryDirectory(prefix="irodori-cli-") as temporary:
        root = Path(temporary)
        run("--file", root / "missing.txt", error="cannot read text file")
        missing_env = dict(os.environ, IRODORI_MODEL_DIR=str(root))
        for name in ("pdd2", "pdd4"):
            run(name, "こんにちは。", env=missing_env, error="tools/prepare_pdd.py")
            run("--model", name, "こんにちは。", env=missing_env, error="tools/prepare_pdd.py")
            worker = subprocess.run([str(binary), "worker", "--model", name],
                                    text=True, capture_output=True, env=missing_env, timeout=30)
            assert worker.returncode != 0 and "tools/prepare_pdd.py" in worker.stdout, worker
            for command in ("bench", "doctor"):
                result = subprocess.run([str(binary), command, "--model", name],
                                        text=True, capture_output=True, env=missing_env, timeout=30)
                expected = "setup --mode standard" if name == "pdd2" else "tools/prepare_pdd.py"
                assert result.returncode != 0 and expected in result.stdout + result.stderr, result
        if synthesize:
            text = "こんにちは。"
            source = root / "text.txt"
            source.write_text("\ufeff" + text, encoding="utf-8")
            wavs = [root / f"sample-{i}.wav" for i in range(5)]
            shared = ["--seed", "42", "--threads", "2"]
            run("--model", "pdd2", "--decoder", "models/w384-24k-w8a16.ane", "--text", text, "-o", wavs[0], *shared)
            run(text, "-o", wavs[1], *shared)
            run("--mode", "standard", "--file", source, "--output", wavs[2], *shared)
            run("-o", wavs[3], *shared, text=text)
            run("--file", "-", "-o", wavs[4], *shared, text=text)
            reference = wavs[0].read_bytes()
            assert all(path.read_bytes() == reference for path in wavs)
            with wave.open(str(wavs[0])) as wav:
                assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
                assert wav.getnframes() > 4800

            high, explicit = root / "high.wav", root / "explicit.wav"
            run("--mode", "high", text, "-o", high, *shared)
            run("--model", "v5-mf", "--decoder", "models/w768-24k-w8a16.ane", text, "-o", explicit, *shared)
            assert high.read_bytes() == explicit.read_bytes() != reference
            with wave.open(str(high)) as wav:
                assert wav.getframerate() == 24000
            run("v5-mf", text, "-o", explicit, *shared)
            with wave.open(str(explicit)) as wav:
                assert wav.getframerate() == 48000

            for mode_args, expected in (([], wavs[0]), (["--mode", "high"], high)):
                request = dict(id="mode", type="synthesize", text=text, voice="none", seed=42)
                result = subprocess.run([binary, "worker", *mode_args, "--threads", "2"],
                                        input=json.dumps(request) + "\n", text=True,
                                        capture_output=True, timeout=180, check=True)
                ready, *chunks, end = [json.loads(row) for row in result.stdout.splitlines()]
                assert ready["model"]["sample_rate"] == 24000 and end["type"] == "end"
                pcm = b"".join(base64.b64decode(c["pcm"], validate=True) for c in chunks)
                with wave.open(str(expected)) as wav:
                    assert pcm == wav.readframes(wav.getnframes())

            # Replace the player with a capture script so this test makes no sound.
            commands = root / "bin"
            commands.mkdir()
            player = commands / "afplay"
            player.write_text('#!/bin/sh\n/bin/cp "$1" "$AFPLAY_CAPTURE"\nexit "${AFPLAY_STATUS:-0}"\n')
            player.chmod(0o755)
            playback = root / "playback"
            playback.mkdir()
            env = dict(os.environ, PATH=str(commands) + os.pathsep + os.environ.get("PATH", ""),
                       TMPDIR=str(playback), AFPLAY_CAPTURE=str(root / "played.wav"))
            run(text, *shared, env=env)
            assert (root / "played.wav").read_bytes() == reference
            assert not list(playback.iterdir()), "successful playback left temporary files"
            env["AFPLAY_STATUS"] = "7"
            run(text, *shared, env=env, error="afplay failed with exit code 7")
            assert not list(playback.iterdir()), "failed playback left temporary files"
    print("OK: CLI input validation" + (", synthesis inputs, WAV output, playback and cleanup" if synthesize else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("build/irodori-ane"))
    parser.add_argument("--synthesis", action="store_true", help="also synthesize both modes and legacy v5-mf")
    args = parser.parse_args()
    check(args.binary.resolve(), args.synthesis)
