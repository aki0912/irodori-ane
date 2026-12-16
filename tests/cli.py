"""Check CLI input validation, with optional real synthesis and silent playback checks."""
import argparse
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
                assert result.returncode != 0 and "tools/prepare_pdd.py" in result.stdout, result
        if synthesize:
            text = "こんにちは。"
            source = root / "text.txt"
            source.write_text("\ufeff" + text, encoding="utf-8")
            wavs = [root / f"sample-{i}.wav" for i in range(5)]
            shared = ["--seed", "42", "--threads", "2"]
            run("irodori-tts-v5-mf", "--text", text, "-o", wavs[0], *shared)
            run(text, "-o", wavs[1], *shared)
            run("--model", "mf", "--file", source, "--output", wavs[2], *shared)
            run("-o", wavs[3], *shared, text=text)
            run("--file", "-", "-o", wavs[4], *shared, text=text)
            reference = wavs[0].read_bytes()
            assert all(path.read_bytes() == reference for path in wavs)
            with wave.open(str(wavs[0])) as wav:
                assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 48000)
                assert wav.getnframes() > 4800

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
    parser.add_argument("--synthesis", action="store_true", help="also use the installed v5-mf model")
    args = parser.parse_args()
    check(args.binary.resolve(), args.synthesis)
