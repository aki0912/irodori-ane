"""Check the macOS CLI and worker using both converted models."""
import base64
import json
from pathlib import Path
import subprocess
import tempfile
import wave


def run(*args, requests=None, expect_error=False):
    result = subprocess.run(
        ["build/irodori-ane", *args],
        input="".join(json.dumps(row) + "\n" for row in requests or []),
        capture_output=True, text=True,
    )
    if (result.returncode != 0) != expect_error:
        raise RuntimeError(result.stderr + result.stdout[:200])
    if expect_error:
        return result.stderr
    return [json.loads(line) for line in result.stdout.splitlines()]


def check(directory):
    wav = directory / "caption.wav"
    voice = directory / "speaker.voice.gguf"
    mf = "irodori-tts-v5-mf"
    v5 = "irodori-tts-v5"
    assert "does not match" in run("say", mf, "--ane", "models/v5.ane", "--text", "テスト",
                                  "-o", wav, expect_error=True)
    bundle = Path("models/mf.ane")
    wrong = directory / "wrong.ane"
    wrong.mkdir()
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["sha256"] = "0" * 64
    (wrong / "manifest.json").write_text(json.dumps(manifest))
    (wrong / "dit.mlmodelc").symlink_to((bundle / "dit.mlmodelc").resolve(), target_is_directory=True)
    assert "does not match" in run("say", mf, "--ane", wrong, "--text", "ありがとう。",
                                  "-o", wav, expect_error=True)
    assert not wav.exists()
    run("say", v5, "--voice-caption", "落ち着いた低い男性の声", "--seed", "42",
        "--threads", "2", "--text", "今日はいい天気ですね。", "-o", wav)
    with wave.open(str(wav)) as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 48000, 2)
        assert f.getnframes() > 12000 and any(f.readframes(f.getnframes()))
    run("voice", "--model", mf, wav, voice)
    request = dict(type="synthesize", text="[笑い]こんにちは。", seed=42)
    ready, error, *chunks, end = run(
        "worker", mf, "--threads", "2", "--add-voice", f"test={voice}",
        requests=[dict(request, id="invalid", voice="none", voice_caption="男性の声"),
                  dict(request, id="valid", voice="test", instructions="明るく話す")])
    assert ready["type"] == "ready" and ready["protocol"] == 4
    assert error["type"] == "error" and error["error"]["code"] == "unsupported"
    assert end["type"] == "end" and end["id"] == "valid"
    assert all(c["type"] == "chunk" and c["seq"] == i for i, c in enumerate(chunks))
    pcm = b"".join(base64.b64decode(c["pcm"], validate=True) for c in chunks)
    assert len(pcm) == end["samples"] * 2 and any(pcm)
    print("OK: mismatched model rejection, v5 caption, WAV, voice, MF worker recovery, tagged speech")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
