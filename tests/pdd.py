"""End-to-end checks for both locally prepared 24 kHz profiles."""

import base64
from pathlib import Path
import tempfile
import wave

from smoke import run


def check(root, name, steps, decoder=None):
    text = "おはようございます。今日はいい天気ですね。"
    options = ["--decoder", decoder] if decoder else []
    wav = root / f"{name}.wav"
    run("say", "--model", name, *options, "--seed", "42", "--text", text, "-o", wav)
    with wave.open(str(wav)) as audio:
        assert (audio.getnchannels(), audio.getframerate(), audio.getsampwidth()) == (
            1,
            24000,
            2,
        )
        assert audio.getnframes() == 91 * 960
        samples = audio.readframes(audio.getnframes())
        assert any(samples)

    voice = root / f"{name}.voice.gguf"
    run("voice", "--model", name, wav, voice)
    common = dict(type="synthesize", text=text, seed=42, voice="none")
    rows = run(
        "worker",
        "--model",
        name,
        *options,
        "--add-voice",
        f"ref={voice}",
        requests=[
            dict(common, id="steps", steps=3),
            dict(common, id="cfg", cfg_scale_text=1.5),
            dict(common, id="normal", steps=steps),
            dict(
                common,
                id="short",
                seconds=1.125,
                keep_tail=True,
                text="ありがとう。",
                voice_caption="落ち着いた声",
            ),
            dict(common, id="ref", voice="ref", instructions="ゆっくり話す"),
        ],
    )
    assert rows[0]["model"]["sample_rate"] == 24000
    assert rows[1]["type"] == "error" and rows[1]["id"] == "steps"
    assert rows[2]["type"] == "error" and rows[2]["id"] == "cfg"
    for key in ("normal", "short", "ref"):
        output = [r for r in rows[3:] if r["id"] == key]
        assert output[-1]["type"] == "end", output[-1]
        chunks = [base64.b64decode(r["pcm"], validate=True) for r in output[:-1]]
        assert all(0 < len(chunk) <= 24000 * 2 for chunk in chunks)
        pcm = b"".join(chunks)
        assert any(pcm) and len(pcm) == output[-1]["samples"] * 2
        if key == "short":
            assert len(pcm) == 27000 * 2
        if key == "normal":
            assert pcm == samples
    print(f"OK {name} {decoder or 'default'} WAV, voice, worker, fixed duration, captions and validation")
    return samples


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        baseline = check(root, "pdd2", 2)
        check(root, "pdd4", 4)
        quantized = Path("models/w384-24k-w8a16.ane")
        if quantized.is_dir():
            assert check(root, "pdd2", 2, quantized) == baseline
        fp16 = Path("models/w384-24k.ane")
        if fp16.is_dir():
            assert check(root, "pdd2", 2, fp16) != baseline
        wrong = Path("models/w768-24k.ane")
        if wrong.is_dir():
            assert "invalid distilled codec" in run(
                "say", "--model", "pdd2", "--decoder", wrong, "--text", "テスト",
                "-o", root / "wrong.wav", expect_error=True,
            )
