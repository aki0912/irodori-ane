"""Check v5-mf with each Core ML decoder and optionally save the listening samples."""

import argparse
import base64
from pathlib import Path
import tempfile
import wave

from smoke import run


TEXTS = {
    "stream": "おはようございます。今日はいい天気ですね。",
    "0": "ありがとう。",
    "1": "静かな図書室で、白いシャツの袖をそっと直した。",
    "2": "電車が到着するまで、あと少し時間があります。窓の外には、雪をかぶった山が見えました。",
}


def check(output):
    output.mkdir(parents=True, exist_ok=True)
    requests = [dict(id=k, type="synthesize", voice="none", seed=42, text=t) for k, t in TEXTS.items()]
    requests.append(dict(requests[0], id="length", seconds=1.125, keep_tail=True))
    frames = {}
    profiles = {"mf": [], "mf-w384": ["--decoder", "models/w384-24k.ane"],
                "mf-w768": ["--decoder", "models/w768-24k.ane"]}
    for width in (384, 768):
        decoder = Path(f"models/w{width}-24k-w8a16.ane")
        if decoder.exists():
            profiles[f"mf-w{width}-w8a16"] = ["--decoder", str(decoder)]
    for profile, args in profiles.items():
        rate = 24000 if args else 48000
        rows = run("worker", "v5-mf", *args, requests=requests)
        assert rows[0]["model"]["sample_rate"] == rate
        for req in requests:
            key = req["id"]
            result = [r for r in rows[1:] if r["id"] == key]
            end = result[-1]
            assert end["type"] == "end" and end["seed"] == 42, end
            assert frames.setdefault(key, end["frames"]) == end["frames"]
            pcm = b"".join(base64.b64decode(row["pcm"], validate=True) for row in result[:-1])
            assert len(pcm) == end["samples"] * 2 and any(pcm)
            if key == "length":
                assert end["samples"] == rate * 1.125
                continue
            assert end["samples"] == end["frames"] * rate // 25
            with wave.open(str(output / f"{profile}-{key}.wav"), "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", ""))
                wav.writeframes(pcm)
        print(profile, rate, frames, flush=True)

    with tempfile.TemporaryDirectory() as temp:
        wav = Path(temp) / "sample.wav"
        args = ["--decoder", "models/w384-24k.ane", "--seed", "42", "--text", TEXTS["stream"], "-o", wav]
        run("say", "--model", "v5-mf", *args)
        with wave.open(str(wav), "rb") as a, wave.open(str(output / "mf-w384-stream.wav"), "rb") as b:
            assert a.getparams() == b.getparams()
            assert a.readframes(a.getnframes()) == b.readframes(b.getnframes())
        assert "requires v5-mf" in run("say", "--model", "v5", *args, expect_error=True)
        assert "invalid distilled codec" in run("say", "--model", "v5-mf", "--decoder", "models/mf.ane",
                                                "--text", "テスト", "-o", wav, expect_error=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check(args.output or Path(temp))
