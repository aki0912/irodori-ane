"""Check device output and summarize warm synthesis times."""
import json
from pathlib import Path
from statistics import median
import sys
import wave


def verify(directory, variant, steps):
    report = json.loads((directory / f"{variant}.json").read_text())
    assert report["status"] == "complete" and report["errors"] == 0
    assert report["steps"] == steps and report["variant"] == variant
    assert report["compute_plan"].endswith("preferred ANE 48/48")
    assert report["cpu_kernels"] == "accelerate"
    rows = report["rows"]
    count = report["requested_repeats"]
    assert count >= 5 and [r["backend"] for r in rows] == ["cpu", "ane"] * count
    assert len({r["sample_count"] for r in rows}) == 1
    assert all(r["thermal_after"] in ("nominal", "fair") and r["status"] == "ok" for r in rows)
    print(variant, report["hardware"], report["tile"], "rows/tile", report["text"])
    times = {}
    for backend in ("cpu", "ane"):
        arm = [r for r in rows if r["backend"] == backend]
        for row in arm:
            assert row["audio_validation"]["finite"] and row["audio_validation"]["rms"] > 1e-6
            assert (row["predictions"] > 0) == (backend == "ane")
            assert row["synthesis_seconds"] > 0 and row["sample_rate"] == 48000
            assert row["stages"]["sampling"]["macs"] == rows[0]["stages"]["sampling"]["macs"]
        with wave.open(str(directory / f"{variant}-{backend}.wav")) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 48000)
            assert wav.getnframes() == arm[-1]["sample_count"]
            assert any(wav.readframes(wav.getnframes()))
        values = times[backend] = [r["synthesis_seconds"] for r in arm]
        print(f"{backend} n={len(arm)} audio={arm[0]['audio_seconds']:.2f}s "
              f"median={median(values):.4f}s [{min(values):.4f}, {max(values):.4f}] "
              f"sampling={median(r['sampling_seconds'] for r in arm):.4f}s "
              f"codec={median(r['codec_seconds'] for r in arm):.4f}s "
              f"calls={arm[0]['predictions']} RTF={median(r['rtf'] for r in arm):.3f}")
    delta = median(times["cpu"]) - median(times["ane"])
    if delta > max(max(t) - min(t) for t in times.values()):
        print(f"CPU time / hybrid time = {median(times['cpu']) / median(times['ane']):.2f}")
    else:
        print("Inconclusive under the full-range criterion")


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("results")
    verify(root, "mf", 4)
    verify(root, "v5", 40)

    for variant in ("mf", "v5"):
        file = f"{variant}-ane.wav"
        original = root / "64" / file
        if original.exists():
            assert original.read_bytes() == (root / file).read_bytes(), f"changed audio for {variant}"
            print(f"{variant}: identical WAV to 64-row export")
