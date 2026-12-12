"""Check device output and summarize warm synthesis times."""
import json
from pathlib import Path
from statistics import median
import sys
import wave


def verify(directory, variant, steps, comparison=False):
    names = ("old", "new") if comparison else ("cpu", "ane")
    suffix = "-compare" if comparison else ""
    report = json.loads((directory / f"{variant}{suffix}.json").read_text())
    assert report["status"] == "complete" and report["errors"] == 0
    assert report["steps"] == steps and report["variant"] == variant
    preferred, total = map(int, report["compute_plan"].split()[-1].split("/"))
    assert preferred == total >= 48
    if comparison:
        assert report["reference_commit"].startswith("98eb3e7")
        assert report["backend"] == "compare" and report["warmup_runs_per_backend"] == 1
    assert report["cpu_kernels"] == "accelerate"
    rows = report["rows"]
    count = report["requested_repeats"]
    assert count >= 5 and [r["backend"] for r in rows] == list(names) * count
    assert len({r["sample_count"] for r in rows}) == 1
    assert all(r["thermal_after"] in ("nominal", "fair") and r["status"] == "ok" for r in rows)
    print(variant, report["hardware"], report["tile"], "rows/tile", report["text"])
    times = {}
    for backend in names:
        arm = [r for r in rows if r["backend"] == backend]
        assert [r["iteration"] for r in arm] == list(range(1, count + 1))
        for row in arm:
            assert row["audio_validation"]["finite"] and row["audio_validation"]["rms"] > 1e-6
            assert (row["predictions"] > 0) == (backend != "cpu")
            assert row["synthesis_seconds"] > 0 and row["sample_rate"] == 48000
            assert row["audio_validation"]["clipped_samples"] == 0
            assert row["thermal_before"] in ("nominal", "fair")
            for stage in ("sampling", "codec"):
                assert row["stages"][stage]["macs"] == rows[0]["stages"][stage]["macs"]
            if backend == "new":
                assert row["matches_old_sample_count"]
                assert row["identical_to_old"] or row["waveform_snr_db"] >= 30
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
    if comparison:
        print("minimum SNR", min(r.get("waveform_snr_db", float("inf")) for r in rows[1::2]), "dB")
    baseline, candidate = (median(times[name]) for name in names)
    delta = baseline - candidate
    if delta > max(max(t) - min(t) for t in times.values()):
        print(f"{names[0]} time / {names[1]} time = {baseline / candidate:.2f}")
    else:
        print("Inconclusive under the full-range criterion")


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) == 2 else Path("results")
    comparison = (root / "mf-compare.json").exists()
    verify(root, "mf", 4, comparison)
    verify(root, "v5", 40, comparison)

    for variant in ("mf", "v5"):
        file = f"{variant}-ane.wav"
        original = root / "64" / file
        if not comparison and original.exists():
            assert original.read_bytes() == (root / file).read_bytes(), f"changed audio for {variant}"
            print(f"{variant}: identical WAV to 64-row export")
