"""Describe three mono PCM16 WAVs and compare their common audio band.

Usage: python tests/mf_quality.py original.wav w384.wav w768.wav
These measurements describe similarity and signal validity, not listening quality.
The inputs should use the same generated latent sequence. No time alignment or
time stretching is applied. Only the overlapping duration is compared.
"""

import argparse
import json
import wave

import numpy as np


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth()) != (1, 2):
            raise ValueError("expected mono PCM16 WAV")
        rate = wav.getframerate()
        if rate not in (24000, 48000):
            raise ValueError("expected 24 or 48 kHz WAV")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    if not pcm.size:
        raise ValueError("empty WAV")
    return pcm.astype(np.float64) / 32768, rate


def db(value):
    return float(20 * np.log10(max(float(value), 1e-12)))


def describe(audio, rate):
    spectrum = abs(np.fft.rfft(audio)) ** 2
    high = len(audio) * 12000 // rate + 1
    energy = float(spectrum.sum())
    return {
        "sample_rate": rate,
        "samples": len(audio),
        "duration_seconds": len(audio) / rate,
        "finite": bool(np.isfinite(audio).all()),
        "peak": float(abs(audio).max()),
        "rms_dbfs": db(np.sqrt(np.mean(audio**2))),
        "dc_offset": float(audio.mean()),
        # write_wav scales both signs by 32767 after clamping.
        "pcm_limit_samples": int(np.count_nonzero(np.abs(audio) >= 32767 / 32768)),
        "near_zero_sample_fraction": float(np.mean(abs(audio) <= 1 / 32768)),
        "silent": bool(np.sqrt(np.mean(audio**2)) < 1e-6),
        "energy_above_12khz_fraction": float(spectrum[high:].sum() / energy) if energy else None,
    }


def at_24khz(audio, rate):
    if rate == 24000:
        return audio
    # Ideal low-pass FFT resampling. Its periodic edge assumption affects the
    # clip boundary, so spectral comparisons omit the first and last 25 ms.
    count = len(audio) // 2
    spectrum = np.fft.rfft(audio)[: count // 2 + 1].copy()
    if count % 2 == 0:
        spectrum[-1] = 2 * spectrum[-1].real
    return np.fft.irfft(spectrum, n=count) * count / len(audio)


def spectrogram(audio):
    frames = np.lib.stride_tricks.sliding_window_view(audio, 512)[::240]
    return abs(np.fft.rfft(frames * np.hanning(512)))


def compare(reference, candidate):
    count = min(len(reference), len(candidate))
    a, b = reference[:count], candidate[:count]
    a_rms, b_rms = np.sqrt(np.mean(a**2)), np.sqrt(np.mean(b**2))
    result = {
        "compared_seconds": count / 24000,
        "candidate_duration_difference_seconds": (len(candidate) - len(reference)) / 24000,
        "candidate_rms_difference_db": db(b_rms) - db(a_rms),
    }
    if count < 1800 or min(a_rms, b_rms) < 1e-6:
        result["spectral_comparison"] = "unavailable for short or silent audio"
        return result
    # Normalize gain for spectral shape comparisons. Report the gain difference
    # independently so a change in loudness remains visible.
    a = spectrogram((a / a_rms)[600:-600])
    b = spectrogram((b / b_rms)[600:-600])
    band = (np.fft.rfftfreq(512, 1 / 24000) >= 100) & (np.fft.rfftfreq(512, 1 / 24000) <= 10000)
    active = np.sum(a**2, axis=1) > np.max(np.sum(a**2, axis=1)) * 1e-4
    floor = max(float(a.max()), float(b.max())) * 1e-4
    a = 20 * np.log10(np.maximum(a[active][:, band], floor))
    b = 20 * np.log10(np.maximum(b[active][:, band], floor))
    per_frame_rms = np.sqrt(np.mean((a - b) ** 2, axis=1))
    corr = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    result.update(
        active_frames=int(active.sum()),
        log_spectrum_correlation=float(corr) if np.isfinite(corr) else None,
        log_spectrum_rmse_db=float(np.sqrt(np.mean((a - b) ** 2))),
        median_frame_log_spectrum_rmse_db=float(np.median(per_frame_rms)),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original")
    parser.add_argument("w384")
    parser.add_argument("w768")
    args = parser.parse_args()
    signals, report = {}, {}
    for name in ("original", "w384", "w768"):
        audio, rate = read_wav(getattr(args, name))
        signals[name] = at_24khz(audio, rate)
        report[name] = describe(audio, rate)
    print(json.dumps({
        "method": "24 kHz FFT resampling, 100–10000 Hz STFT, RMS-normalized spectra, 80 dB floor, reference-active frames, no alignment",
        "interpretation": "Signal similarity and validity only. Listening quality requires listening evaluation.",
        "signals": report,
        "versus_original": {name: compare(signals["original"], signals[name]) for name in ("w384", "w768")},
        "w768_versus_w384": compare(signals["w384"], signals["w768"]),
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
