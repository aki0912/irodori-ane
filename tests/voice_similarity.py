"""Extract local speaker embeddings and print all pairwise cosine similarities.

Example environment: build/voice-metric/venv/bin/python
Requires numpy, scipy and sherpa-onnx. Inputs are mono PCM16 WAVs. Resampling
to 16 kHz uses scipy's polyphase low-pass filter. No remote service is called.
Cosine scores describe this model's speaker embeddings, not perceptual quality
or an identity decision. The VoxCeleb WeSpeaker model is English-trained, so
Japanese synthetic voices need listening evaluation alongside these scores.
"""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import math
from pathlib import Path
import wave

import numpy as np
from scipy.signal import resample_poly
import sherpa_onnx


def read_audio(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth()) != (1, 2):
            raise ValueError(f"expected mono PCM16 WAV: {path.name}")
        rate = wav.getframerate()
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
    if not audio.size or not np.isfinite(audio).all() or np.sqrt(np.mean(audio**2)) < 1e-6:
        raise ValueError(f"empty, non-finite or silent input: {path.name}")
    seconds = len(audio) / rate
    divisor = math.gcd(rate, 16000)
    if rate != 16000:
        audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
    return audio, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--npz", type=Path, help="also save normalized embeddings, keyed by WAV filename")
    args = parser.parse_args()
    names = [path.name for path in args.wav]
    if len(names) != len(set(names)):
        parser.error("WAV filenames must be unique")
    config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(args.model), num_threads=1, provider="cpu")
    if not config.validate():
        parser.error("invalid speaker embedding model")
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)
    embeddings, files = {}, []
    for path in args.wav:
        audio, seconds = read_audio(path)
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=audio)
        stream.input_finished()
        if not extractor.is_ready(stream):
            raise ValueError(f"insufficient speech for an embedding: {path.name}")
        embedding = np.asarray(extractor.compute(stream), dtype=np.float64).flatten()
        norm = np.linalg.norm(embedding)
        if not np.isfinite(embedding).all() or norm <= 0:
            raise ValueError(f"invalid embedding: {path.name}")
        embeddings[path.name] = embedding / norm
        files.append({"file": path.name, "duration_seconds": seconds, "shorter_than_3_seconds": seconds < 3})
    if args.npz:
        np.savez(args.npz, **embeddings)
    with args.model.open("rb") as model_file:
        digest = hashlib.file_digest(model_file, "sha256").hexdigest()
    print(json.dumps({
        "model": args.model.name,
        "model_sha256": digest,
        "sherpa_onnx_version": importlib.metadata.version("sherpa-onnx"),
        "embedding_dimensions": extractor.dim,
        "preprocessing": "16 kHz polyphase resampling, full clip, no VAD, no gain normalization",
        "interpretation": "Cosine similarity of speaker embeddings. No calibrated identity threshold or perceptual quality score.",
        "files": files,
        "pairs": [{"a": a, "b": b, "cosine_similarity": float(np.clip(embeddings[a] @ embeddings[b], -1, 1))}
                  for a, b in itertools.combinations(names, 2)],
    }, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
