"""The warm-up: a picture of sound back into sound, two ways.

What it is: a spectrogram keeps how loud each pitch band is and throws away
the timing inside each wave (the phase). A vocoder has to invent that timing.
Griffin-Lim does it with maths and no training, by guessing and correcting.
HiFi-GAN is a trained network that has heard what speech sounds like.
Why it exists in a voice agent: nearly every voice ends in a vocoder. Its
speed and its artefacts are the floor under everything else.

The clips are 20 LibriSpeech dev-clean readers. The plan's LJSpeech would
have been another download, and this vocoder works at LibriSpeech's 16 kHz.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache

import numpy as np

from p15_tts import DATA_DIR, DEFAULT_SEED, MODEL_RATE_HZ, OUTPUT_DIR, STORE_DIR, threads
from p15_tts.fetch import model_folder

FFT, HOP, BANDS, LOW_HZ, HIGH_HZ = 1024, 256, 80, 80.0, 7600.0     # what HiFi-GAN was trained on
FLOOR = 1e-10
ROUNDS = 32
CLIPS, CLIP_SECONDS = 20, (3.0, 7.0)


def _to_mel(hz):
    """Slaney's scale: straight below 1 kHz, logarithmic above."""
    hz = np.asarray(hz, dtype=np.float64)
    return np.where(hz < 1000, 3 * hz / 200, 15 + np.log(np.maximum(hz, 1000) / 1000) * 27 / np.log(6.4))


def _to_hz(mel):
    mel = np.asarray(mel, dtype=np.float64)
    return np.where(mel < 15, 200 * mel / 3, 1000 * np.exp(np.log(6.4) * (mel - 15) / 27))


@lru_cache(maxsize=1)
def filters() -> np.ndarray:
    """Bands x frequencies. Each triangle has the same area."""
    centres = _to_hz(np.linspace(_to_mel(LOW_HZ), _to_mel(HIGH_HZ), BANDS + 2))
    bins = np.linspace(0, MODEL_RATE_HZ / 2, FFT // 2 + 1)
    up = (bins - centres[:-2, None]) / (centres[1:-1] - centres[:-2])[:, None]
    down = (centres[2:, None] - bins) / (centres[2:] - centres[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down)) * (2 / (centres[2:] - centres[:-2]))[:, None]


def window() -> np.ndarray:
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FFT) / FFT)


# [S7] sound to picture: short overlapping looks, then 80 loudness bands
def spectrum(audio: np.ndarray) -> np.ndarray:
    """Frames x frequencies, complex: loudness and phase together."""
    x = np.pad(audio.astype(np.float64), FFT // 2, mode="reflect")
    frames = x[np.arange(FFT) + HOP * np.arange(1 + (len(x) - FFT) // HOP)[:, None]]
    return np.fft.rfft(frames * window(), axis=1)


def rebuild(spec: np.ndarray, length: int) -> np.ndarray:
    """Overlap and add the frames back into one wave."""
    frames = np.fft.irfft(spec, n=FFT, axis=1) * window()
    out, weight = np.zeros(FFT + HOP * (len(spec) - 1)), np.zeros(FFT + HOP * (len(spec) - 1))
    for i, frame in enumerate(frames):
        out[i * HOP: i * HOP + FFT] += frame
        weight[i * HOP: i * HOP + FFT] += window() ** 2
    out = (out / np.maximum(weight, 1e-8))[FFT // 2:][:length]
    return np.pad(out, (0, length - len(out)))


def log_mel(audio: np.ndarray) -> np.ndarray:
    return np.log10(np.maximum(np.abs(spectrum(audio)) @ filters().T, FLOOR)).astype(np.float32)


# [S8] guess the phase, rebuild, keep the phase that came back, repeat
def griffin_lim(mel: np.ndarray, length: int, rounds: int = ROUNDS, seed: int = DEFAULT_SEED) -> np.ndarray:
    loudness = np.maximum(10.0 ** mel.astype(np.float64) @ np.linalg.pinv(filters()).T, 0)
    spec = loudness * np.exp(2j * np.pi * np.random.default_rng(seed).random(loudness.shape))
    for _ in range(rounds):
        spec = loudness * np.exp(1j * np.angle(spectrum(rebuild(spec, length))))
    return rebuild(spec, length).astype(np.float32)


@lru_cache(maxsize=1)
def _network():
    import torch
    from transformers import SpeechT5HifiGan

    torch.set_num_threads(threads())
    return SpeechT5HifiGan.from_pretrained(model_folder("hifigan"), local_files_only=True).eval()


def hifi_gan(mel: np.ndarray, length: int) -> np.ndarray:
    import torch

    with torch.inference_mode():
        audio = _network()(torch.from_numpy(mel)).numpy()
    return np.pad(audio, (0, max(0, length - len(audio))))[:length]


@lru_cache(maxsize=1)
def _judge():
    import torch

    return torch.jit.load(str(DATA_DIR / "p14_models/utmos-cpu.jit"), map_location="cpu").eval()


def predicted_mos(audio: np.ndarray) -> float:
    """UTMOS version 1: a guess at what listeners would say, 1 to 5. Trained on English."""
    import torch

    pcm = torch.from_numpy((np.clip(audio, -1, 1) * 32767).astype(np.int16))[None]
    with torch.inference_mode():
        return float(_judge()(pcm))


def pick_clips(count: int, seed: int) -> list:
    """One clip from each reader, so no single voice decides the result."""
    import soundfile

    rng, chosen = np.random.default_rng(seed), []
    for folder in rng.permutation(sorted((DATA_DIR / "LibriSpeech/dev-clean").iterdir()))[:count]:
        paths = [p for p in sorted(folder.rglob("*.flac")) if CLIP_SECONDS[0] <= soundfile.info(str(p)).duration <= CLIP_SECONDS[1]]
        chosen.append(paths[rng.integers(len(paths))])
    return chosen


def run_vocoder(args) -> None:
    import soundfile

    makers = {"original": lambda mel, audio: audio, "Griffin-Lim": lambda mel, audio: griffin_lim(mel, len(audio), args.rounds, args.seed),
              "HiFi-GAN": lambda mel, audio: hifi_gan(mel, len(audio))}
    rows = {name: [] for name in makers}
    hifi_gan(np.zeros((20, BANDS), np.float32), 1)          # load the network before timing it
    for path in pick_clips(args.clips, args.seed):
        audio = soundfile.read(str(path), dtype="float32")[0]
        mel = log_mel(audio)
        for name, make in makers.items():
            begin = time.perf_counter()
            made = make(mel, audio)
            work = time.perf_counter() - begin
            rows[name].append({"clip": path.stem, "mos": predicted_mos(made), "seconds": len(audio) / MODEL_RATE_HZ, "work": work,
                               "mel_error": float(np.abs(log_mel(made) - mel).mean())})
            out = STORE_DIR / "vocoder" / f"{path.stem}-{name}.wav"
            out.parent.mkdir(parents=True, exist_ok=True)
            soundfile.write(str(out), made, MODEL_RATE_HZ)
    print(f"{args.clips} LibriSpeech readers, one clip each, {threads()} thread")
    print(f"{'made by':12s} {'predicted quality':>17s} {'log-mel error':>14s} {'work per second':>16s}")
    for name, found in rows.items():
        work = sum(r["work"] for r in found) / sum(r["seconds"] for r in found)
        print(f"{name:12s} {np.mean([r['mos'] for r in found]):17.2f} {np.mean([r['mel_error'] for r in found]):14.3f} "
              + (f"{work:16.3f}" if name != "original" else f"{'-':>16s}"))
    (OUTPUT_DIR / "vocoder.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", type=int, default=CLIPS)
    parser.add_argument("--rounds", type=int, default=ROUNDS, help="Griffin-Lim corrections")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run_vocoder(parser.parse_args())
