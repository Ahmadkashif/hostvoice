"""Reading and writing sound files, and the label every made file carries.

Why it exists in a voice agent: a cloned voice should say what it is. Each
file written here has "synthetic" in its header, so the label travels with
the file. It is a label, not a watermark: anyone can strip it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from p15_tts import VOICE_RATE_HZ

LABELS = {"stand-in": "Synthetic stand-in voice (Kokoro). Not the owner.",
          "stock": "Synthetic stock voice (Kokoro).",
          "clone": "Synthetic speech in a cloned voice (Chatterbox). Not a recording."}


def load(path: Path, rate_hz: int) -> np.ndarray:
    """Mono float audio at the rate asked for."""
    import soundfile
    import soxr

    audio, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return audio if rate == rate_hz else soxr.resample(audio, rate, rate_hz).astype(np.float32)


def save(path: Path, audio: np.ndarray, kind: str, rate_hz: int = VOICE_RATE_HZ) -> Path:
    """Writes a labelled 16-bit WAV. The file appears only when it is complete."""
    import soundfile

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.wav")
    with soundfile.SoundFile(str(part), "w", rate_hz, 1, "PCM_16") as out:
        out.comment = LABELS[kind]
        out.write(np.clip(audio, -1, 1))
    part.rename(path)
    return path


def label(path: Path) -> str:
    import soundfile

    with soundfile.SoundFile(str(path)) as source:
        return source.comment
