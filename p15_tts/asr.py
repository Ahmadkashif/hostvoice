"""Can the words be understood? Whisper listens to the Spanish, and we count.

What it is: faster-whisper small, set to Spanish, plus word error rate and
two flags: a skip (three words in a row missing) and a repeat or runaway
(three extra words in a row).
Why it exists in a voice agent: a voice can sound right and say the wrong
thing. Skips and repeats are how LLM-style speech fails. Whisper makes
mistakes too, so compare voices with each other, not with zero.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from p15_tts import MODEL_RATE_HZ, VOICE_RATE_HZ, threads
from p15_tts.normalize_es import normalize

SCORER, CHECKER = "whisper", "checker"      # small scores; base decides on retries. Never the same model.
RUN = 3                 # words in a row that make a skip or a repeat


@dataclass(frozen=True)
class Heard:
    text: str
    errors: int
    words: int
    skipped: bool
    repeated: bool


def plain_words(text: str) -> list[str]:
    """Lowercase words without accents or punctuation. ñ stays: it is another letter."""
    text = unicodedata.normalize("NFD", text.lower().replace("ñ", "\0"))
    text = "".join(c for c in text if not unicodedata.combining(c)).replace("\0", "ñ")
    return re.findall(r"[a-zñ]+", text)


def heard_words(text: str) -> list[str]:
    """Whisper writes digits, sometimes with English commas. Say them as words before counting."""
    text = re.sub(r"(?<=\d)[,.](?=\d{3}\b)", "", text)
    return plain_words(normalize(text))


# [S17] line the two up, then count what differs
def align(said: list[str], heard: list[str]) -> list[str]:
    """One letter per step: = same, s swapped, d missing, i extra."""
    cost = np.zeros((len(said) + 1, len(heard) + 1), dtype=int)
    cost[:, 0], cost[0, :] = np.arange(len(said) + 1), np.arange(len(heard) + 1)
    for i, a in enumerate(said, 1):
        for j, b in enumerate(heard, 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (a != b), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    steps, i, j = [], len(said), len(heard)
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (said[i - 1] != heard[j - 1]):
            steps.append("=" if said[i - 1] == heard[j - 1] else "s")
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            steps.append("d")
            i -= 1
        else:
            steps.append("i")
            j -= 1
    return steps[::-1]


def compare(reference: str, transcript: str) -> Heard:
    said = plain_words(reference)
    steps = "".join(align(said, heard_words(transcript)))
    return Heard(transcript, len(steps) - steps.count("="), len(said), "d" * RUN in steps, "i" * RUN in steps)


def wer(results: list[Heard]) -> float:
    """Errors over words, for all the lines together, in percent."""
    return 100 * sum(r.errors for r in results) / sum(r.words for r in results)


@lru_cache(maxsize=2)
def _ears(model: str):
    from faster_whisper import WhisperModel

    from p15_tts.fetch import model_folder

    return WhisperModel(str(model_folder(model)), device="cpu", compute_type="int8", cpu_threads=threads())


def listen(audio: np.ndarray, rate_hz: int = VOICE_RATE_HZ, model: str = SCORER) -> str:
    import soxr

    segments, _ = _ears(model).transcribe(soxr.resample(audio, rate_hz, MODEL_RATE_HZ), language="es", beam_size=5,
                                     condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segments)
