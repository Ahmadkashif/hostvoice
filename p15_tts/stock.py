"""The stock voices: Kokoro-82M reading Spanish or English.

What it is: espeak-ng turns text into phonemes, and Kokoro turns phonemes
into 24 kHz audio. A Kokoro voice is a table of style vectors, so an English
voice can also be handed Spanish phonemes.
Why it exists in a voice agent: the stock Spanish voice is "the new host" a
network would hire. It is the baseline the clone has to beat. The English
phoneme table is adapted from lockline (P16).
"""
from __future__ import annotations

import ctypes
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from p15_tts import DATA_DIR, VOICE_RATE_HZ, threads

KOKORO_DIR = DATA_DIR / "kokoro_onnx"
VOICE_DIRS = (KOKORO_DIR / "voices", DATA_DIR / "p13_telephony/voices")
SPANISH_VOICES = ("ef_dora", "em_alex", "em_santa")
ENGLISH_VOICES = ("af_bella", "af_heart", "af_nicole", "am_fenrir", "am_michael", "am_puck", "bf_emma", "bm_george")
STYLE_SIZE = 256
MAX_PHONEMES = 480                              # Kokoro's limit is 510 symbols
GAP_S = 0.25                                    # silence put between sentences
AUDIBLE = 0.01                                  # of full scale: about -40 dBFS
KEEP_EDGE_S = 0.03
ESPEAK_RETRIEVAL, ESPEAK_UTF8 = 1, 1
ESPEAK_IPA_WITH_TIES = (ord("^") << 8) | 0x80 | 0x02
ESPEAK_VOICES = {"en": b"en-us", "es": b"es"}
# espeak writes some sounds with several symbols where Kokoro was trained on one.
SHARED = (("a^ɪ", "I"), ("a^ʊ", "W"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("o^ʊ", "O"), ("ə^ʊ", "Q"))
ENGLISH_ONLY = (("ə^l", "ᵊl"), ("ʔn̩", "tᵊn"), ("ʔ", "t"), ("ʲ", ""), ("ɚ", "əɹ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɪə", "iə"),
                ("r", "ɹ"), ("x", "k"), ("ç", "k"), ("ɐ", "ə"), ("ɬ", "l"), ("̃", ""), ("ɾ", "T"), ("ː", ""), ("ɹɹ", "ɹ"))
PUNCTUATION = re.compile(r"([,.?!;:]+)\s*")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def _espeak():
    import espeakng_loader

    library = ctypes.CDLL(espeakng_loader.get_library_path())
    library.espeak_TextToPhonemes.restype = ctypes.c_char_p
    library.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
    if library.espeak_Initialize(ESPEAK_RETRIEVAL, 0, espeakng_loader.get_data_path().encode(), 0) < 0:
        raise RuntimeError("espeak-ng did not start")
    return library


def _sounds(text: str, language: str) -> str:
    library = _espeak()
    if library.espeak_SetVoiceByName(ESPEAK_VOICES[language]) != 0:
        raise RuntimeError(f"espeak-ng does not know {language}")
    pointer, parts = ctypes.c_char_p(text.encode()), []
    while pointer.value:
        parts.append(library.espeak_TextToPhonemes(ctypes.byref(pointer), ESPEAK_UTF8, ESPEAK_IPA_WITH_TIES).decode())
    return " ".join(parts)


# [S6] text to phonemes, keeping the punctuation that carries the pauses
@lru_cache(maxsize=2048)
def phonemes(text: str, language: str) -> str:
    out = []
    for i, piece in enumerate(PUNCTUATION.split(re.sub("[¿¡]", "", text).strip())):
        if i % 2:
            out.append(piece[0] + " ")
        elif piece.strip():
            sounds = _sounds(piece, language)
            for old, new in SHARED + (ENGLISH_ONLY if language == "en" else ()):
                sounds = sounds.replace(old, new)
            out.append(re.sub(r"(\S)̩", r"ᵊ\1", sounds.replace("^", "")).strip())
    return "".join(out).strip()


def voice_file(voice: str) -> Path:
    for folder in VOICE_DIRS:
        if (folder / f"{voice}.bin").exists():
            return folder / f"{voice}.bin"
    raise FileNotFoundError(f"no Kokoro voice called {voice}")


def trim(audio: np.ndarray, rate_hz: int = VOICE_RATE_HZ) -> np.ndarray:
    """Cuts the silence at both ends, leaving 30 ms so the cut doesn't click."""
    loud = np.flatnonzero(np.abs(audio) > AUDIBLE)
    if not len(loud):
        return audio[:0]
    edge = int(KEEP_EDGE_S * rate_hz)
    return audio[max(0, loud[0] - edge): loud[-1] + edge]


@lru_cache(maxsize=1)
def _engine():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads(), 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = onnxruntime.InferenceSession(str(KOKORO_DIR / "onnx/model.onnx"), options, providers=["CPUExecutionProvider"])
    return session, json.loads((KOKORO_DIR / "tokenizer.json").read_text())["model"]["vocab"]


def say_sentence(text: str, voice: str, language: str, speed: float = 1.0) -> np.ndarray:
    """One sentence to 24 kHz audio, trimmed."""
    session, symbols = _engine()
    sounds = phonemes(text, language)
    unknown = sorted({c for c in sounds if c not in symbols})
    if unknown:
        raise ValueError(f"Kokoro has no symbol for {unknown} in {sounds}")
    if len(sounds) > MAX_PHONEMES:
        raise ValueError(f"{len(sounds)} phonemes in one sentence; the limit is {MAX_PHONEMES}")
    ids = [symbols[c] for c in sounds]
    style = np.fromfile(voice_file(voice), dtype=np.float32).reshape(-1, 1, STYLE_SIZE)[len(ids)]
    feed = {"input_ids": np.array([[0, *ids, 0]], dtype=np.int64), "style": style, "speed": np.array([speed], dtype=np.float32)}
    return trim(session.run(None, feed)[0].ravel())


def say(text: str, voice: str, language: str, speed: float = 1.0) -> np.ndarray:
    """Any length: sentence by sentence, with a short pause between."""
    gap, pieces = np.zeros(int(GAP_S * VOICE_RATE_HZ), dtype=np.float32), []
    for sentence in filter(None, SENTENCE_END.split(text.strip())):
        pieces += [say_sentence(sentence, voice, language, speed), gap]
    return np.concatenate(pieces[:-1])
