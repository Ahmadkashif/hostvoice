"""Does this sound like the same person? One speaker model, one score.

What it is: WeSpeaker's ECAPA-TDNN turns a clip into 192 numbers. Two clips
are compared by cosine: 1 means the same direction, about 0 means unrelated.
Why it exists in a voice agent: "it sounds like the host" needs a number, and
the number needs a scale. `calibrate` measures what the same person, another
person and another language score, so a clone's score can be read.

This is not the network Chatterbox uses to copy the voice. A cloner graded by
its own encoder would mark its own homework. The spectrogram step is adapted
from pagecheck (P13), and it uses Kaldi's recipe.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from p15_tts import DATA_DIR, MODEL_RATE_HZ, VOICE_RATE_HZ, threads

MODEL_PATH = DATA_DIR / "p13_telephony/models/ecapa512.onnx"
WINDOW, HOP, FFT_SIZE = 400, 160, 512           # 25 ms and 10 ms at 16 kHz
MEL_BANDS, LOW_HZ, HIGH_HZ = 80, 20.0, 8000.0
PRE_EMPHASIS, INT16_SCALE = 0.97, 32768.0
MIN_SECONDS = 0.5


@lru_cache(maxsize=1)
def mel_filters() -> np.ndarray:
    def mel(hz):
        return 1127.0 * np.log1p(np.asarray(hz) / 700.0)

    centres = np.linspace(mel(LOW_HZ), mel(HIGH_HZ), MEL_BANDS + 2)
    bins = mel(np.arange(FFT_SIZE // 2) * MODEL_RATE_HZ / FFT_SIZE)
    up = (bins - centres[:-2, None]) / (centres[1:-1] - centres[:-2])[:, None]
    down = (centres[2:, None] - bins) / (centres[2:] - centres[1:-1])[:, None]
    return np.maximum(0.0, np.minimum(up, down))


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Frames x 80, each band's average removed."""
    x = audio.astype(np.float64) * INT16_SCALE
    frames = x[np.arange(WINDOW) + HOP * np.arange(1 + (len(x) - WINDOW) // HOP)[:, None]]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1] * (1 - PRE_EMPHASIS), frames[:, 1:] - PRE_EMPHASIS * frames[:, :-1]], axis=1)
    power = np.abs(np.fft.rfft(frames * np.hamming(WINDOW), n=FFT_SIZE, axis=1)[:, :FFT_SIZE // 2]) ** 2
    logs = np.log(np.maximum(power @ mel_filters().T, np.finfo(np.float32).eps))
    return (logs - logs.mean(axis=0)).astype(np.float32)


@lru_cache(maxsize=1)
def _model():
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads(), 1
    return onnxruntime.InferenceSession(str(MODEL_PATH), options, providers=["CPUExecutionProvider"])


# [S14] a clip becomes a direction
def embed(audio: np.ndarray, rate_hz: int = VOICE_RATE_HZ) -> np.ndarray:
    """One clip to one vector of length 1."""
    import soxr

    if rate_hz != MODEL_RATE_HZ:
        audio = soxr.resample(audio, rate_hz, MODEL_RATE_HZ)
    if len(audio) < MIN_SECONDS * MODEL_RATE_HZ:
        raise ValueError("too short to tell whose voice it is")
    vector = _model().run(None, {"feats": log_mel(audio)[None]})[0][0]
    return vector / np.linalg.norm(vector)


def pieces(audio: np.ndarray, seconds: float = 4.0, rate_hz: int = VOICE_RATE_HZ) -> list[np.ndarray]:
    """Cuts a long recording at its pauses, about as long as one test line. Short clips score lower."""
    from p15_tts.clone import pauses

    out, start = [], 0.0
    for begin, end in [*pauses(audio, rate_hz), (len(audio) / rate_hz,) * 2]:
        if begin - start >= seconds:
            out.append(audio[int(start * rate_hz): int(begin * rate_hz)])
            start = end
    return out


@lru_cache(maxsize=None)
def host_vector(host: str, ref_seconds: float) -> np.ndarray:
    """The host's English, without the seconds the cloner heard."""
    from p15_tts.audio import load
    from p15_tts.clone import reference_span
    from p15_tts.hosts import recordings

    audio = load(recordings(host)[0], VOICE_RATE_HZ)
    end = reference_span(audio, ref_seconds)[1]
    return embed(audio[int(end * VOICE_RATE_HZ):])


def score(audio: np.ndarray, host: str, ref_seconds: float) -> float:
    return float(embed(audio) @ host_vector(host, ref_seconds))
