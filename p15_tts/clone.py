"""The clone: Chatterbox Multilingual, run from its ONNX export.

What it is: three steps. The speech encoder turns seconds of the host into
numbers. A language model writes speech tokens, 25 for each second, one after
another. The decoder turns those tokens into 24 kHz audio in the host's voice.
Why it exists in a voice agent: this is LLM-style text to speech, with its
strengths (it copies a voice from seconds) and its faults (it is slow on a
CPU, and it can skip, repeat or fail to stop).

The loop follows Resemble's code. The export is a community one, and its
example leaves out classifier-free guidance. It is put back here: the model
also runs without the text, and the difference is what the text asked for.
"""
from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from p15_tts import DEFAULT_SEED, STORE_DIR, VOICE_RATE_HZ, threads
from p15_tts.fetch import model_folder

START, STOP = 6561, 6562                # special speech tokens; real ones are 0 to 6560
LAYERS, HEADS, HEAD_SIZE = 30, 16, 64
TOKENS_PER_SECOND = 25
PAUSE_S, PAUSE_LEVEL = 0.2, 0.01
SKIP_OPENING_S = 5.0                    # the consent line or the stand-in label comes first
SPOKEN_AS = ((":", ","), (";", ","), ("...", ","), ("…", ","), ("—", "-"), ("–", "-"))


@dataclass(frozen=True)
class Settings:
    """Every knob of the clone. Chosen on the dev lines, then frozen."""
    ref_seconds: float = 10.0
    exaggeration: float = 0.5
    repetition_penalty: float = 1.2
    guidance: float = 0.5               # as in the original; it doubles the token work
    temperature: float = 0.8            # 0 always takes the likeliest token
    min_p: float = 0.05
    max_tokens: int = 750               # 30 s
    seed: int = DEFAULT_SEED
    language_tag: str = "es"
    raw_text: bool = False              # the export example's way: no lowercase, accents left joined
    ignore_stop: bool = False           # the fault


@dataclass
class Made:
    audio: np.ndarray
    tokens: int = 0
    write_s: float = 0.0                # the language model
    decode_s: float = 0.0
    stopped: bool = True                # False: it ran into max_tokens
    problems: list[str] = field(default_factory=list)

    @property
    def seconds(self) -> float:
        return len(self.audio) / VOICE_RATE_HZ


@lru_cache(maxsize=3)
def session(name: str):
    """One of the four graphs, on the CPU. The encoder is large and used once, so it isn't kept."""
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads(), 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.log_severity_level = 3
    # Planning which buffers to share took 92 s for the decoder's 24,000 steps. Without it, loading takes 5 s.
    options.enable_mem_reuse = name != "conditional_decoder"
    return onnxruntime.InferenceSession(str(model_folder("chatterbox") / f"onnx/{name}.onnx"), options, providers=["CPUExecutionProvider"])


# [S9] the seconds of the host that the cloner hears
def pauses(audio: np.ndarray, rate_hz: int = VOICE_RATE_HZ) -> list[tuple[float, float]]:
    """(start, end) in seconds of every quiet stretch of at least 0.2 s."""
    step = rate_hz // 100
    frames = audio[: len(audio) // step * step].reshape(-1, step)
    quiet = np.concatenate([[False], np.sqrt((frames ** 2).mean(axis=1)) < PAUSE_LEVEL, [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(int))).reshape(-1, 2) / 100
    return [(float(a), float(b)) for a, b in edges if b - a >= PAUSE_S]


def reference_span(audio: np.ndarray, seconds: float) -> tuple[float, float]:
    """Whole phrases, after the opening line, no longer than asked for."""
    found = pauses(audio)
    start = next((end for _, end in found if end >= SKIP_OPENING_S), 0.0)
    ends = [begin for begin, _ in found if start + seconds / 2 <= begin <= start + seconds]
    return start, ends[-1] if ends else min(start + seconds, len(audio) / VOICE_RATE_HZ)


@dataclass(frozen=True)
class Voice:
    """What the encoder keeps of a host. Saved in data/, never committed."""
    prompt: np.ndarray                  # goes in front of the text
    tokens: np.ndarray                  # the reference as speech tokens
    speaker: np.ndarray                 # the cloner's own speaker vector, 192 numbers
    features: np.ndarray                # the reference as a spectrogram

    @classmethod
    def of(cls, host: str, seconds: float) -> "Voice":
        from p15_tts.audio import load
        from p15_tts.hosts import recordings

        reference, _ = recordings(host)             # the consent check runs here, every time
        path = STORE_DIR / host / f"voice-{seconds:g}s.npz"
        if not path.exists() or path.stat().st_mtime < reference.stat().st_mtime:
            audio = load(reference, VOICE_RATE_HZ)
            start, end = reference_span(audio, seconds)
            cls.encode(audio[int(start * VOICE_RATE_HZ): int(end * VOICE_RATE_HZ)], path)
        with np.load(path) as saved:
            return cls(**{name: saved[name] for name in ("prompt", "tokens", "speaker", "features")})

    @staticmethod
    def encode(audio: np.ndarray, path: Path) -> None:
        values = session.__wrapped__("speech_encoder").run(None, {"audio_values": audio[None].astype(np.float32)})
        np.savez(path, **dict(zip(("prompt", "tokens", "speaker", "features"), values)))


def clean_text(text: str, raw: bool = False) -> str:
    """The original model's own preparation: simple punctuation, lowercase, accents split off."""
    text = " ".join(text.split())
    for old, new in SPOKEN_AS:
        text = text.replace(old, new)
    text = text if re.search(r"[.!?,-]$", text) else text + "."
    return text if raw else unicodedata.normalize("NFKD", text.lower())


# [S10] choosing the next speech token
def pick(scores: np.ndarray, used: np.ndarray, settings: Settings, rng: np.random.Generator) -> int:
    scores = scores.astype(np.float64).copy()
    scores[used] = np.where(scores[used] < 0, scores[used] * settings.repetition_penalty, scores[used] / settings.repetition_penalty)
    if settings.ignore_stop:
        scores[STOP] = -np.inf
    if settings.temperature == 0:
        return int(scores.argmax())
    scores /= settings.temperature
    chance = np.exp(scores - scores.max())
    chance[chance < settings.min_p] = 0         # chance is relative to the best token here
    return int(rng.choice(len(chance), p=chance / chance.sum()))


class Cloner:
    """One host's voice, ready to read lines."""

    def __init__(self, host: str, settings: Settings = Settings()):
        import onnxruntime

        self.host, self.settings = host, settings
        self.voice = Voice.of(host, settings.ref_seconds)
        onnxruntime.set_seed(settings.seed)     # the decoder starts from random noise
        self.embed, self.writer = session("embed_tokens"), session("language_model_q4")

    @cached_property
    def decoder(self):
        return session("conditional_decoder")

    @cached_property
    def tokenizer(self):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(model_folder("chatterbox") / "tokenizer.json"))

    def text_ids(self, text: str) -> np.ndarray:
        cleaned = clean_text(text, self.settings.raw_text)
        return np.array([self.tokenizer.encode(f"[{self.settings.language_tag}]{cleaned}").ids], dtype=np.int64)

    @cached_property
    def text_table(self) -> np.ndarray:
        """The word part of the text embedding, read from the export's own weights."""
        import onnx
        from onnx.numpy_helper import to_array

        folder = model_folder("chatterbox") / "onnx"
        graph = onnx.load(str(folder / "embed_tokens.onnx"), load_external_data=False).graph
        weights = next(w for w in graph.initializer if w.name == "text_emb.weight")
        return to_array(weights, base_dir=str(folder))

    # [S11] guidance: the same prompt with its words blanked out
    def _prompt(self, ids: np.ndarray) -> np.ndarray:
        """One row, or two when guidance is on. The second keeps the positions and loses the words."""
        places = np.where(ids >= START, 0, np.arange(ids.shape[1])[None] - 1)
        row = np.concatenate([self.voice.prompt, self._embed(ids, places)], axis=1)
        if not self.settings.guidance:
            return row
        blank, words = row.copy(), np.flatnonzero(ids[0] < START)
        blank[0, self.voice.prompt.shape[1] + words] -= self.text_table[ids[0, words]]
        return np.concatenate([row, blank])

    def _embed(self, ids: np.ndarray, positions: np.ndarray) -> np.ndarray:
        return self.embed.run(None, {"input_ids": ids, "position_ids": positions,
                                     "exaggeration": np.array([self.settings.exaggeration], dtype=np.float32)})[0]

    # [S10] text in, speech tokens out, one at a time
    def write(self, text: str) -> tuple[list[int], bool]:
        """Returns (tokens, whether it chose to stop)."""
        import onnxruntime

        step = self._prompt(self.text_ids(text))
        rows = len(step)
        wrap = onnxruntime.OrtValue.ortvalue_from_numpy
        empty = np.zeros((rows, HEADS, 0, HEAD_SIZE), dtype=np.float32)
        names = [f"{layer}.{part}" for layer in range(LAYERS) for part in ("key", "value")]
        memory = {f"past_key_values.{n}": wrap(empty) for n in names}
        rng, written, length = np.random.default_rng(self.settings.seed), [START], 0
        for i in range(self.settings.max_tokens):
            length += step.shape[1]
            feed = {"inputs_embeds": wrap(step), "attention_mask": wrap(np.ones((rows, length), dtype=np.int64)), **memory}
            scores, *kept = self.writer.run_with_ort_values(None, feed)
            last = scores.numpy()[:, -1]
            guided = last[0] + self.settings.guidance * (last[0] - last[-1])
            token = pick(guided, np.unique(written), self.settings, rng)
            if token == STOP:
                return written[1:], True
            written.append(token)
            memory = {f"past_key_values.{n}": value for n, value in zip(names, kept)}
            step = self._embed(np.array([[token]], dtype=np.int64), np.array([[i + 1]], dtype=np.int64)).repeat(rows, axis=0)
        return written[1:], False

    # [S12] speech tokens to sound: the reference goes first, so the voice carries on
    def decode(self, tokens: list[int]) -> np.ndarray:
        real = [t for t in tokens if t < START]
        joined = np.concatenate([self.voice.tokens, np.array([real], dtype=np.int64)], axis=1)
        return self.decoder.run(None, {"speech_tokens": joined, "speaker_embeddings": self.voice.speaker,
                                       "speaker_features": self.voice.features})[0].ravel()

    def say(self, text: str) -> Made:
        """One sentence. The text should already be normalized."""
        from p15_tts.stock import trim

        begin = time.perf_counter()
        tokens, stopped = self.write(text)
        written = time.perf_counter()
        audio = trim(self.decode(tokens)) if tokens else np.zeros(0, dtype=np.float32)
        return Made(audio, len(tokens), written - begin, time.perf_counter() - written, stopped)


def peak_memory_gb() -> float:
    """The most memory this process has held, in GB."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
