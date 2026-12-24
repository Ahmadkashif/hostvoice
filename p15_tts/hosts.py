"""Who the host is: a synthetic stand-in now, the owner's own recording later.

What it is: each host has two English recordings, a reference the cloner may
hear and a held-out paragraph it never hears. The owner's reference must open
with a spoken consent line, checked by speech recognition. No match, no clone.
Why it exists in a voice agent: cloning someone needs their yes. The check
reads the recording itself, because a tick box can be ticked by anybody.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from p15_tts import DATA_DIR, MODEL_RATE_HZ, SCRIPT_PATH, STORE_DIR, threads

STAND_IN_LINE = "This is a synthetic stand-in voice, not the owner."
CONSENT_LINE = "This is my own voice, and I agree to it being copied on this computer for the Hostvoice project."
CONSENT_SECONDS = 15                # the line has to be at the start
CONSENT_MIN_MATCH = 0.8             # share of its words heard, in order
# These carry the meaning, so they must all be heard whatever the share is.
CONSENT_MUST_HEAR = ("my", "own", "voice", "agree", "copied")
REFUSALS = {"not", "don't", "dont", "never", "disagree", "won't", "refuse"}


class ConsentError(RuntimeError):
    """The recording doesn't open with the consent line."""


@dataclass(frozen=True)
class Host:
    name: str
    label: str
    voice: str | None               # the Kokoro voice behind a stand-in

    @property
    def folder(self) -> Path:
        return STORE_DIR / self.name


HOSTS = {"standin-a": Host("standin-a", "synthetic stand-in A, not the owner", "am_michael"),
         "standin-b": Host("standin-b", "synthetic stand-in B, not the owner", "af_bella"),
         "owner": Host("owner", "the owner's own voice, with consent", None)}


def script_parts() -> tuple[list[str], str]:
    """The reference paragraphs and the held-out paragraph, from the script the owner reads."""
    halves = SCRIPT_PATH.read_text().split("## Part 2")
    paragraphs = [[line.lstrip("> ").strip() for line in half.splitlines() if line.startswith(">") and line.strip("> ")]
                  for half in halves]
    return paragraphs[0], " ".join(paragraphs[1])


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower().replace("’", "'"))


def longest_common(a: list[str], b: list[str]) -> int:
    """How many words of a appear in b in the same order."""
    row = [0] * (len(b) + 1)
    for x in a:
        previous = 0
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], previous + 1 if x == y else max(row[j], row[j - 1])
    return row[-1]


# [S22] consent is read from the recording, and a miss is a refusal
def consent_given(heard: str) -> bool:
    wanted, got = words(CONSENT_LINE), words(heard)
    opening = got[:len(wanted) + 4]
    if REFUSALS & set(opening) or not set(CONSENT_MUST_HEAR) <= set(opening):
        return False
    return longest_common(wanted, opening) / len(wanted) >= CONSENT_MIN_MATCH


@lru_cache(maxsize=1)
def _english_ears():
    from faster_whisper import WhisperModel

    return WhisperModel(str(DATA_DIR / "p16_models/whisper-base.en"), device="cpu", compute_type="int8", cpu_threads=threads())


def hear_english(audio) -> str:
    return " ".join(s.text.strip() for s in _english_ears().transcribe(audio, language="en", beam_size=1)[0])


def check_consent(reference: Path) -> str:
    """Returns the opening words, or raises. There is no flag to skip this."""
    from p15_tts.audio import load

    heard = hear_english(load(reference, MODEL_RATE_HZ)[:CONSENT_SECONDS * MODEL_RATE_HZ])
    if not consent_given(heard):
        raise ConsentError(f"The reference doesn't open with the consent line, so nothing is cloned. Heard: {heard[:120]!r}")
    return heard


def make_stand_in(host: Host) -> None:
    """Has a Kokoro voice read the owner's script, with the consent line swapped for a label."""
    from p15_tts.audio import save
    from p15_tts.stock import say

    reference, held_out = script_parts()
    texts = {"reference.wav": " ".join([STAND_IN_LINE, *reference[1:]]), "heldout.wav": held_out}
    for name, text in texts.items():
        if not (host.folder / name).exists():
            save(host.folder / name, say(text, host.voice, "en"), "stand-in")


def recordings(name: str) -> tuple[Path, Path]:
    """(reference, held-out) for a host, checked and ready to use."""
    host = HOSTS[name]
    if host.voice:
        make_stand_in(host)
    paths = host.folder / "reference.wav", host.folder / "heldout.wav"
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not found in data/p15_hostvoice/{name}/. See docs/OWNER_SCRIPT.md")
    if host.voice is None:
        check_consent(paths[0])
    return paths


def run_hosts(args) -> None:
    from p15_tts.audio import label, load

    for name in args.host or HOSTS:
        print(f"{name}: {HOSTS[name].label}")
        try:
            for path in recordings(name):
                print(f"  {path.name:14s} {len(load(path, MODEL_RATE_HZ)) / MODEL_RATE_HZ:6.1f} s   {label(path) or 'no label (a real recording)'}")
        except (FileNotFoundError, ConsentError) as problem:
            print(f"  not ready: {problem}")
