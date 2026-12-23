"""The battery: make every line in every voice, then judge them all the same way.

What it is: five voices read the same Spanish lines. The clone, the three
stock Spanish voices, and "same-voice": a stand-in's own Kokoro voice given
Spanish sounds, which shows what a change of language alone costs.
Why it exists in a voice agent: a clone's score means nothing alone. It needs
the voice you would otherwise hire, on the same words, with the same judges.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from p15_tts import STORE_DIR, VOICE_RATE_HZ
from p15_tts.asr import Heard, compare, listen, wer
from p15_tts.audio import load, save
from p15_tts.clone import Cloner, Settings
from p15_tts.freeze import require_frozen
from p15_tts.hosts import HOSTS
from p15_tts.lines import DEV, TEST, Line
from p15_tts.normalize_es import normalize
from p15_tts.retry import MAX_TRIES, best_try
from p15_tts.similarity import score
from p15_tts.stock import SPANISH_VOICES, say as stock_say

SETS = {"dev": DEV, "test": TEST}
SLOW_RATIO = 1.8        # this many times longer than the stock voices is a runaway


def settings_from(args) -> Settings:
    """The frozen settings, changed only where a flag was given."""
    changes = {f.name: getattr(args, f.name) for f in dataclasses.fields(Settings) if getattr(args, f.name, None) is not None}
    return dataclasses.replace(Settings(), **changes)


def settings_id(settings: Settings) -> str:
    return hashlib.sha256(json.dumps(dataclasses.asdict(settings), sort_keys=True).encode()).hexdigest()[:8]


def clip_path(voice: str, host: str, settings: Settings, text: str) -> Path:
    """One file for each voice and text. Clone files also depend on the host and every setting."""
    folder = f"{host}/clone-{settings_id(settings)}" if voice == "clone" else (f"{host}/same-voice" if voice == "same-voice" else f"stock/{voice}")
    return STORE_DIR / "clips" / folder / f"{hashlib.sha256(text.encode()).hexdigest()[:12]}.wav"


class Speaker:
    """Reads text in one voice, and keeps the cloner loaded between lines."""

    def __init__(self, voice: str, host: str, settings: Settings = Settings()):
        self.voice, self.host, self.settings, self._cloner = voice, host, settings, None
        if voice == "same-voice" and HOSTS[host].voice is None:
            raise ValueError("the owner has no 'same-voice' row: it needs a Kokoro voice")

    def clip(self, text: str) -> dict:
        """Makes the clip if it isn't there. Returns its path and how it was made."""
        path = clip_path(self.voice, self.host, self.settings, text)
        notes = path.with_suffix(".json")
        if not notes.exists():
            facts = self._make(text, path)
            notes.write_text(json.dumps(facts))
        return {"path": path, **json.loads(notes.read_text())}

    def _make(self, text: str, path: Path) -> dict:
        begin = time.perf_counter()
        if self.voice != "clone":
            name = HOSTS[self.host].voice if self.voice == "same-voice" else self.voice
            audio = stock_say(text, name, "es")
            save(path, audio, "stock")
            return {"seconds": len(audio) / VOICE_RATE_HZ, "work_s": time.perf_counter() - begin, "stopped": True}
        self._cloner = self._cloner or Cloner(self.host, self.settings)
        made = self._cloner.say(text)
        save(path, made.audio, "clone")
        return {"seconds": made.seconds, "work_s": made.write_s + made.decode_s, "write_s": made.write_s,
                "decode_s": made.decode_s, "tokens": made.tokens, "stopped": made.stopped}


def judge(line: Line, clip: dict, host: str, settings: Settings) -> dict:
    """Similarity, words and flags for one clip. Kept beside it, so it is judged once."""
    saved = clip["path"].with_suffix(f".{host}.judged.json")
    if not saved.exists():
        audio = load(clip["path"], VOICE_RATE_HZ)
        heard = compare(line.reference, listen(audio)) if len(audio) else Heard("", len(line.reference.split()), len(line.reference.split()), True, False)
        similar = score(audio, host, settings.ref_seconds) if len(audio) > VOICE_RATE_HZ else None
        saved.write_text(json.dumps({"similarity": similar, "heard": dataclasses.asdict(heard)}, ensure_ascii=False))
    return {"key": line.key, "kind": line.kind, "seconds": clip["seconds"], "stopped": clip["stopped"], **json.loads(saved.read_text())}


# [S16] five voices, the same lines, the same judges
def collect(host: str, voices: list[str], lines: list[Line], settings: Settings, max_seconds: float = np.inf) -> tuple[dict, bool]:
    """Rows for each voice, and whether everything was finished in time."""
    begin, rows = time.perf_counter(), {voice: [] for voice in voices}
    for voice in voices:
        speaker = Speaker(voice, host, settings)
        for line in lines:
            if time.perf_counter() - begin > max_seconds:
                return rows, False
            rows[voice].append(judge(line, speaker.clip(normalize(line.text)), host, settings))
    return rows, True


def summary(rows: list[dict]) -> dict:
    heard = [Heard(**r["heard"]) for r in rows]
    similar = [r["similarity"] for r in rows if r["similarity"] is not None]
    return {"lines": len(rows), "similarity": float(np.mean(similar)), "wer": wer(heard),
            "bad_lines": sum(h.skipped or h.repeated or not r["stopped"] for h, r in zip(heard, rows)),
            "seconds": sum(r["seconds"] for r in rows)}


def print_table(host: str, rows: dict) -> None:
    print(f"host: {HOSTS[host].label}")
    print(f"{'voice':12s} {'lines':>5s} {'similarity':>10s} {'WER %':>6s} {'skip or repeat':>14s} {'speech s':>8s}")
    for voice, found in rows.items():
        if found:
            s = summary(found)
            print(f"{voice:12s} {s['lines']:5d} {s['similarity']:10.3f} {s['wer']:6.1f} {s['bad_lines']:14d} {s['seconds']:8.1f}")


def closest_stock(rows: dict) -> str:
    """The stock Spanish voice most like the host. Chosen on the dev lines only, then frozen."""
    return max(SPANISH_VOICES, key=lambda voice: summary(rows[voice])["similarity"])


def print_retry(host: str, lines: list[Line], settings: Settings, max_seconds: float) -> bool:
    """The first try beside the kept try, with what the extra tries cost. False if time ran out."""
    begin, speakers, first, kept, notes = time.perf_counter(), {}, [], [], []
    for line in lines:
        if time.perf_counter() - begin > max_seconds:
            return False
        text = normalize(line.text)
        clip = best_try(lambda s: speakers.setdefault(s.seed, Speaker("clone", host, s)), text, settings)
        first.append(judge(line, speakers[settings.seed].clip(text), host, settings))
        kept.append(judge(line, clip, host, settings))
        notes.append(clip)
    print(f"\nretry: Whisper base checks, Whisper small scores, at most {MAX_TRIES} tries")
    for name, rows in (("first try", first), ("kept try", kept)):
        s = summary(rows)
        print(f"  {name:10s} similarity {s['similarity']:.3f}   WER {s['wer']:.1f}%   skip or repeat {s['bad_lines']}")
    again = [i for i, n in enumerate(notes) if n["tries"] > 1]
    print(f"  lines tried again: {len(again)} of {len(lines)}   extra work: {sum(n['extra_s'] for n in notes):.0f} s")
    for i in again:
        print(f"    {lines[i].key}: {notes[i]['tries']} tries, kept number {notes[i]['kept'] + 1}, similarity "
              f"{first[i]['similarity'] or 0:.3f} to {kept[i]['similarity'] or 0:.3f}, errors {first[i]['heard']['errors']} to {kept[i]['heard']['errors']}")
    return True


def run_evaluate(args) -> None:
    if args.set == "test":
        frozen = require_frozen(settings_from(args))
        print(f"frozen test {frozen['test_hash']}, stock pick for this host: {frozen['stock_pick'].get(args.host, 'none')}")
    changed = {k: v for k, v in dataclasses.asdict(settings_from(args)).items() if v != getattr(Settings(), k)}
    print(f"set: {args.set}   clone settings changed from the defaults: {changed or 'none'}")
    voices = [v for v in args.voices if not (v == "same-voice" and HOSTS[args.host].voice is None)]
    rows, finished = collect(args.host, voices, SETS[args.set], settings_from(args), args.max_seconds)
    print_table(args.host, rows)
    if finished and args.set == "dev" and set(SPANISH_VOICES) <= set(voices):
        print(f"closest stock voice on the dev lines: {closest_stock(rows)}")
    if finished and args.retry:
        finished = print_retry(args.host, SETS[args.set], settings_from(args), args.max_seconds)
    if not finished:
        print("Not finished: run the same command again to carry on.")


def run_say(args) -> None:
    import subprocess

    text = args.text if args.no_normalize else normalize(args.text)
    settings = settings_from(args)
    clip = Speaker(args.voice, args.host, settings).clip(text)
    result = judge(Line("said", "chat", text), clip, args.host, settings)
    print(f"voice: {args.voice}   host: {HOSTS[args.host].label}\nsaid:  {text}\nheard: {result['heard']['text']}")
    print(f"similarity to the host's English {result['similarity']:.3f}   word errors {result['heard']['errors']} of {result['heard']['words']}   "
          f"{clip['seconds']:.1f} s of speech, {clip['work_s']:.1f} s of work")
    if not args.no_play:
        subprocess.run(["aplay", "-q", str(clip["path"])], check=False)
