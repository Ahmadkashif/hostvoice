"""Five ways to break the clone, or its score, on purpose.

What it is: each fault changes one thing and shows the same dev lines before
and after. The settings in the frozen test are never touched.
Why it exists in a voice agent: every fault here sounds fine in one clip or
looks fine in one number. You learn to spot it by causing it.
"""
from __future__ import annotations

import dataclasses
import json
import time

import numpy as np

from p15_tts import STORE_DIR, VOICE_RATE_HZ
from p15_tts.asr import compare, listen, wer
from p15_tts.audio import load
from p15_tts.clone import Settings, Voice
from p15_tts.evaluate import Speaker, clip_path
from p15_tts.freeze import FROZEN
from p15_tts.hosts import HOSTS, recordings
from p15_tts.lines import DEV, Line
from p15_tts.normalize_es import normalize
from p15_tts.similarity import embed, host_vector, pieces

BASE = Settings()
RUNAWAY_TOKENS = 200        # 8 s, for lines that need about 2
FAULTS = {
    "score-with-own-encoder": "Score with the cloner's own speaker vector",
    "wrong-language-tag": "Spanish text, tagged as English",
    "short-reference": "2 seconds of the host instead of 10",
    "no-normalize": "Digits and symbols go straight to the voice",
    "no-stop": "The model may never choose to stop",
}
CHANGES = {"wrong-language-tag": {"language_tag": "en"}, "short-reference": {"ref_seconds": 2.0},
           "no-stop": {"ignore_stop": True, "max_tokens": RUNAWAY_TOKENS}}


class OutOfTime(Exception):
    """The clips made so far are saved; the same command carries on."""


def lines_for(fault: str) -> list[Line]:
    """The number lines for the text fault, three short lines for the runaway, five lines otherwise."""
    if fault == "no-normalize":
        return [line for line in DEV if line.kind == "numbers"]
    return DEV[:3] if fault == "no-stop" else DEV[:5]


def measure(line: Line, clip: dict, host: str) -> dict:
    """Judged against the same host vector on both sides, whatever the fault did to the reference."""
    audio = load(clip["path"], VOICE_RATE_HZ)
    return {"heard": compare(line.reference, listen(audio)), "similarity": float(embed(audio) @ host_vector(host, BASE.ref_seconds)),
            "seconds": clip["seconds"], "stopped": clip["stopped"]}


# [S20] one change at a time, on the same lines
def before_and_after(fault: str, host: str, max_seconds: float) -> list[tuple[Line, dict, dict]]:
    begin, rows = time.perf_counter(), []
    good, bad = Speaker("clone", host, BASE), Speaker("clone", host, dataclasses.replace(BASE, **CHANGES.get(fault, {})))
    for line in lines_for(fault):
        if time.perf_counter() - begin > max_seconds:
            raise OutOfTime
        text = normalize(line.text)
        rows.append((line, measure(line, good.clip(text), host), measure(line, bad.clip(line.text if fault == "no-normalize" else text), host)))
    return rows


def own_vector(path) -> np.ndarray:
    """What Chatterbox's own encoder thinks this clip's speaker is."""
    saved = STORE_DIR / "own-encoder" / f"{path.parent.name}-{path.stem}.npz"
    if not saved.exists():
        saved.parent.mkdir(parents=True, exist_ok=True)
        Voice.encode(load(path, VOICE_RATE_HZ), saved)
    with np.load(saved) as found:
        vector = found["speaker"].ravel()
    return vector / np.linalg.norm(vector)


def own_encoder(host: str) -> None:
    """Both judges on the clone and on the frozen stock voice."""
    stock = json.loads(FROZEN.read_text())["stock_pick"][host]
    home = Voice.of(host, BASE.ref_seconds).speaker.ravel()
    home = home / np.linalg.norm(home)
    held_out = np.mean([embed(p) @ host_vector(host, BASE.ref_seconds) for p in pieces(load(recordings(host)[1], VOICE_RATE_HZ))])
    print(f"{'clip':28s} {'outside judge':>14s} {'own encoder':>12s}")
    print(f"{'the host, held-out English':28s} {held_out:14.3f} {own_vector(recordings(host)[1]) @ home:12.3f}")
    for voice in ("clone", stock):
        paths = [clip_path(voice, host, BASE, normalize(line.text)) for line in lines_for("score-with-own-encoder")]
        outside = np.mean([embed(load(p, VOICE_RATE_HZ)) @ host_vector(host, BASE.ref_seconds) for p in paths])
        print(f"{voice:28s} {outside:14.3f} {np.mean([own_vector(p) @ home for p in paths]):12.3f}")


def run_break(args) -> None:
    print(f"fault: {args.inject}. {FAULTS[args.inject]}.\nhost: {HOSTS[args.host].label}")
    if args.inject == "score-with-own-encoder":
        return own_encoder(args.host)
    try:
        rows = before_and_after(args.inject, args.host, args.max_seconds)
    except OutOfTime:
        print("Not finished: run the same command again to carry on.")
        return
    for i, name in ((1, "before"), (2, "after")):
        found = [row[i] for row in rows]
        print(f"{name:7s} similarity {np.mean([f['similarity'] for f in found]):.3f}   WER {wer([f['heard'] for f in found]):6.1f}%   "
              f"{sum(f['seconds'] for f in found):5.1f} s of speech   stopped by itself {sum(f['stopped'] for f in found)} of {len(found)}")
    for line, _, bad in rows:
        print(f"  {line.key} said:  {line.reference}\n        heard: {bad['heard'].text}")
