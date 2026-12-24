"""The demo: one paragraph, three voices, and where each lands on the scale.

What it is: the host's English, the frozen stock voice in Spanish, and the
clone in Spanish, played one after another with their scores.
Why it exists in a voice agent: this is the whole question in two minutes.
Would the audience still know who is talking?
"""
from __future__ import annotations

import json
import subprocess
import time

import numpy as np

from p15_tts import OUTPUT_DIR, STORE_DIR, VOICE_RATE_HZ
from p15_tts.asr import compare, listen
from p15_tts.audio import load, save
from p15_tts.clone import Cloner, Settings
from p15_tts.evaluate import Speaker
from p15_tts.freeze import FROZEN
from p15_tts.hosts import HOSTS
from p15_tts.lines import DEMO_ENGLISH, DEMO_SPANISH
from p15_tts.normalize_es import normalize
from p15_tts.similarity import score
from p15_tts.stock import GAP_S, SENTENCE_END, say

WIDTH = 50


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE_END.split(normalize(text).strip()) if s]


def join(parts: list[np.ndarray]) -> np.ndarray:
    gap = np.zeros(int(GAP_S * VOICE_RATE_HZ), dtype=np.float32)
    return np.concatenate([x for part in parts for x in (part, gap)][:-1])


def cloned(host: str, fresh: bool) -> np.ndarray:
    if fresh:
        cloner = Cloner(host)
        return join([cloner.say(s).audio for s in sentences(DEMO_SPANISH)])
    speaker = Speaker("clone", host)
    return join([load(speaker.clip(s)["path"], VOICE_RATE_HZ) for s in sentences(DEMO_SPANISH)])


def host_english(host: str) -> np.ndarray | None:
    """A stand-in reads the paragraph. The owner's own recording has it only if they read it."""
    voice = HOSTS[host].voice
    return say(DEMO_ENGLISH, voice, "en") if voice else None


# [S1] three voices, one ruler
def ruler(marks: dict[str, float]) -> str:
    """Each score as a dot on a line from 0 to 1."""
    return "\n".join(f"  {name:26s} |{'.' * round(max(0.0, value) * WIDTH)}o{' ' * (WIDTH - round(max(0.0, value) * WIDTH))}| {value:.2f}" for name, value in marks.items())


def run_demo(args) -> None:
    stock = json.loads(FROZEN.read_text())["stock_pick"].get(args.host, "em_santa")
    begin, folder, marks = time.perf_counter(), STORE_DIR / "demo" / args.host, {}
    print(f"host: {HOSTS[args.host].label}\nThe clone is {'made now' if args.fresh else 'played from saved clips if they exist, because it takes minutes to make'}.")
    for name, make, kind in ((f"{args.host}, English", lambda: host_english(args.host), "stand-in"),
                             (f"{stock}, stock Spanish", lambda: say(normalize(DEMO_SPANISH), stock, "es"), "stock"),
                             ("clone, Spanish", lambda: cloned(args.host, args.fresh), "clone")):
        audio = make()
        if audio is None:
            continue
        path = save(folder / f"{name.split(',')[0]}-{kind}.wav", audio, kind)
        marks[name] = score(audio, args.host, Settings().ref_seconds)
        line = f"{name}: {len(audio) / VOICE_RATE_HZ:.1f} s, similarity {marks[name]:.3f}"
        if kind != "stand-in":
            heard = compare(normalize(DEMO_SPANISH), listen(audio))
            line += f", {heard.errors} of {heard.words} words wrong"
        print(line, flush=True)
        if not args.no_play:
            subprocess.run(["aplay", "-q", str(path)], check=False)
    scale = json.loads((OUTPUT_DIR / "calibration.json").read_text())["readers"]
    print("\nHow alike, from 0 to 1. The real readers are the scale, measured in English.")
    print(ruler({**marks, "two real people": scale["real readers, two people"]["mean"], "same real person": scale["real readers, same person"]["mean"]}))
    print(f"{time.perf_counter() - begin:.0f} s in all")
