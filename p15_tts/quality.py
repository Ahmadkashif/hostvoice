"""Predicted listener ratings for the test clips, and why not to lean on them.

What it is: UTMOS version 1 guesses the 1 to 5 score a listener would give.
It is run on the frozen test clips and on the host's own English.
Why it exists in a voice agent: it is a cheap alarm for broken audio. It was
trained on English, nobody checked it on Spanish, and it can't tell whose
voice it hears, so it never stands in for the listening test.
"""
from __future__ import annotations

import json

import numpy as np

from p15_tts import MODEL_RATE_HZ, OUTPUT_DIR
from p15_tts.audio import load
from p15_tts.clone import Settings
from p15_tts.evaluate import clip_path
from p15_tts.freeze import FROZEN
from p15_tts.hosts import HOSTS, recordings
from p15_tts.lines import TEST
from p15_tts.normalize_es import normalize
from p15_tts.similarity import pieces
from p15_tts.vocoder import predicted_mos


def run_quality(hosts=("standin-a", "standin-b")) -> dict:
    found = {}
    for host in hosts:
        stock = json.loads(FROZEN.read_text())["stock_pick"][host]
        own = pieces(load(recordings(host)[1], MODEL_RATE_HZ), rate_hz=MODEL_RATE_HZ)
        found[host] = {"host, English": float(np.mean([predicted_mos(p) for p in own]))}
        for voice in ("clone", stock):
            found[host][voice] = float(np.mean([predicted_mos(load(clip_path(voice, host, Settings(), normalize(line.text)), MODEL_RATE_HZ)) for line in TEST]))
        print(f"{HOSTS[host].label}\n  " + "   ".join(f"{name} {value:.2f}" for name, value in found[host].items()), flush=True)
    return found


if __name__ == "__main__":
    print("UTMOS version 1, 1 to 5, a guess that was never checked on Spanish")
    (OUTPUT_DIR / "quality.json").write_text(json.dumps(run_quality(), indent=1))
