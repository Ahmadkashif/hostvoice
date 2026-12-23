"""Try a bad line again: one model checks, a different model scores.

What it is: Whisper base listens to each clone. If too many words are wrong,
or the clone never chose to stop, the line is made again with another seed,
up to three tries. The try with the fewest mistakes is kept.
Why it exists in a voice agent: a voice that writes its speech token by token
fails at random, so another roll often works. But if the scorer picked the
winner, the score would only show how well we pleased the scorer. So the
scorer, Whisper small, never sees which try was kept until the end.
"""
from __future__ import annotations

import dataclasses
import json

from p15_tts import VOICE_RATE_HZ
from p15_tts.asr import CHECKER, compare, listen
from p15_tts.audio import load
from p15_tts.clone import Settings

MAX_TRIES = 3
MAX_WRONG = 0.15        # share of words the checker may miss before we try again


def check(clip: dict, text: str) -> float:
    """Share of words the checker got wrong. Kept beside the clip."""
    saved = clip["path"].with_suffix(".checked.json")
    if not saved.exists():
        audio = load(clip["path"], VOICE_RATE_HZ)
        heard = compare(text, listen(audio, model=CHECKER) if len(audio) else "")
        saved.write_text(json.dumps({"wrong": heard.errors / heard.words, "text": heard.text}, ensure_ascii=False))
    wrong = json.loads(saved.read_text())["wrong"]
    return wrong if clip["stopped"] else max(wrong, 1.0)


# [S18] another roll of the dice, judged by someone other than the scorer
def best_try(speaker_for, text: str, settings: Settings) -> dict:
    """speaker_for(settings) gives a Speaker. Returns the kept clip, the tries made and the extra work."""
    tries = []
    for n in range(MAX_TRIES):
        clip = speaker_for(dataclasses.replace(settings, seed=settings.seed + n)).clip(text)
        tries.append((check(clip, text), n, clip))
        if tries[-1][0] <= MAX_WRONG:
            break
    wrong, kept, clip = min(tries, key=lambda t: t[:2])
    return {**clip, "tries": len(tries), "kept": kept, "checker_wrong": wrong, "extra_s": sum(t[2]["work_s"] for t in tries[1:])}
