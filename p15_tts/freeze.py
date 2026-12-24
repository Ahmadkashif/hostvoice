"""Lock every choice before the test lines are voiced.

What it is: one small committed file with the clone settings, the stock pick
for each host, which model checks and which scores, and a hash of the test
lines. The test run compares itself with that file and refuses to start if
anything differs.
Why it exists in a voice agent: it is easy to change one setting after seeing
a bad test score, and then the test no longer measures anything.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from p15_tts import asr, retry
from p15_tts.clone import Settings
from p15_tts.lines import DEV, TEST, lines_hash

FROZEN = Path(__file__).parent / "frozen.json"


# [S17] what must not change between tuning and the test
def current(settings: Settings) -> dict:
    """Everything that could move a score, as it is right now."""
    from p15_tts.fetch import MODELS

    return {"settings": dataclasses.asdict(settings),
            "scorer": f"{MODELS[asr.SCORER].repo}@{MODELS[asr.SCORER].revision[:10]}",
            "checker": f"{MODELS[asr.CHECKER].repo}@{MODELS[asr.CHECKER].revision[:10]}",
            "retry": {"max_tries": retry.MAX_TRIES, "max_wrong": retry.MAX_WRONG},
            "headline": "first try",
            "test_lines": len(TEST), "test_hash": lines_hash(TEST), "dev_hash": lines_hash(DEV)}


def require_frozen(settings: Settings) -> dict:
    """The frozen choices, or a refusal that names what changed."""
    if not FROZEN.exists():
        raise SystemExit("The test lines stay unheard until the settings are frozen: run `freeze` first.")
    frozen, now = json.loads(FROZEN.read_text()), current(settings)
    changed = [key for key in now if frozen.get(key) != now[key]]
    if changed:
        raise SystemExit(f"Refusing to run the test: {', '.join(changed)} changed since the freeze.")
    return frozen


def run_freeze(args) -> None:
    """Picks each stand-in's closest stock voice on the dev lines and writes the file once."""
    from p15_tts.evaluate import closest_stock, collect, summary
    from p15_tts.stock import SPANISH_VOICES

    if FROZEN.exists():
        raise SystemExit(f"Already frozen: {FROZEN.name}. It is written once.")
    picks = {}
    for host in args.host:
        rows, _ = collect(host, list(SPANISH_VOICES), DEV, Settings())
        picks[host] = closest_stock(rows)
        print(f"{host}: " + ", ".join(f"{v} {summary(r)['similarity']:.3f}" for v, r in rows.items()) + f"; pick {picks[host]}")
    FROZEN.write_text(json.dumps({**current(Settings()), "stock_pick": picks}, indent=1) + "\n")
    print(FROZEN.read_text())
