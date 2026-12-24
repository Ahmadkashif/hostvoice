"""How long until you hear something, and how much work each second of speech takes.

What it is: each model reads the first dev lines in a fresh process, once for
each thread count. First audio here is a whole first sentence, because neither
model streams inside one.
Why it exists in a voice agent: a caller waits for the first sound. A podcast
is made ahead of time, so there only the total work matters.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import numpy as np

from p15_tts import VOICE_RATE_HZ, threads
from p15_tts.lines import DEV
from p15_tts.normalize_es import normalize


def measure(model: str, count: int, host: str) -> dict:
    """Runs in its own process, so memory and threads belong to one model only."""
    from p15_tts import stock
    from p15_tts.clone import Cloner, peak_memory_gb

    begin = time.perf_counter()
    if model == "clone":
        cloner = Cloner(host)
        cloner.decoder, cloner.tokenizer
    else:
        stock._engine()
        stock.phonemes("hola", "es")
    ready, rows = time.perf_counter() - begin, []
    for line in DEV[:count]:
        text, start = normalize(line.text), time.perf_counter()
        if model == "clone":
            made = cloner.say(text)
            rows.append({"wait": time.perf_counter() - start, "seconds": made.seconds, "write": made.write_s, "decode": made.decode_s, "tokens": made.tokens})
        else:
            audio = stock.say(text, "ef_dora", "es")
            rows.append({"wait": time.perf_counter() - start, "seconds": len(audio) / VOICE_RATE_HZ})
    return {"model": model, "threads": threads(), "ready_s": ready, "peak_gb": peak_memory_gb(), "load": os.getloadavg()[0], "lines": rows}


def run_speed(args) -> None:
    print("8 logical CPUs that share physical cores with other work. First audio = one whole sentence.")
    print(f"{'model':8s} {'threads':>7s} {'load s':>7s} {'first audio p50 s':>18s} {'work per second':>16s} {'peak GB':>8s} {'machine load':>12s}")
    for model in args.models:
        for count in args.threads:
            code = f"import json; from p15_tts.speed import measure; print(json.dumps(measure({model!r}, {args.lines}, {args.host!r})))"
            done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "HOSTVOICE_THREADS": str(count)}, capture_output=True, text=True)
            if done.returncode:
                raise RuntimeError(done.stderr[-800:])
            r = json.loads(done.stdout.splitlines()[-1])
            waits, speech = [x["wait"] for x in r["lines"]], sum(x["seconds"] for x in r["lines"])
            print(f"{model:8s} {count:7d} {r['ready_s']:7.1f} {np.median(waits):18.2f} {sum(waits) / speech:16.2f} {r['peak_gb']:8.2f} {r['load']:12.1f}", flush=True)
            if model == "clone":
                print(f"         writing tokens {sum(x['write'] for x in r['lines']) / speech:.2f}, decoding {sum(x['decode'] for x in r['lines']) / speech:.2f} seconds per second of speech")
