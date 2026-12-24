"""Send speech while the rest is still being made.

What it is: a small WebSocket server on this computer. It cuts the text into
pieces, makes one, sends it, then makes the next. The client notes when the
first sound arrives and whether playback would have run dry.
Why it exists in a voice agent: a caller waits for the first sound, not the
last. Smaller first pieces start sooner, but each piece is spoken without
knowing what follows, so the melody can break at the joins.
"""
from __future__ import annotations

import asyncio
import json
import re
import time

import numpy as np

from p15_tts import VOICE_RATE_HZ, threads
from p15_tts.lines import DEMO_SPANISH
from p15_tts.normalize_es import normalize
from p15_tts.stock import SENTENCE_END

HOST = "127.0.0.1"              # this computer only
CLAUSE_END = re.compile(r"(?<=[,;:.!?])\s+")
MIN_CLAUSE_WORDS = 3            # shorter pieces join the next one
STOCK = ("ef_dora", "em_alex", "em_santa")


# [S19] where to cut decides how long the caller waits
def pieces(text: str, split: str) -> list[str]:
    if split == "whole":
        return [text]
    if split == "sentence":
        return [s for s in SENTENCE_END.split(text) if s]
    out = [""]
    for part in CLAUSE_END.split(text):
        out[-1] = f"{out[-1]} {part}".strip()
        if len(out[-1].split()) >= MIN_CLAUSE_WORDS:
            out.append("")
    return [p for p in out if p]


def make_voice(voice: str, host: str):
    """A function from text to 24 kHz audio. Kokoro reads a whole paragraph sentence by sentence."""
    if voice in STOCK:
        from p15_tts.stock import say

        return lambda text: say(text, voice, "es")
    from p15_tts.clone import Cloner

    cloner = Cloner(host)
    cloner.decoder, cloner.tokenizer
    return lambda text: cloner.say(text).audio


async def handler(socket) -> None:
    voices = {}
    async for message in socket:
        ask = json.loads(message)
        key = ask["voice"], ask["host"]
        if ask["voice"] not in (*STOCK, "clone"):
            await socket.send(json.dumps({"error": "unknown voice"}))
            continue
        if key not in voices:
            voices[key] = await asyncio.to_thread(make_voice, *key)
        for piece in pieces(normalize(ask["text"]), ask["split"]):
            audio = await asyncio.to_thread(voices[key], piece)
            await socket.send((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        await socket.send(json.dumps({"done": True}))


def playback(arrivals: list[tuple[float, float]]) -> tuple[float, float]:
    """(first audio, seconds of silence once playing) from (arrival time, seconds of sound) pairs."""
    first = arrivals[0][0]
    end, dry = first, 0.0
    for when, seconds in arrivals:
        dry += max(0.0, when - end)
        end = max(end, when) + seconds
    return first, dry


async def ask(socket, text: str, voice: str, host: str, split: str) -> list[tuple[float, float]]:
    begin, arrivals = time.perf_counter(), []
    await socket.send(json.dumps({"text": text, "voice": voice, "host": host, "split": split}))
    async for message in socket:
        if isinstance(message, str):
            reply = json.loads(message)
            if "error" in reply:
                raise ValueError(reply["error"])
            return arrivals
        arrivals.append((time.perf_counter() - begin, len(message) / 2 / VOICE_RATE_HZ))
    raise ConnectionError("the server closed before it finished")


async def time_splits(args) -> dict[str, list[tuple[float, float]]]:
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    results = {}
    async with serve(handler, HOST, args.port, max_size=2 ** 20), connect(f"ws://{HOST}:{args.port}", max_size=None, ping_interval=None) as socket:
        await ask(socket, "Hola.", args.voice, args.host, "whole")         # load the model before timing it
        for split in args.split:
            results[split] = [playback(await ask(socket, DEMO_SPANISH, args.voice, args.host, split)) for _ in range(args.repeats)]
    return results


def run_stream(args) -> None:
    print(f"voice: {args.voice}, {threads()} threads, the demo paragraph, {args.repeats} times each, over ws://{HOST}")
    print(f"{'cut at':10s} {'pieces':>6s} {'first audio p50':>16s} {'slowest':>8s} {'silence while playing':>22s}")
    for split, found in asyncio.run(time_splits(args)).items():
        firsts, dry = [f for f, _ in found], [d for _, d in found]
        print(f"{split:10s} {len(pieces(normalize(DEMO_SPANISH), split)):6d} {np.median(firsts):14.2f} s {max(firsts):6.2f} s {np.median(dry):20.2f} s")


def run_serve(args) -> None:
    from websockets.asyncio.server import serve

    async def forever():
        async with serve(handler, HOST, args.port, max_size=2 ** 20) as server:
            print(f"ws://{HOST}:{args.port}, this computer only. Ctrl+C stops it.", flush=True)
            await server.serve_forever()

    try:
        asyncio.run(forever())
    except KeyboardInterrupt:
        pass
