"""A blind listening test, because a score is not an ear.

What it is: one web page. For each line you hear the host in English, then
two Spanish clips, A and B, in random order. You pick the one that sounds
more like the host, and rate how natural each is. The page doesn't say which
is which: the key stays in a separate file.
Why it exists in a voice agent: the speaker score can be fooled, and it can't
hear a strange accent. Only a person can say "that's them".

Until the owner has listened, the result is "not yet measured".
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

from p15_tts import STORE_DIR, VOICE_RATE_HZ
from p15_tts.audio import load
from p15_tts.clone import Settings
from p15_tts.evaluate import clip_path
from p15_tts.freeze import FROZEN
from p15_tts.hosts import HOSTS, recordings
from p15_tts.lines import TEST
from p15_tts.normalize_es import normalize
from p15_tts.prep import level
from p15_tts.similarity import pieces

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hostvoice listening test</title>
<style>body{{font:17px/1.5 system-ui;max-width:44rem;margin:2rem auto;padding:0 1rem;color:#1d2430;background:#fafaf7}}
fieldset{{border:1px solid #c9cdd3;border-radius:8px;margin:1.2rem 0;padding:1rem}}label{{margin-right:1rem}}audio{{width:100%;height:36px}}
button{{font:inherit;padding:.6rem 1.2rem}}</style>
<h1>Which one sounds like the host?</h1>
<p>The host here is: <strong>{label}</strong>. Use headphones. Play the host, then A, then B.</p>
<form id="f">{rows}<button>Save my answers</button> <span id="m" role="status"></span></form>
<script>f.onsubmit=e=>{{e.preventDefault();const d=Object.fromEntries(new FormData(f));
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(d,null,1)],{{type:'application/json'}}));
a.download='answers-{host}.json';a.click();m.textContent='Saved to your downloads folder.'}}</script></html>"""
BLIND_LABEL = "Blind listening test. This clip may be synthetic; the key file says what it is."
RATINGS = ("1 robotic", "2", "3", "4", "5 like a person")


def question(n: int) -> str:
    def radios(name: str, options) -> str:
        return " ".join(f'<label><input type="radio" name="{name}" value="{value}" required> {html.escape(text)}</label>' for value, text in options)

    clips = "".join(f'<p>{who}<br><audio controls preload="none" src="{n:02d}-{file}.wav"></audio></p>' for who, file in (("The host, in English", "host"), ("A", "a"), ("B", "b")))
    natural = "".join(f"<p>How natural is {x.upper()}? {radios(f'{n}-natural-{x}', [(i + 1, r) for i, r in enumerate(RATINGS)])}</p>" for x in "ab")
    return f"<fieldset><legend>Line {n + 1}</legend>{clips}<p>More like the host: {radios(f'{n}-closer', [('a', 'A'), ('b', 'B')])}</p>{natural}</fieldset>"


# [S23] the order is random, and the answer key is not on the page
def build(host: str, count: int, seed: int) -> Path:
    import soundfile

    rng, folder, key = np.random.default_rng(seed), STORE_DIR / "listening" / host, {}
    stock = json.loads(FROZEN.read_text())["stock_pick"].get(host, "em_santa")
    folder.mkdir(parents=True, exist_ok=True)
    english = pieces(load(recordings(host)[1], VOICE_RATE_HZ))
    for n, i in enumerate(sorted(rng.permutation(len(TEST))[:count])):
        order = rng.permutation(["clone", stock])
        key[n] = {"line": TEST[i].key, "a": str(order[0]), "b": str(order[1])}
        clips = {"host": english[n % len(english)], **{x: load(clip_path(v, host, Settings(), normalize(TEST[i].text)), VOICE_RATE_HZ) for x, v in zip("ab", order)}}
        for name, audio in clips.items():
            with soundfile.SoundFile(str(folder / f"{n:02d}-{name}.wav"), "w", VOICE_RATE_HZ, 1, "PCM_16") as out:
                out.comment = BLIND_LABEL
                out.write(level(audio))
    (folder / "index.html").write_text(PAGE.format(label=html.escape(HOSTS[host].label), host=host, rows="".join(map(question, range(count)))))
    (STORE_DIR / "listening" / f"key-{host}.json").write_text(json.dumps(key, indent=1))
    return folder / "index.html"


def tally(answers: dict, key: dict) -> dict:
    """How often the clone was picked, and the average rating for the clone and the stock voice."""
    picks, natural = 0, {"clone": [], "stock": []}
    for n, truth in key.items():
        picks += truth[answers[f"{n}-closer"]] == "clone"
        for x in "ab":
            natural["clone" if truth[x] == "clone" else "stock"].append(int(answers[f"{n}-natural-{x}"]))
    return {"lines": len(key), "clone_picked": picks, **{f"natural_{k}": float(np.mean(v)) for k, v in natural.items()}}


def run_listen(args) -> None:
    if not args.answers:
        print(f"Open {build(args.host, args.lines, args.seed)}\nListening result: not yet measured. The owner is the only listener.")
        return
    key = json.loads((STORE_DIR / "listening" / f"key-{args.host}.json").read_text())
    found = tally(json.loads(Path(args.answers).read_text()), key)
    print(f"one listener, {found['lines']} lines, host: {HOSTS[args.host].label}\nclone picked as closer: {found['clone_picked']} of {found['lines']}"
          f"\nnatural, 1 to 5: clone {found['natural_clone']:.1f}, stock {found['natural_stock']:.1f}")
