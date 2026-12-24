"""Turn one long recording into clean training clips.

What it is: cut at the pauses, set every clip to the same loudness, listen to
it with speech recognition, and find the part of the script it matches. Clips
that don't match are dropped, and the rest go in a manifest.
Why it exists in a voice agent: a fine-tuned voice learns whatever is in its
data, including a slip, a cough or a wrong transcript. Cleaning the data does
more than any training setting.
"""
from __future__ import annotations

import json

import numpy as np

from p15_tts import MODEL_RATE_HZ, STORE_DIR, VOICE_RATE_HZ
from p15_tts.audio import load, save
from p15_tts.clone import pauses
from p15_tts.hosts import CONSENT_LINE, HOSTS, STAND_IN_LINE, hear_english, recordings, script_parts, words

SHORTEST_S, LONGEST_S = 2.0, 10.0
LOUDNESS_DB = -23.0             # average level of the speech, against full scale
PEAK = 0.95
SLACK = 6                       # words the match may drift from where we expect it


def cut(audio: np.ndarray, rate_hz: int = VOICE_RATE_HZ) -> list[tuple[float, float]]:
    """(start, end) of clips between pauses, joined up to LONGEST_S."""
    edges = [(0.0, 0.0), *pauses(audio, rate_hz), (len(audio) / rate_hz,) * 2]
    spoken = [(a_end, b_start) for (_, a_end), (b_start, _) in zip(edges, edges[1:]) if b_start > a_end]
    out: list[tuple[float, float]] = []
    for start, end in spoken:
        if out and end - out[-1][0] <= LONGEST_S and out[-1][1] - out[-1][0] < LONGEST_S / 2:
            out[-1] = out[-1][0], end
        else:
            out.append((start, end))
    return [(a, b) for a, b in out if b - a >= SHORTEST_S]


def level(audio: np.ndarray) -> np.ndarray:
    """Every clip to the same average loudness, without clipping the peaks."""
    gain = 10 ** (LOUDNESS_DB / 20) / max(float(np.sqrt((audio ** 2).mean())), 1e-6)
    return audio * min(gain, PEAK / max(float(np.abs(audio).max()), 1e-6))


# [S21] find what was really said, in the script
def match(heard: list[str], script: list[str], start: int) -> tuple[int, int, float]:
    """(first word, end word, share wrong) for the best-fitting stretch near `start`."""
    best = (start, start, 1.0)
    for a in range(max(0, start - SLACK), min(len(script), start + SLACK) + 1):
        row = list(range(len(heard) + 1))           # edit distance, one script word at a time
        for b, word in enumerate(script[a: a + len(heard) + SLACK], a + 1):
            previous, row[0] = row[0], row[0] + 1
            for j, other in enumerate(heard, 1):
                previous, row[j] = row[j], min(previous + (word != other), row[j] + 1, row[j - 1] + 1)
            wrong = row[-1] / max(len(heard), b - a)
            if wrong < best[2]:
                best = a, b, wrong
    return best


def as_written(text: str, first: int, last: int) -> str:
    """The same stretch with its capitals and commas. A voice learns its pauses from them."""
    owner = [i for i, piece in enumerate(text.split()) for _ in words(piece)]
    return " ".join(text.split()[owner[first]: owner[last - 1] + 1]) if last > first else ""


def run_prep(args) -> None:
    import soundfile
    import soxr

    host = HOSTS[args.host]
    audio = load(recordings(args.host)[0], VOICE_RATE_HZ)
    text = " ".join([STAND_IN_LINE if host.voice else CONSENT_LINE, *script_parts()[0][1:]])
    script = words(text)
    folder, place, rows, dropped = STORE_DIR / "train" / args.host, 0, [], []
    for i, (start, end) in enumerate(cut(audio)):
        clip = level(audio[int(start * VOICE_RATE_HZ): int(end * VOICE_RATE_HZ)])
        heard = words(hear_english(soxr.resample(clip, VOICE_RATE_HZ, MODEL_RATE_HZ)))
        first, last, wrong = match(heard, script, place)
        row = {"file": f"{i:03d}.wav", "start": round(start, 2), "seconds": round(end - start, 2), "text": as_written(text, first, last), "wrong": round(wrong, 3)}
        if wrong > args.max_wrong:
            dropped.append({**row, "heard": " ".join(heard)})
            continue
        place = last
        if host.voice:
            save(folder / row["file"], clip, "stand-in")
        else:                                       # the owner's real voice, so no "synthetic" label
            folder.mkdir(parents=True, exist_ok=True)
            soundfile.write(str(folder / row["file"]), clip, VOICE_RATE_HZ)
        rows.append(row)
    (folder / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(f"host: {host.label}\nkept {len(rows)} clips, {sum(r['seconds'] for r in rows):.1f} s; dropped {len(dropped)}")
    for row in rows[:3]:
        print(f"  {row['file']} {row['seconds']:5.2f} s  {row['text'][:80]}")
    for row in dropped:
        print(f"  dropped {row['file']}: {row['wrong']:.0%} of words differ. Heard: {row['heard'][:80]}")
    print("A useful fine-tune needs 1 to 3 hours. This is the pipeline, shown on what we have.")
