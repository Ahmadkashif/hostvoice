"""What a high similarity score means, measured before any clone is judged.

What it is: four sets of clips with a known answer, scored by the same model
in pieces about as long as one test line.
Why it exists in a voice agent: 0.45 sounds poor until you know that the same
person scores 0.55 and a stranger scores 0.10. The numbers printed here are
the scale for every other score in this build.

The LibriSpeech readers are real people. They are scored here and never cloned.
"""
from __future__ import annotations

import json

import numpy as np

from p15_tts import DATA_DIR, MODEL_RATE_HZ, OUTPUT_DIR, STORE_DIR, VOICE_RATE_HZ
from p15_tts.audio import load
from p15_tts.clone import Settings
from p15_tts.hosts import HOSTS, recordings, script_parts
from p15_tts.similarity import embed, host_vector, pieces
from p15_tts.stock import ENGLISH_VOICES

READER_SECONDS = (3.0, 7.0)
CLIPS_PER_READER = 6


def spread(scores) -> dict:
    scores = np.asarray(scores, dtype=float)
    low, high = np.percentile(scores, [5, 95])
    return {"n": len(scores), "mean": float(scores.mean()), "p5": float(low), "p95": float(high)}


def other_voice_clips() -> dict[str, list[np.ndarray]]:
    """Every English Kokoro voice reads the held-out paragraph once. Kept in data/."""
    from p15_tts.audio import save
    from p15_tts.stock import say

    found = {}
    for voice in ENGLISH_VOICES:
        path = STORE_DIR / "calibration" / f"{voice}.wav"
        if not path.exists():
            save(path, say(script_parts()[1], voice, "en"), "stock")
        found[voice] = pieces(load(path, VOICE_RATE_HZ))
    return found


def reader_vectors(seed: int) -> dict[str, np.ndarray]:
    """A few short clips from each LibriSpeech dev-clean reader, as vectors."""
    import soundfile

    rng, found = np.random.default_rng(seed), {}
    for folder in sorted((DATA_DIR / "LibriSpeech/dev-clean").iterdir()):
        paths = [p for p in sorted(folder.rglob("*.flac")) if READER_SECONDS[0] <= soundfile.info(str(p)).duration <= READER_SECONDS[1]]
        chosen = [paths[i] for i in rng.permutation(len(paths))[:CLIPS_PER_READER]]
        found[folder.name] = np.stack([embed(soundfile.read(str(p), dtype="float32")[0], MODEL_RATE_HZ) for p in chosen])
    return found


# [S15] the scale: same person, other people
def host_scale(host: str, ref_seconds: float) -> dict:
    """Held-out pieces of the host, and of every other voice, against the host's reference."""
    centre = host_vector(host, ref_seconds)
    held_out = pieces(load(recordings(host)[1], VOICE_RATE_HZ))
    same = [embed(p) @ centre for p in held_out]
    others = {v: [embed(p) @ centre for p in clips] for v, clips in other_voice_clips().items() if v != HOSTS[host].voice}
    return {"same speaker, held-out English": spread(same),
            "other speakers, English": spread(np.concatenate(list(others.values())))}


def reader_scale(seed: int) -> dict:
    """The same two groups for real people: one clip against another."""
    vectors = reader_vectors(seed)
    names = list(vectors)
    same = [a @ b for v in vectors.values() for i, a in enumerate(v) for b in v[i + 1:]]
    other = [vectors[a][0] @ vectors[b][0] for i, a in enumerate(names) for b in names[i + 1:]]
    return {"real readers, same person": spread(same), "real readers, two people": spread(other)}


def run_calibrate(args) -> None:
    results = {}
    print(f"{'group':34s} {'pieces':>6s} {'mean':>6s} {'middle 90%':>16s}")
    for host in args.host:
        results[host] = host_scale(host, Settings().ref_seconds)
        print(f"{HOSTS[host].label}")
        for name, s in results[host].items():
            print(f"  {name:32s} {s['n']:6d} {s['mean']:6.3f} {s['p5']:7.3f} to {s['p95']:5.3f}", flush=True)
    results["readers"] = reader_scale(args.seed)
    print("LibriSpeech dev-clean, 40 real readers, clip against clip (scored, never cloned)")
    for name, s in results["readers"].items():
        print(f"  {name:32s} {s['n']:6d} {s['mean']:6.3f} {s['p5']:7.3f} to {s['p95']:5.3f}")
    (OUTPUT_DIR / "calibration.json").write_text(json.dumps(results, indent=1))
