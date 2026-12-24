"""The deck's pictures and the numbers behind its live widgets.

What it is: everything here is read from saved outputs and saved clips, or
made fresh from a dev line. Nothing is typed in by hand.
Why it exists in a voice agent: a chart that is drawn from the run it
describes can't drift away from it.

Run: ./vl -m p15_tts.plots --assets ../../study-track/assets/p15
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from p15_tts import MODEL_RATE_HZ, OUTPUT_DIR, STORE_DIR
from p15_tts.audio import load
from p15_tts.clone import START, STOP, Cloner, Settings
from p15_tts.evaluate import Speaker, judge
from p15_tts.freeze import FROZEN
from p15_tts.lines import DEV, TEST
from p15_tts.normalize_es import normalize

INK = "#394456"
HOSTS = ("standin-a", "standin-b")


def test_rows() -> dict:
    """Similarity and errors for each test line, from the saved judgements."""
    found = {}
    for host in HOSTS:
        stock = json.loads(FROZEN.read_text())["stock_pick"][host]
        for name, voice in (("clone", "clone"), ("stock", stock), ("same", "same-voice")):
            speaker = Speaker(voice, host)
            rows = [judge(line, speaker.clip(normalize(line.text)), host, Settings()) for line in TEST]
            found[f"{host}/{name}"] = [[round(r["similarity"], 3), r["heard"]["errors"], r["heard"]["words"]] for r in rows]
    return found


class Watcher(Cloner):
    """A cloner that notes both score lists at chosen steps, without changing what it writes."""

    def watch(self, text: str, keep: int = 14) -> list[dict]:
        import p15_tts.clone as clone

        seen, writer = [], self.writer

        class Tap:
            def run_with_ort_values(_, names, feed):
                out = writer.run_with_ort_values(names, feed)
                seen.append(out[0].numpy()[:, -1].astype(np.float32).copy())
                return out

        self.writer = Tap()
        try:
            tokens, _ = clone.Cloner.write(self, text)
        finally:
            self.writer = writer
        steps = []
        for i in (0, len(seen) // 2, len(seen) - 1):
            with_text, without = seen[i]
            used = np.unique([START, *tokens[:i]])
            pair = np.stack([with_text, without]).astype(np.float64)
            best = np.unique(np.concatenate([np.argsort(-(pair[0] + g * (pair[0] - pair[1])))[:keep] for g in (0, 0.5, 1)]))
            steps.append({"step": i + 1, "of": len(seen), "tokens": [
                {"id": "stop" if t == STOP else int(t), "with": round(float(pair[0, t]), 3), "without": round(float(pair[1, t]), 3), "used": bool(t in used)} for t in best]})
        return steps


def spectrogram_picture(target: Path) -> None:
    """One clip three ways: the picture barely differs, the sound does."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from p15_tts.vocoder import HOP, log_mel, pick_clips

    clip = pick_clips(20, 0)[0].stem
    figure, axes = plt.subplots(3, 1, figsize=(7.2, 5.4), sharex=True)
    for axis, name in zip(axes, ("original", "Griffin-Lim", "HiFi-GAN")):
        mel = log_mel(load(STORE_DIR / "vocoder" / f"{clip}-{name}.wav", MODEL_RATE_HZ))
        axis.imshow(mel.T, origin="lower", aspect="auto", cmap="Blues", vmin=-4, vmax=0.5, extent=(0, len(mel) * HOP / MODEL_RATE_HZ, 0, 80))
        axis.set_ylabel("mel band")
        axis.set_title(name, loc="left", fontsize=11, color=INK)
    axes[-1].set_xlabel("seconds")
    figure.tight_layout()
    figure.savefig(target / "vocoder.png", dpi=150)


def copy_audio(target: Path) -> None:
    """The clips the deck plays. This folder is local: cloned audio is never committed."""
    from p15_tts.vocoder import pick_clips

    target.mkdir(parents=True, exist_ok=True)
    demo, clip = STORE_DIR / "demo/standin-a", pick_clips(20, 0)[0].stem
    wanted = {"host-english.wav": demo / "standin-a-stand-in.wav", "stock-spanish.wav": demo / "em_santa-stock.wav", "clone-spanish.wav": demo / "clone-clone.wav",
              **{f"vocoder-{name}.wav": STORE_DIR / "vocoder" / f"{clip}-{file}.wav" for name, file in (("original", "original"), ("griffin", "Griffin-Lim"), ("hifigan", "HiFi-GAN"))}}
    by_key = {line.key: line for line in (*DEV, *TEST)}
    for name, key, voice, change in (("misread.wav", "test33", "clone", {}), ("wrong-tag.wav", "dev02", "clone", {"language_tag": "en"}),
                                     ("right-tag.wav", "dev02", "clone", {}), ("no-guidance.wav", "dev06", "clone", {"guidance": 0.0}), ("guidance.wav", "dev06", "clone", {}),
                                     ("no-stop.wav", "dev01", "clone", {"ignore_stop": True, "max_tokens": 200}), ("short-reference.wav", "dev00", "clone", {"ref_seconds": 2.0}),
                                     ("ten-reference.wav", "dev00", "clone", {})):
        wanted[name] = Speaker(voice, "standin-a", Settings(**change)).clip(normalize(by_key[key].text))["path"]
    raw = next(line for line in DEV if line.key == "dev05")
    wanted["raw-text.wav"] = Speaker("clone", "standin-a").clip(raw.text)["path"]
    wanted["normalized.wav"] = Speaker("clone", "standin-a").clip(normalize(raw.text))["path"]
    for name, source in wanted.items():
        shutil.copyfile(source, target / name)
        print(f"  {name:24s} {source.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    args.assets.mkdir(parents=True, exist_ok=True)
    copy_audio(args.assets / "audio")
    spectrogram_picture(args.assets)
    line = next(line for line in DEV if line.key == "dev06")
    data = {"test": test_rows(), "lines": [[line.key, line.kind] for line in TEST], "calibration": json.loads((OUTPUT_DIR / "calibration.json").read_text()),
            "steps": Watcher("standin-a").watch(normalize(line.text)), "step_line": normalize(line.text)}
    (OUTPUT_DIR / "deck_data.json").write_text(json.dumps(data, separators=(",", ":")))
    print("deck_data.json written")


if __name__ == "__main__":
    main()
