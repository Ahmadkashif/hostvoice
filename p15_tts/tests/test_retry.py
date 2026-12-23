"""The retry and the guidance, without loading a model."""
from pathlib import Path

import numpy as np
import pytest

from p15_tts import retry
from p15_tts.asr import CHECKER, SCORER
from p15_tts.clone import START, Cloner, Settings
from p15_tts.evaluate import closest_stock


class FakeSpeaker:
    def __init__(self, seed):
        self.seed = seed

    def clip(self, text):
        return {"path": Path(f"try{self.seed}.wav"), "stopped": True, "work_s": 10.0, "seconds": 2.0}


def run(monkeypatch, wrong):
    monkeypatch.setattr(retry, "check", lambda clip, text: wrong[int(clip["path"].stem[3:])])
    return retry.best_try(lambda s: FakeSpeaker(s.seed), "hola", Settings())


def test_the_checker_is_not_the_scorer():
    assert CHECKER != SCORER


@pytest.mark.parametrize("wrong, tries, kept, extra", [
    ([0.0, 0, 0], 1, 0, 0.0),
    ([0.5, 0.1, 0], 2, 1, 10.0),
    ([0.5, 0.9, 0.3], 3, 2, 20.0),
    ([0.4, 0.4, 0.4], 3, 0, 20.0),
])
def test_stops_at_the_first_good_try_or_keeps_the_best(monkeypatch, wrong, tries, kept, extra):
    clip = run(monkeypatch, wrong)
    assert (clip["tries"], clip["kept"], clip["extra_s"]) == (tries, kept, extra)


class Prompter(Cloner):
    """A cloner with a tiny made-up embedding in place of the model."""
    text_table = np.arange(12, dtype=np.float32).reshape(6, 2)

    def __init__(self, guidance):
        self.settings = Settings(guidance=guidance)
        self.voice = type("V", (), {"prompt": np.ones((1, 3, 2), np.float32)})

    def _embed(self, ids, places):
        word = np.where((ids < START)[..., None], self.text_table[np.minimum(ids, 5)], 0)
        return (word + 100 + places[..., None]).astype(np.float32)


def test_guidance_blanks_words_and_keeps_everything_else():
    ids = np.array([[2, 4, START]])
    row, blank = Prompter(0.5)._prompt(ids)
    assert np.array_equal(row[:3], blank[:3]) and np.array_equal(row[5], blank[5])
    assert np.array_equal(row[3:5] - blank[3:5], Prompter.text_table[[2, 4]])


def test_no_guidance_means_one_row():
    assert len(Prompter(0.0)._prompt(np.array([[2, START]]))) == 1


def test_the_stock_pick_is_the_most_similar_voice():
    def rows(value):
        return [{"similarity": value, "seconds": 1.0, "stopped": True,
                 "heard": {"text": "", "errors": 0, "words": 3, "skipped": False, "repeated": False}}]
    assert closest_stock({"ef_dora": rows(0.1), "em_alex": rows(0.3), "em_santa": rows(0.2)}) == "em_alex"
