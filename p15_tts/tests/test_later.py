"""Streaming, data prep, the listening page and the faults, without loading a model."""
import numpy as np
import pytest

from p15_tts import VOICE_RATE_HZ
from p15_tts.demo import ruler
from p15_tts.faults import BASE, CHANGES, FAULTS, lines_for
from p15_tts.lines import DEMO_SPANISH, DEV, TEST
from p15_tts.listening import question, tally
from p15_tts.prep import LOUDNESS_DB, as_written, cut, level, match
from p15_tts.stream import HOST, playback, pieces


@pytest.mark.parametrize("split, count", [("whole", 1), ("sentence", 4)])
def test_splits(split, count):
    assert len(pieces(DEMO_SPANISH, split)) == count


@pytest.mark.parametrize("split", ["whole", "sentence", "clause"])
def test_no_word_is_lost_when_splitting(split):
    assert " ".join(pieces(DEMO_SPANISH, split)).split() == DEMO_SPANISH.split()


def test_a_tiny_clause_joins_the_next_one():
    assert pieces("Luego, un conductor volvió. Fin.", "clause") == ["Luego, un conductor volvió.", "Fin."]


def test_playback_counts_the_wait_and_the_gaps():
    first, dry = playback([(1.0, 2.0), (2.0, 1.0), (6.0, 1.0)])       # sound lasts until 4.0, next arrives at 6.0
    assert (first, dry) == (1.0, 2.0)


def test_the_server_stays_on_this_computer():
    assert HOST == "127.0.0.1"


def tone(seconds):
    return 0.2 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * VOICE_RATE_HZ)) / VOICE_RATE_HZ)


def test_cut_finds_the_pauses_and_drops_scraps():
    quiet = np.zeros(VOICE_RATE_HZ // 2)
    clips = cut(np.concatenate([tone(6), quiet, tone(7), quiet, tone(1)]))
    assert [round(b - a) for a, b in clips] == [6, 7]


def test_level_hits_the_target_and_never_clips():
    assert 20 * np.log10(np.sqrt((level(tone(2)) ** 2).mean())) == pytest.approx(LOUDNESS_DB, abs=0.01)
    spike = np.zeros(1000)
    spike[5] = 0.01
    assert np.abs(level(spike)).max() == pytest.approx(0.95)


@pytest.mark.parametrize("heard, expected", [
    ("the wind is cold", (3, 7, 0.0)),
    ("the wind was cold", (3, 7, 0.25)),
])
def test_match_finds_the_stretch_of_script(heard, expected):
    script = "stand outside when the wind is cold because of the view".split()
    assert match(heard.split(), script, 2) == expected


def test_training_text_keeps_its_punctuation():
    text = "A synthetic stand-in, not him. Can you?"
    assert as_written(text, 2, 6) == "stand-in, not him."


def test_tally_follows_the_hidden_key():
    key = {"0": {"a": "clone", "b": "em_santa"}, "1": {"a": "em_santa", "b": "clone"}}
    answers = {"0-closer": "a", "1-closer": "a", "0-natural-a": "4", "0-natural-b": "5", "1-natural-a": "3", "1-natural-b": "2"}
    assert tally(answers, key) == {"lines": 2, "clone_picked": 1, "natural_clone": 3.0, "natural_stock": 4.0}


def test_the_page_does_not_give_the_answer_away():
    assert "clone" not in question(0) and "stock" not in question(0)


def test_faults_use_dev_lines_and_change_one_thing():
    for fault in FAULTS:
        assert set(lines_for(fault)) <= set(DEV) and not set(lines_for(fault)) & set(TEST)
        assert all(getattr(BASE, name) != value for name, value in CHANGES.get(fault, {}).items())


def test_ruler_puts_higher_scores_further_right():
    low, high = ruler({"a": 0.1, "b": 0.9}).splitlines()
    assert low.index("o") < high.index("o")
