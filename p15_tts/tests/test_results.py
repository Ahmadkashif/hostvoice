"""The saved results against the targets. A miss is a strict xfail that says why.

These read the committed outputs, so they need no model. If a result ever
improves past its target, the strict xfail fails and has to be removed.
"""
import json
import re

import pytest

from p15_tts import OUTPUT_DIR
from p15_tts.freeze import FROZEN

HOSTS = ("standin-a", "standin-b")


def table(host: str) -> dict:
    rows = re.findall(r"^(clone|e[fm]_\w+|same-voice)\s+(\d+)\s+(-?[\d.]+)\s+([\d.]+)\s+(\d+)", (OUTPUT_DIR / f"test_{host}.txt").read_text(), re.M)
    return {name: {"lines": int(n), "similarity": float(s), "wer": float(w), "bad": int(b)} for name, n, s, w, b in rows}


def interval_line(host: str) -> str:
    text = (OUTPUT_DIR / "test_intervals.txt").read_text()
    return text[text.index(host):].split("standin", 2)[1]


@pytest.fixture(params=HOSTS)
def host(request):
    return request.param


def pick(host):
    return json.loads(FROZEN.read_text())["stock_pick"][host]


def test_all_forty_lines_were_scored(host):
    assert all(row["lines"] == 40 for row in table(host).values()) and len(table(host)) == 5


def test_the_test_ran_on_the_frozen_lines(host):
    assert json.loads(FROZEN.read_text())["test_hash"] in (OUTPUT_DIR / f"test_{host}.txt").read_text()


def test_clone_beats_the_stock_pick_on_voice(host):
    low = float(re.search(r"clone-stock sim \[(-?[\d.]+)", interval_line(host))[1])
    assert low > 0


def test_clone_is_nearer_same_person_than_two_people(host):
    scale = json.loads((OUTPUT_DIR / "calibration.json").read_text())["readers"]
    middle = (scale["real readers, same person"]["mean"] + scale["real readers, two people"]["mean"]) / 2
    assert table(host)["clone"]["similarity"] > middle


@pytest.mark.parametrize("host", [
    pytest.param("standin-a", marks=pytest.mark.xfail(strict=True, reason="6.1%: 2 of the 15 lines hold 5 of the 7 wrong words. The clone still misreads a line now and then")),
    "standin-b"])
def test_clone_wer_on_plain_lines_is_at_most_five(host):
    assert float(re.search(r"plain \{'clone': ([\d.]+)", interval_line(host))[1]) <= 5


def test_stock_wer_is_at_most_five(host):
    assert table(host)[pick(host)]["wer"] <= 5


def test_no_line_skips_or_repeats(host):
    assert table(host)["clone"]["bad"] == 0


@pytest.mark.xfail(strict=True, reason="the clone is rated about 0.65 below the host's own English, by a model never checked on Spanish")
def test_predicted_quality_is_near_the_host(host):
    rated = json.loads((OUTPUT_DIR / "quality.json").read_text())[host]
    assert rated["host, English"] - rated["clone"] <= 0.3


@pytest.mark.xfail(strict=True, reason="Kokoro on this CPU needs about a second for a first sentence")
def test_kokoro_first_audio_is_under_300_ms():
    rows = re.findall(r"^kokoro\s+\d+\s+[\d.]+\s+([\d.]+)", (OUTPUT_DIR / "speed_window2.txt").read_text(), re.M)
    assert min(map(float, rows)) < 0.3


@pytest.mark.xfail(strict=True, reason="17 to 18 s: no GPU here, and the decoder does most of the work")
def test_clone_first_audio_is_under_300_ms():
    rows = re.findall(r"^clone\s+\d+\s+[\d.]+\s+([\d.]+)", (OUTPUT_DIR / "speed_window2.txt").read_text(), re.M)
    assert min(map(float, rows)) < 0.3


def test_the_decks_dots_add_up_to_the_headline():
    import json

    from p15_tts import OUTPUT_DIR

    data = json.loads((OUTPUT_DIR / "deck_data.json").read_text())["test"]
    for name, wrong, alike in (("standin-a/clone", 23, 0.614), ("standin-b/clone", 7, 0.573), ("standin-a/stock", 2, 0.161), ("standin-b/stock", 2, 0.144)):
        rows = data[name]
        assert len(rows) == 40 and sum(r[2] for r in rows) == 434
        assert sum(r[1] for r in rows) == wrong
        assert abs(sum(r[0] for r in rows) / 40 - alike) < 0.001
