"""The test run must refuse anything that changed after the freeze."""
import dataclasses
import json

import pytest

from p15_tts import freeze
from p15_tts.clone import Settings


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "FROZEN", tmp_path / "frozen.json")
    return freeze.FROZEN


def test_no_freeze_means_no_test(frozen):
    with pytest.raises(SystemExit, match="freeze"):
        freeze.require_frozen(Settings())


def test_unchanged_settings_pass(frozen):
    frozen.write_text(json.dumps({**freeze.current(Settings()), "stock_pick": {"standin-a": "em_santa"}}))
    assert freeze.require_frozen(Settings())["stock_pick"]["standin-a"] == "em_santa"


@pytest.mark.parametrize("change", [{"temperature": 0.5}, {"guidance": 0.0}, {"seed": 1}, {"ref_seconds": 15.0}])
def test_a_changed_setting_is_refused(frozen, change):
    frozen.write_text(json.dumps(freeze.current(Settings())))
    with pytest.raises(SystemExit, match="settings"):
        freeze.require_frozen(dataclasses.replace(Settings(), **change))


def test_a_changed_test_line_is_refused(frozen, monkeypatch):
    frozen.write_text(json.dumps(freeze.current(Settings())))
    monkeypatch.setattr(freeze, "TEST", freeze.TEST[:-1])
    with pytest.raises(SystemExit, match="test_hash"):
        freeze.require_frozen(Settings())
