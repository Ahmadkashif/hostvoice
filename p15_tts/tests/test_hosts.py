"""Consent, labels, and keeping audio out of git."""
import subprocess

import numpy as np
import pytest

from p15_tts import PROJECT_DIR, audio, fetch, hosts, stock
from p15_tts.lines import DEMO_ENGLISH, DEV, TEST


def test_the_consent_line_is_in_the_script_the_owner_reads():
    reference, held_out = hosts.script_parts()
    assert reference[0] == hosts.CONSENT_LINE
    assert "agree" not in held_out and len(held_out.split()) > 60


@pytest.mark.parametrize("heard, allowed", [
    (hosts.CONSENT_LINE, True),
    ("This is my own voice and I agree to it being copied on this computer for the host voice project. Welcome back", True),
    ("Welcome back to the show. Today I want to tell you about a small bakery at the end of a long street.", False),
    ("This is my own voice, and I do not agree to it being copied on this computer for the Hostvoice project.", False),
    ("This is my own voice on this computer for the Hostvoice project.", False),
    (hosts.STAND_IN_LINE, False), ("", False)])
def test_consent_is_a_match_or_a_refusal(heard, allowed):
    assert hosts.consent_given(heard) is allowed


def test_no_consent_line_means_no_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(hosts, "STORE_DIR", tmp_path)
    monkeypatch.setattr(hosts, "hear_english", lambda _: "Welcome back to the show.")
    for name in ("reference.wav", "heldout.wav"):
        audio.save(tmp_path / "owner" / name, np.zeros(2400, dtype=np.float32), "stand-in")
    with pytest.raises(hosts.ConsentError):
        hosts.recordings("owner")


def test_a_missing_owner_recording_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(hosts, "STORE_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="OWNER_SCRIPT"):
        hosts.recordings("owner")


@pytest.mark.parametrize("name", ["standin-a", "standin-b"])
def test_stand_ins_are_labelled_everywhere(name):
    assert "not the owner" in hosts.HOSTS[name].label
    path = hosts.HOSTS[name].folder / "reference.wav"
    if not path.exists():
        pytest.skip("run: ./vl -m p15_tts hosts")
    assert "Not the owner" in audio.label(path)


@pytest.mark.parametrize("path", ["data", "p15_tts/outputs/clone.wav", "p15_tts/outputs/a.mp3",
                                  "docs/a.flac", "clone.ogg", "p15_tts/clone.opus"])
def test_git_ignores_audio_wherever_it_lands(path):
    assert subprocess.run(["git", "check-ignore", "-q", path], cwd=PROJECT_DIR).returncode == 0


def test_git_tracks_no_audio():
    tracked = subprocess.run(["git", "ls-files"], cwd=PROJECT_DIR, capture_output=True, text=True).stdout.splitlines()
    assert not [f for f in tracked if f.endswith((".wav", ".mp3", ".flac", ".ogg", ".opus"))]


def test_every_line_has_only_sounds_kokoro_knows():
    import json
    symbols = json.loads((stock.KOKORO_DIR / "tokenizer.json").read_text())["model"]["vocab"]
    texts = [(l.reference, "es") for l in DEV + TEST] + [(DEMO_ENGLISH, "en")]
    assert not {c for text, language in texts for c in stock.phonemes(text, language)} - set(symbols)


def test_a_changed_download_is_thrown_away(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(fetch, "STORE_DIR", tmp_path)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"not the model"))
    model = fetch.MODELS["whisper"]
    with pytest.raises(RuntimeError, match="hash"):
        fetch.fetch_file(model, "model.bin")
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_both_kinds_of_hash(tmp_path):
    path = tmp_path / "a"
    path.write_bytes(b"hello\n")
    assert fetch.file_hash(path, "git:") == "git:ce013625030ba8dba906f756967f9e9ca394464a"
    assert fetch.file_hash(path, "") == "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"
