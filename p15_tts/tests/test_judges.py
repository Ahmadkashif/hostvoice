"""The judges, checked on cases with a known answer."""
import numpy as np
import pytest

from p15_tts import DATA_DIR, asr, clone, similarity


@pytest.mark.parametrize("said, heard, errors, skipped, repeated", [
    ("Hola a todos.", "hola a todos", 0, False, False),
    ("El episodio dura cuarenta y siete minutos.", "El episodio dura 47 minutos.", 0, False, False),
    ("Este mes nos escucharon veintiún mil quinientas personas.", "Este mes nos escucharon 21,500 personas.", 0, False, False),
    ("La niña soñó.", "La nina soño", 1, False, False),
    ("uno dos tres cuatro cinco", "uno cinco", 3, True, False),
    ("uno dos tres", "uno dos tres uno dos tres", 3, False, True),
    ("uno dos tres", "", 3, True, False)])
def test_word_errors_and_flags(said, heard, errors, skipped, repeated):
    result = asr.compare(said, heard)
    assert (result.errors, result.skipped, result.repeated) == (errors, skipped, repeated)


def test_wer_counts_words_not_lines():
    assert asr.wer([asr.compare("a b c d", "a b c d"), asr.compare("a", "b")]) == pytest.approx(20)


def test_a_known_speaker_is_recognised():
    import soundfile
    folders = sorted((DATA_DIR / "LibriSpeech/dev-clean").iterdir())[:2]
    vectors = [[similarity.embed(soundfile.read(str(p), dtype="float32")[0], 16_000) for p in sorted(f.rglob("*.flac"))[:3]] for f in folders]
    same = vectors[0][0] @ vectors[0][2]
    other = vectors[0][0] @ vectors[1][0]
    assert np.linalg.norm(vectors[0][0]) == pytest.approx(1, abs=1e-5)
    assert same > 0.5 > other


def test_pieces_are_cut_at_pauses():
    rng = np.random.default_rng(0)
    loud, quiet = rng.normal(0, 0.2, 24_000 * 5).astype(np.float32), np.zeros(12_000, dtype=np.float32)
    cut = similarity.pieces(np.concatenate([loud, quiet, loud, quiet]))
    assert [round(len(c) / 24_000) for c in cut] == [5, 5]


def test_the_reference_starts_after_the_opening_line():
    rng = np.random.default_rng(0)
    loud, quiet = rng.normal(0, 0.2, 24_000 * 3).astype(np.float32), np.zeros(12_000, dtype=np.float32)
    start, end = clone.reference_span(np.concatenate([loud, quiet] * 6), 10)
    assert start >= clone.SKIP_OPENING_S and 5 <= end - start <= 10


def test_the_original_way_of_preparing_text():
    assert clone.clean_text("¿Qué  tal; Señor") == "¿que\u0301 tal, sen\u0303or."
    assert clone.clean_text("Señor.", raw=True) == "Señor."


@pytest.mark.parametrize("change, expected", [({}, 5), ({"repetition_penalty": 4.0}, 7), ({"ignore_stop": True}, 5)])
def test_picking_a_token(change, expected):
    scores = np.zeros(8194)
    scores[5], scores[7] = 10.0, 6.0
    settings = clone.Settings(temperature=0, **change)
    assert clone.pick(scores, np.array([5]) if "repetition_penalty" in change else np.array([clone.START]), settings, np.random.default_rng(0)) == expected


def test_the_stop_token_can_be_ignored():
    scores = np.zeros(8194)
    scores[clone.STOP], scores[3] = 10.0, 1.0
    used = np.array([clone.START])
    assert clone.pick(scores, used, clone.Settings(temperature=0), None) == clone.STOP
    assert clone.pick(scores, used, clone.Settings(temperature=0, ignore_stop=True), None) == 3
