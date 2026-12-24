"""The text side: numbers, dates and money as a Spanish speaker says them."""
import pytest

from p15_tts.lines import DEV, TEST, lines_hash
from p15_tts.normalize_es import normalize, number_words


@pytest.mark.parametrize("line", [l for l in DEV + TEST], ids=lambda l: l.key)
def test_every_line_matches_the_form_written_by_hand(line):
    assert normalize(line.text) == line.reference


@pytest.mark.parametrize("n, form, words", [
    (0, "alone", "cero"), (16, "alone", "dieciséis"), (21, "masculine", "veintiún"), (21, "feminine", "veintiuna"),
    (31, "masculine", "treinta y un"), (100, "alone", "cien"), (101, "alone", "ciento uno"), (500, "feminine", "quinientas"),
    (1000, "alone", "mil"), (31_000, "masculine", "treinta y un mil"), (200_000, "feminine", "doscientas mil"),
    (1_000_000, "alone", "un millón"), (2_345_678, "alone", "dos millones trescientos cuarenta y cinco mil seiscientos setenta y ocho")])
def test_numbers(n, form, words):
    assert number_words(n, form) == words


@pytest.mark.parametrize("written, spoken", [
    ("$1", "un dólar"), ("$0.50", "cincuenta centavos"), ("$2 millones", "dos millones de dólares"), ("5 mil €", "cinco mil euros"),
    ("1.000.000 €", "un millón de euros"), ("0,05", "cero coma cero cinco"), ("1 km", "un kilómetro"), ("1:00", "una"),
    ("el 3.º", "el tercero"), ("la 3.ª vez", "la tercera vez"), ("Pan, leche, etc.", "Pan, leche, etcétera.")])
def test_written_forms(written, spoken):
    assert normalize(written) == spoken


def test_numbers_out_of_range_are_refused():
    with pytest.raises(ValueError):
        number_words(1_000_000_000)


def test_the_test_set_has_the_planned_mix():
    kinds = [line.kind for line in TEST]
    assert [kinds.count(k) for k in ("plain", "numbers", "long", "chat")] == [15, 10, 5, 10]
    assert not {l.text for l in DEV} & {l.text for l in TEST}
    assert lines_hash(TEST) != lines_hash(DEV)
