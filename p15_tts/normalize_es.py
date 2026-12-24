"""Spanish text as it is written, turned into Spanish as it is said.

What it is: rules for numbers, money, dates, times, percentages, units,
ordinals and abbreviations. No library.
Why it exists in a voice agent: a speech model reads "12/10" or "$3.50" by
guesswork. Saying the words is the text side's job, before any sound is made.

Choices, because Spanish text is ambiguous: a point before exactly three
digits separates thousands (1.200), any other point or comma is a decimal
mark, and 3/4 is a date (day/month).
"""
from __future__ import annotations

import re

SMALL = ("cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete "
         "dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete "
         "veintiocho veintinueve").split()
TENS = ("", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa")
HUNDREDS = ("", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos",
            "ochocientos", "novecientos")
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
ORDINALS = "primer segund tercer cuart quint sext séptim octav noven décim".split()
ABBREVIATIONS = {"Dra.": "doctora", "Dr.": "doctor", "Sra.": "señora", "Sr.": "señor", "EE. UU.": "Estados Unidos",
                 "EE.UU.": "Estados Unidos", "Avda.": "avenida", "Av.": "avenida", "etc.": "etcétera",
                 "p. ej.": "por ejemplo", "aprox.": "aproximadamente", "n.º": "número", "cap.": "capítulo"}
MONEY = {"$": ("dólar", "dólares", "centavo", "centavos"), "€": ("euro", "euros", "céntimo", "céntimos")}
UNITS = {"km/h": "kilómetros por hora", "km": "kilómetros", "kg": "kilos", "min": "minutos", "cm": "centímetros",
         "g": "gramos", "m": "metros", "MB": "megas"}
UNIT_ONE = {"kilómetros por hora": "kilómetro por hora", "megas": "mega"}
MASCULINE_IN_AS = {"días", "programas", "problemas", "idiomas", "temas", "mapas", "sistemas", "planetas", "gramas"}
MAX_NUMBER = 999_999_999
NUMBER = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?"
ENDS_IN_ONE = {"alone": "uno", "masculine": "un", "feminine": "una"}


def below_thousand(n: int, form: str) -> str:
    if n == 100:
        return "cien"
    hundreds, rest = HUNDREDS[n // 100], n % 100
    if form == "feminine":
        hundreds = hundreds.replace("cientos", "cientas").replace("quinientos", "quinientas")
    if rest < 30:
        low = SMALL[rest] if rest else ""
    else:
        low = TENS[rest // 10] + (f" y {SMALL[rest % 10]}" if rest % 10 else "")
    if low.endswith("uno"):
        low = low[:-3] + ("ún" if low == "veintiuno" and form == "masculine" else ENDS_IN_ONE[form])
    return f"{hundreds} {low}".strip()


# [S5] a number has a gender: doscientos libros, doscientas páginas
def number_words(n: int, form: str = "alone") -> str:
    """form: alone (uno), masculine (un libro) or feminine (una página)."""
    if not 0 <= n <= MAX_NUMBER:
        raise ValueError(f"{n} is outside 0 to {MAX_NUMBER}")
    if n == 0:
        return "cero"
    millions, thousands, rest = n // 1_000_000, n // 1000 % 1000, n % 1000
    parts = []
    if millions:
        parts.append("un millón" if millions == 1 else f"{number_words(millions, 'masculine')} millones")
    if thousands:
        parts.append("mil" if thousands == 1 else f"{below_thousand(thousands, _before_mil(thousands, form))} mil")
    if rest:
        parts.append(below_thousand(rest, form))
    return " ".join(parts)


def _before_mil(thousands: int, form: str) -> str:
    """treinta y un mil, but doscientas mil personas."""
    return "feminine" if form == "feminine" and thousands % 10 != 1 else "masculine"


def read_number(text: str) -> tuple[int, str]:
    """'1.200,5' to (1200, '5'). The second part is the decimals as written."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", text):
        text = text.replace(".", "")
    whole, _, decimals = text.replace(",", ".").partition(".")
    return int(whole), decimals


def say_number(text: str, form: str = "alone") -> str:
    whole, decimals = read_number(text)
    if not decimals:
        return number_words(whole, form)
    zeros = len(decimals) - len(decimals.lstrip("0"))
    tail = ["cero"] * zeros + ([number_words(int(decimals))] if int(decimals) else [])
    return f"{number_words(whole)} coma {' '.join(tail)}"


def say_money(amount: str, sign: str, scale: str | None) -> str:
    one, many, cent, cents = MONEY[sign]
    if scale:
        return f"{say_number(amount, 'masculine')} {scale} {'' if scale == 'mil' else 'de '}{many}"
    whole, decimals = read_number(amount)
    small = int(decimals.ljust(2, "0")[:2]) if decimals else 0
    cents_only = f"{number_words(small, 'masculine')} {cent if small == 1 else cents}"
    if small and not whole:
        return cents_only
    link = "de " if whole and whole % 1_000_000 == 0 else ""
    words = f"{number_words(whole, 'masculine')} {link}{one if whole == 1 else many}"
    return words + (f" con {cents_only}" if small else "")


def say_date(day: str, month: str, year: str | None) -> str:
    words = f"{number_words(int(day))} de {MONTHS[int(month) - 1]}"
    return words + (f" de {number_words(int(year))}" if year else "")


def say_time(hour: str, minute: str) -> str:
    words = number_words(int(hour), "feminine")
    return words + (f" y {number_words(int(minute))}" if int(minute) else "")


def say_ordinal(n: int, mark: str, before_noun: bool) -> str:
    """primero and tercero lose their last letter before a noun: tercer programa."""
    if mark == "º" and before_noun and n in (1, 3):
        return ORDINALS[n - 1]
    return ORDINALS[n - 1] + ("o" if mark == "º" else "a")


def say_unit(amount: str, unit: str) -> str:
    name = UNITS[unit]
    if amount == "1":
        name = UNIT_ONE.get(name, name[:-1])
    return f"{say_number(amount, 'masculine')} {name}"


def noun_form(following: str) -> str:
    """Which form the number takes, guessed from the next word."""
    noun = re.match(r"\s+([a-záéíóúñü]+)", following)
    if not noun:
        return "alone"
    word = noun.group(1)
    if word in ("de", "del", "y", "o", "a", "al", "por", "en", "que", "con", "es", "para", "son", "fue"):
        return "alone"
    feminine = word.endswith(("as", "a", "ciones", "siones", "dades", "veces", "ción")) and word not in MASCULINE_IN_AS
    return "feminine" if feminine else "masculine"


# [S4] written Spanish to spoken Spanish, most specific pattern first
def normalize(text: str) -> str:
    for short, long in ABBREVIATIONS.items():
        ends_sentence = short.endswith(".") and text.rstrip().endswith(short)
        text = re.sub(rf"(?<!\w){re.escape(short)}", long, text)
        text = text.rstrip() + "." if ends_sentence else text
    units = "|".join(re.escape(u) for u in UNITS)
    steps = (
        (rf"([$€])\s?({NUMBER})(?:\s(millones|millón|mil))?", lambda m: say_money(m[2], m[1], m[3])),
        (rf"({NUMBER})(?:\s(millones|millón|mil))?\s?([$€])", lambda m: say_money(m[1], m[3], m[2])),
        (r"\b(\d{1,2})/(0?[1-9]|1[0-2])(?:/(\d{4}))?\b", lambda m: say_date(m[1], m[2], m[3])),
        (r"\b([01]?\d|2[0-3]):([0-5]\d)(?:\s?h\b)?", lambda m: say_time(m[1], m[2])),
        (rf"({NUMBER})\s?%", lambda m: f"{say_number(m[1])} por ciento"),
        (r"\b(10|[1-9])\.([ºª])(\s+[a-záéíóúñü])?", lambda m: say_ordinal(int(m[1]), m[2], bool(m[3])) + (m[3] or "")),
        (rf"\b({NUMBER})\s?({units})\b", lambda m: say_unit(m[1], m[2])),
        (rf"\b({NUMBER})\b", lambda m: say_number(m[1], noun_form(m.string[m.end():]))),
    )
    for pattern, spoken in steps:
        text = re.sub(pattern, spoken, text)
    return re.sub(r"\s+", " ", text).strip()


def run_normalize(args) -> None:
    for text in args.text:
        print(f"written: {text}\nspoken:  {normalize(text)}")
