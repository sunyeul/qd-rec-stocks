"""Numbers in card and thesis text: digits, spelled-out numbers, signs and scales."""

import re
from dataclasses import dataclass

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_WORD = "(?:" + "|".join([*_TENS, *sorted(_UNITS, key=len, reverse=True), "hundred", "thousand"]) + ")"
_SEQ = rf"{_WORD}(?:(?:[\s-]+(?:and\s+)?){_WORD})*"
_SCALES = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9, "t": 1e12, "trillion": 1e12}
# A spelled-out number counts as data when it has a decimal part or a unit; "one of two brands" does not.
_SPELLED = re.compile(
    rf"\b(?P<whole>{_SEQ})(?:[\s-]+point[\s-]+(?P<frac>{_SEQ})\b|(?=[\s-]+(?:percent|per\s+cent|million|billion|trillion|dollars?)\b))",
    re.IGNORECASE)
_SIGN_WORD = re.compile(r"\b(plus|minus)\s+(?=\$?\d)", re.IGNORECASE)
# Digits not glued to a preceding letter: "Q3" and "FY2026" are skipped, "3M" and "12.9" are read.
# The hyphen in "6-12" or "C-127" is not a sign.
_NUMBER = re.compile(r"(?<![A-Za-z\d])(?<!\d[.,])(?P<sign>[+\-−])?\$?(?P<num>\d[\d,]*(?:\.\d+)?)"
                     r"(?:\s*(?P<scale>thousand|million|billion|trillion|[KMBT])\b)?")


@dataclass(frozen=True)
class Number:
    text: str  # digits only, as written
    value: float
    decimals: int
    sign: str  # "+", "-" or "" when none is written
    scale: float | None
    start: int
    end: int

    def __str__(self) -> str:
        return self.sign + self.text


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[\s-]+", text.lower()) if w != "and"]


def _whole(words: list[str]) -> int:
    total = current = 0
    for w in words:
        if w == "hundred":
            current = (current or 1) * 100
        elif w == "thousand":
            total, current = total + (current or 1) * 1000, 0
        else:
            current += _UNITS[w] if w in _UNITS else _TENS[w]
    return total + current


def _fraction(words: list[str]) -> str:
    """Decimal digits as read aloud: "seventy five" -> "75", "seven six" -> "76"."""
    out, i = "", 0
    while i < len(words):
        if words[i] in _TENS and i + 1 < len(words) and 0 < _UNITS.get(words[i + 1], 0) < 10:
            out, i = out + str(_TENS[words[i]] + _UNITS[words[i + 1]]), i + 2
        else:
            out, i = out + str(_whole([words[i]])), i + 1
    return out


def to_digits(text: str) -> str:
    """`text` with spelled-out numbers and signs as digits: "plus thirty-one point six percent" -> "+31.6 percent"."""
    def digits(m: re.Match) -> str:
        whole = str(_whole(_words(m["whole"])))
        return f"{whole}.{_fraction(_words(m['frac']))}" if m["frac"] else whole

    return _SIGN_WORD.sub(lambda m: "+" if m[1].lower() == "plus" else "-", _SPELLED.sub(digits, text))


def find(text: str) -> list[Number]:
    """The numbers in `text`, which should have passed through to_digits."""
    out = []
    for m in _NUMBER.finditer(text):
        num = m["num"].replace(",", "")
        out.append(Number(num, float(num), len(num.split(".")[1]) if "." in num else 0,
                          (m["sign"] or "").replace("−", "-"),
                          _SCALES[m["scale"].lower()] if m["scale"] else None, m.start(), m.end("num")))
    return out


def matches(cited: Number, source: Number, signed: bool = True) -> bool:
    """Whether `cited` is `source`, up to rounding at the precision it is written in.

    Signs conflict only when both are written, and scales only when both have one.
    """
    if signed and cited.sign and source.sign and cited.sign != source.sign:
        return False
    a, b, unit = cited.value, source.value, 10.0 ** -cited.decimals
    if cited.scale and source.scale:
        a, b, unit = a * cited.scale, b * source.scale, unit * cited.scale
    return abs(a - b) <= 0.5 * unit + 1e-9 * max(abs(a), abs(b), 1.0)
