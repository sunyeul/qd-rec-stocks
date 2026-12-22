"""Rule-based number check that runs before the judge.

Every number in a thesis's thesis, evidence, catalyst and risks fields must
appear on the stock card or in the investor profile; otherwise the thesis
scores 0 without a judge call. A cited number may be rounded (card 24.6% ->
"25%"), but not changed: its written sign and scale must agree, spelled-out
numbers are read like digits, and a number written right next to a metric
("ROE of 19%") must be that metric's. The falsifier and horizon are exempt
because they set new thresholds and durations by design.
"""

import re

from .numbers import Number, find, matches, to_digits

CHECKED_FIELDS = ("thesis", "evidence", "catalyst", "risks")

# Holding periods ("6 to 12 month horizon", "next 2 quarters") are not data claims.
_PERIOD = re.compile(r"\b\d+(?:\s*(?:-|–|to)\s*\d+)?[\s-]*(?:months?|years?|weeks?|days?|quarters?)\b",
                     re.IGNORECASE)

# metric -> (its label on the card, how a thesis names it). Card labels are those of items.item_text.
_METRICS = {
    "1M return": (r"(?<![\d-])1M", r"(?<![\d-])(?:1M|1[- ]month)(?: total)?(?: returns?)?"),
    "3M return": (r"(?<![\d-])3M", r"(?<![\d-])(?:3M|3[- ]month)(?: total)?(?: returns?)?"),
    "12M return": (r"(?<![\d-])12M", r"(?<![\d-])(?:12M|12[- ]month)(?: total)?(?: returns?)?"),
    "12-1M momentum": (r"12-1M momentum", r"12-1M?(?: momentum)?"),
    "volatility": (r"Volatility \([^)]*\):", r"volatility(?: \([^)]*\))?"),
    "P/E": (r"P/E trailing", r"(?<!forward )P/E(?: trailing)?(?: ratio| multiple)?"),
    "P/B": (r"P/B", r"(?:P/B|price-to-book)(?: ratio| multiple)?"),
    "dividend yield": (r"dividend yield", r"dividend yield"),
    "beta": (r"beta", r"\bbeta"),
    "revenue growth": (r"revenue(?= [+-]?\d)", r"revenue growth(?: rate)?"),
    "earnings growth": (r"earnings(?= [+-]?\d)", r"earnings growth(?: rate)?"),
    "operating margin": (r"operating margin", r"operating margins?"),
    "net margin": (r"net margin", r"net (?:profit )?margins?"),
    "ROE": (r"ROE", r"(?:\bROE|return on equity)"),
    "debt/equity": (r"debt/equity", r"debt(?:/|-to-| to )equity(?: ratio)?"),
}
_LINK = r"(?: YoY)?[\s:=(]*(?:(?:of|at|is|was|near|around|about|approximately|nearly|roughly)\s+){0,2}$"
_CLAIM_BEFORE = {k: re.compile(rf"(?P<label>{claim}){_LINK}", re.IGNORECASE) for k, (_, claim) in _METRICS.items()}
_CLAIM_AFTER = {k: re.compile(rf"\s*(?:%|percent)?\s+(?:YoY )?{claim}(?!\w)", re.IGNORECASE)
                for k, (_, claim) in _METRICS.items()}
# "1M and 3M returns of 4.6% and 7.7%": which number is whose needs parsing, so such lists are not tied to a metric.
_LISTED = re.compile(r"(\S+?),?\s*(?:\band|&|,|/)\s*$", re.IGNORECASE)
_NEGATIVE = re.compile(r"negative|down|drop|declin|decreas|f[ae]ll|los[st]|pullback|contract|slump|slid|retreat|"
                       r"correction|dip|sell-?off|below zero|shr[aiu]nk|underperform|weak", re.IGNORECASE)


_ISO_DATE = re.compile(r"\b(\d{4})-\d\d-\d\d\b")


def _mask_periods(text: str) -> str:
    """Blank out what is not data, keeping offsets: holding periods, and the month and day of ISO dates."""
    text = _ISO_DATE.sub(lambda m: m[1] + " " * 6, text)
    return _PERIOD.sub(lambda m: " " * len(m[0]), text)


def _claimed_metric(text: str, n: Number) -> str | None:
    """The metric a cited number is written right next to, or None."""
    before = text[max(0, n.start - 60):n.start]
    for metric, pattern in _CLAIM_BEFORE.items():
        m = pattern.search(before)
        if m:
            listed = _LISTED.search(before[:m.start("label")])
            return None if listed and not re.search(r"\d%?$", listed[1]) else metric
    for metric, pattern in _CLAIM_AFTER.items():
        m = pattern.match(text, n.end)
        # "10.4% 3M return of 5%": the label belongs to the number after it.
        if m and not re.match(r"\s*(?:of|at|is|was|:)\s", text[m.end():]):
            return metric
    return None


def _split_card(card: str) -> tuple[str, str]:
    """(the numbers section, everything else); a card without sections is all numbers."""
    m = re.search(r"^## Numbers.*?(?=^## |\Z)", card, re.MULTILINE | re.DOTALL)
    return (m[0], card[:m.start()] + card[m.end():]) if m else (card, "")


def _card_metrics(section: str) -> dict[str, Number]:
    out = {}
    for metric, (label, _) in _METRICS.items():
        m = re.search(rf"{label}\s*(?=[+\-$]?\d)", section)
        n = next(iter(find(section[m.end():m.end() + 30])), None) if m else None
        if n:
            out[metric] = n
    return out


def _is_metric_value(text: str, cited: Number, actual: Number) -> bool:
    if not matches(cited, actual):
        return False
    if actual.sign != "-" or cited.sign == "-":
        return True
    # An unsigned citation of a negative value needs a word that says so ("a pullback of 17%").
    return bool(_NEGATIVE.search(text[max(0, cited.start - 60):cited.end + 25]))


def verify(fields: dict, *sources: str) -> dict:
    """{"passed", "unmatched", "checked"} for the thesis fields against the source texts (the card first)."""
    sources = [to_digits(s) for s in sources]
    allowed = [n for s in sources for n in find(_mask_periods(s))]
    numbers_section, rest = _split_card(sources[0]) if sources else ("", "")
    metrics = _card_metrics(numbers_section)
    elsewhere = [n for s in [rest, *sources[1:]] for n in find(_mask_periods(s))]  # news may quote other figures

    unmatched, checked = set(), 0
    for key in CHECKED_FIELDS:
        value = fields.get(key) or ""
        for text in (value if isinstance(value, list) else [value]):
            text = to_digits(str(text))
            for n in find(_mask_periods(text)):
                checked += 1
                metric = _claimed_metric(text, n)
                if not any(matches(n, a) for a in allowed):
                    unmatched.add(str(n))
                elif metric and not (metric in metrics and _is_metric_value(text, n, metrics[metric])) \
                        and not any(matches(n, a) for a in elsewhere):
                    unmatched.add(f"{metric} {n}")
    return {"passed": not unmatched, "unmatched": sorted(unmatched), "checked": checked}
