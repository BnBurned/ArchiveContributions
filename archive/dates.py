"""Rule-based resolution of relative and partial dates in memory text (T-125).

`resolve(text, when)` finds expressions such as "yesterday", "last Friday",
"two weeks ago", "next month", "on May 3" or Turkish "dün", "geçen hafta",
"3 gün önce", and resolves each against `when` (the time the text was said).
No LLM: deterministic regexes, English and Turkish (R10: matching runs on
case-folded text; offsets map back to the original because folding here is
length-preserving for the characters these patterns match).

Each hit is a `DateRef` with the span, the resolved day (or the first day of a
resolved week / month / year) and its granularity. `annotate` writes the
resolution next to the phrase, e.g. "yesterday [2023-05-07]", so a reader (or
an answer model) does not have to do the arithmetic.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

DAY, WEEK, MONTH, YEAR = "day", "week", "month", "year"

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = [
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
]  # fmt: skip
_MON_ABBR = {m[:3]: i + 1 for i, m in enumerate(MONTHS)} | {"sept": 9}
NUMBER_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "a couple of": 2, "a couple": 2, "couple of": 2, "a few": 3, "few": 3, "several": 3,
    "bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7, "sekiz": 8,
    "dokuz": 9, "on": 10, "birkaç": 3,
}  # fmt: skip
TR_WEEKDAYS = {
    "pazartesi": 0, "salı": 1, "çarşamba": 2, "perşembe": 3, "cuma": 4, "cumartesi": 5,
    "pazar": 6,
}  # fmt: skip
TR_MONTHS = {
    "ocak": 1, "şubat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "haziran": 6, "temmuz": 7,
    "ağustos": 8, "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12,
}  # fmt: skip


@dataclass(frozen=True)
class DateRef:
    start: int  # span in the original text
    end: int
    day: date  # resolved day; for WEEK the anchor-relative day (anchor -/+ 7n); first
    # day of the month / year for coarser grains
    grain: str  # DAY, WEEK, MONTH or YEAR
    # WEEK only: the day the text was said and the signed number of weeks. Weeks are
    # relative to that day ("the week before 2023-07-09"), never a calendar week:
    # speakers and benchmark annotators mean "about 7 days earlier", and a Monday-start
    # week can fall in the previous month and mislead (T-125 dev check).
    anchor: date | None = None
    weeks: int = 0

    def label(self) -> str:
        if self.grain == DAY:
            return self.day.isoformat()
        if self.grain == WEEK:
            if self.anchor is not None and abs(self.weeks) == 1:
                side = "before" if self.weeks < 0 else "after"
                return f"the week {side} {self.anchor.isoformat()}"
            return f"~{self.day.isoformat()}"
        if self.grain == MONTH:
            return f"{self.day:%Y-%m}"
        return f"{self.day:%Y}"


def _num(raw: str) -> int | None:
    raw = raw.strip()
    if raw.isdigit():
        return int(raw)
    return NUMBER_WORDS.get(raw)


def _add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    y = d.year + m // 12
    return date(y, m % 12 + 1, 1)


def _week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


_NUMW = (
    r"\d{1,2}|a couple of|a couple|couple of|a few|few|several|an?|one|two|three|four|"
    r"five|six|seven|eight|nine|ten|eleven|twelve"
)
_WD = "|".join(WEEKDAYS)
_MON = "|".join(MONTHS) + r"|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
_TR_NUMW = r"\d{1,2}|birkaç|bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on"
_TR_WD = "|".join(sorted(TR_WEEKDAYS, key=len, reverse=True))
_TR_MON = "|".join(TR_MONTHS)
_B = r"(?<![\w])"  # left word boundary that also works for non-ASCII letters
_E = r"(?![\w])"

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (k, re.compile(p))
    for k, p in [
        ("ago", rf"{_B}({_NUMW})\s+(day|week|month|year)s?\s+ago{_E}"),
        ("rel_unit", rf"{_B}(last|next|this past|this coming)\s+(week|month|year|weekend){_E}"),
        ("rel_wd", rf"{_B}(last|next|this past|this coming|this)\s+({_WD}){_E}"),
        ("day_before", rf"{_B}the\s+day\s+before\s+yesterday{_E}"),
        ("day_after", rf"{_B}the\s+day\s+after\s+tomorrow{_E}"),
        (
            "simple",
            rf"{_B}(yesterday|today|tonight|tomorrow|this morning|this evening|"
            rf"this afternoon|last night|earlier today){_E}",
        ),
        ("md", rf"{_B}({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?{_E}"),
        ("dm", rf"{_B}(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON})\.?(?:,?\s+(\d{{4}}))?{_E}"),
        ("iso", rf"{_B}(\d{{4}})-(\d{{2}})-(\d{{2}}){_E}"),
        ("month_year", rf"{_B}(?:in\s+)?({_MON})\s+(\d{{4}}){_E}"),
        # Turkish
        ("tr_ago", rf"{_B}({_TR_NUMW})\s+(gün|hafta|ay|yıl|sene)\s+önce{_E}"),
        ("tr_rel", rf"{_B}(geçen|gelecek|önümüzdeki)\s+(hafta|ay|yıl|sene){_E}"),
        ("tr_wd", rf"{_B}(geçen|gelecek|önümüzdeki|bu)\s+({_TR_WD}){_E}"),
        ("tr_simple", rf"{_B}(dün|bugün|yarın|evvelsi gün|öbür gün){_E}"),
        ("tr_dm", rf"{_B}(\d{{1,2}})\s+({_TR_MON})(?:\s+(\d{{4}}))?{_E}"),
    ]
]


def _resolve_one(kind: str, g: tuple[str | None, ...], d: date) -> tuple | None:
    if kind == "ago" or kind == "tr_ago":
        n = _num(g[0] or "")
        unit = {"gün": "day", "hafta": "week", "ay": "month", "yıl": "year", "sene": "year"}.get(
            g[1] or "", g[1]
        )
        if n is None or n > 60:
            return None
        if unit == "day":
            return d - timedelta(days=n), DAY
        if unit == "week":
            return d - timedelta(weeks=n), WEEK, -n
        if unit == "month":
            return _add_months(d, -n), MONTH
        return date(d.year - n, 1, 1), YEAR
    if kind in ("rel_unit", "tr_rel"):
        sign = -1 if g[0] in ("last", "this past", "geçen") else 1
        unit = {"hafta": "week", "ay": "month", "yıl": "year", "sene": "year"}.get(g[1] or "", g[1])
        if unit == "week":
            return d + timedelta(weeks=sign), WEEK, sign
        if unit == "weekend":
            sat = (
                d - timedelta(days=(d.weekday() - 5) % 7 or 7)
                if sign < 0
                else (d + timedelta(days=(5 - d.weekday()) % 7 or 7))
            )
            return sat, DAY
        if unit == "month":
            return _add_months(d, sign), MONTH
        return date(d.year + sign, 1, 1), YEAR
    if kind in ("rel_wd", "tr_wd"):
        wd = WEEKDAYS.index(g[1]) if kind == "rel_wd" else TR_WEEKDAYS[g[1] or ""]
        mode = g[0]
        if mode in ("last", "this past", "geçen"):
            back = (d.weekday() - wd) % 7 or 7
            return d - timedelta(days=back), DAY
        if mode in ("next", "this coming", "gelecek", "önümüzdeki"):
            fwd = (wd - d.weekday()) % 7 or 7
            return d + timedelta(days=fwd), DAY
        # "this friday" / "bu cuma": the one in the current week
        return _week_start(d) + timedelta(days=wd), DAY
    if kind == "day_before":
        return d - timedelta(days=2), DAY
    if kind == "day_after":
        return d + timedelta(days=2), DAY
    if kind in ("simple", "tr_simple"):
        w = g[0]
        if w in ("yesterday", "last night", "dün"):
            return d - timedelta(days=1), DAY
        if w in ("tomorrow", "yarın"):
            return d + timedelta(days=1), DAY
        if w == "evvelsi gün":
            return d - timedelta(days=2), DAY
        if w == "öbür gün":
            return d + timedelta(days=2), DAY
        return d, DAY
    if kind in ("md", "dm", "tr_dm"):
        if kind == "md":
            mon, day_s, year_s = g[0], g[1], g[2]
        else:
            day_s, mon, year_s = g[0], g[1], g[2]
        m = TR_MONTHS.get(mon or "") if kind == "tr_dm" else _MON_ABBR.get((mon or "")[:3])
        if m is None and kind != "tr_dm":
            m = MONTHS.index(mon) + 1 if mon in MONTHS else None
        day_n = int(day_s or 0)
        if not m or not 1 <= day_n <= 31:
            return None
        year = int(year_s) if year_s else d.year
        if day_n > calendar.monthrange(year, m)[1]:
            return None
        return date(year, m, day_n), DAY
    if kind == "iso":
        try:
            return date(int(g[0] or 0), int(g[1] or 0), int(g[2] or 0)), DAY
        except ValueError:
            return None
    if kind == "month_year":
        m = _MON_ABBR.get((g[0] or "")[:3])
        return (date(int(g[1] or 0), m, 1), MONTH) if m else None
    return None


def find(text: str, when: datetime | date) -> list[DateRef]:
    """Date expressions in `text`, resolved against `when`; non-overlapping, in order."""
    d = when.date() if isinstance(when, datetime) else when
    low = (
        text.lower().replace("İ", "i").replace("I", "ı")
        if any(c in text for c in "İ")
        else (text.lower())
    )
    if len(low) != len(text):  # lower() changed the length (rare): fall back to no hits
        return []
    hits: list[DateRef] = []
    taken: list[tuple[int, int]] = []
    for kind, pat in PATTERNS:
        for m in pat.finditer(low):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue
            try:
                r = _resolve_one(kind, m.groups(), d)
            except (ValueError, OverflowError):
                r = None
            if r is None:
                continue
            taken.append((s, e))
            weeks = r[2] if len(r) > 2 else 0
            hits.append(DateRef(s, e, r[0], r[1], d if r[1] == WEEK else None, weeks))
    hits.sort(key=lambda h: h.start)
    return hits


def annotate(text: str, when: datetime | date, refs: list[DateRef] | None = None) -> str:
    """`text` with each resolvable expression followed by its resolution in brackets.
    Already-explicit full dates (an ISO date, or a day+month with a year) are left alone."""
    refs = find(text, when) if refs is None else refs
    out, pos = [], 0
    for r in refs:
        phrase = text[r.start : r.end]
        if r.grain == DAY and re.search(r"\d{4}", phrase):
            continue
        if r.grain == MONTH and re.search(r"\d{4}", phrase):
            continue
        out.append(text[pos : r.end])
        out.append(f" [{r.label()}]")
        pos = r.end
    out.append(text[pos:])
    return "".join(out)
