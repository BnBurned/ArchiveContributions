"""Rule-based resolution of relative and partial dates in memory text (T-125).

`resolve(text, when)` finds expressions such as "yesterday", "last Friday",
"two weeks ago", "next month", "May 3, 2023" or Turkish "dün", "geçen hafta",
"3 gün önce", and resolves each against `when` (the time the text was said).
No LLM: deterministic regexes, English and Turkish (R10: matching runs on
case-folded text; offsets map back to the original because folding here is
length-preserving for the characters these patterns match).

Each hit is a `DateRef` with the span, the resolved day (or the first day of a
resolved week / month / year) and its granularity. A quantity that is only
partly understood ("2-3 weeks ago", "half a year ago") is no hit at all. A date
without a year ("May 3") and a vague amount ("a few weeks ago") are marked
`uncertain`: a search may use them, but no date is written. `annotate` writes the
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
VAGUE = {"a couple of", "a couple", "couple of", "a few", "few", "several", "birkaç"}  # no exact number
_EN_ONES = {w: NUMBER_WORDS[w] for w in ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")}
_EN_TEENS = {
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}  # fmt: skip
_EN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90,
}  # fmt: skip
_TR_ONES = {w: NUMBER_WORDS[w] for w in ("bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")}
_TR_TENS = {
    "on": 10, "yirmi": 20, "otuz": 30, "kırk": 40, "elli": 50, "altmış": 60, "yetmiş": 70,
    "seksen": 80, "doksan": 90,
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
    # The words do not tell the date: a month and day without a year (`day` holds the year of
    # the session) or a vague amount ("a few weeks ago"). Searched by, never written as a fact.
    uncertain: bool = False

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
    if raw in NUMBER_WORDS:
        return NUMBER_WORDS[raw]
    h = re.fullmatch(r"(?:(\S+?)[\s-]+)?(?:hundred|y\u00fcz)(?:(?:\s+and)?[\s-]+(.+))?", raw)
    if h:
        times = NUMBER_WORDS.get(h.group(1)) if h.group(1) else 1
        rest = _num(h.group(2)) if h.group(2) else 0
        return None if times is None or rest is None else 100 * times + rest
    for words in (_EN_TEENS, _EN_TENS, _TR_TENS):
        if raw in words:
            return words[raw]
    for tens, ones in ((_EN_TENS, _EN_ONES), (_TR_TENS, _TR_ONES)):
        for word, n in tens.items():
            rest = raw[len(word) :].lstrip(" -\t\n")
            if raw.startswith(word) and rest in ones:
                return n + ones[rest]
    return None


def _add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    y = d.year + m // 12
    return date(y, m % 12 + 1, 1)


def _week_start(d: date) -> date:
    return d - timedelta(days=d.weekday())


_EN_COMPOUND = (
    rf"(?:{'|'.join(_EN_TENS)})(?:[\s-]+(?:{'|'.join(_EN_ONES)}))?|{'|'.join(_EN_TEENS)}"
)
_TR_COMPOUND = rf"(?:{'|'.join(_TR_TENS)})(?:[\s-]*(?:{'|'.join(_TR_ONES)}))?"
_EN_HUNDRED = (
    rf"(?:a|{'|'.join(_EN_ONES)})[\s-]+hundred(?:(?:\s+and)?[\s-]+(?:{_EN_COMPOUND}|ten|eleven|twelve|{'|'.join(_EN_ONES)}))?"
)
_TR_HUNDRED = (
    rf"(?:(?:{'|'.join(w for w in _TR_ONES if w != 'bir')})\s+)?y\u00fcz(?:\s+(?:{_TR_COMPOUND}|{'|'.join(_TR_ONES)}))?"
)
_NUMW = (
    rf"{_EN_HUNDRED}|{_EN_COMPOUND}|"
    r"\d{1,3}|a couple of|a couple|couple of|a few|few|several|an?|one|two|three|four|"
    r"five|six|seven|eight|nine|ten|eleven|twelve"
)
_WD = "|".join(WEEKDAYS)
_MON = "|".join(MONTHS) + r"|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
_TR_NUMW = rf"\d{{1,3}}|birkaç|{_TR_HUNDRED}|{_TR_COMPOUND}|{'|'.join(_TR_ONES)}"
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
        ("md", rf"{_B}({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:(?:,\s*|\s+)(\d{{4}}))?{_E}"),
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


# --------------------------------------------------------------------- partial quantities
_ANY_NUM = (
    rf"(?:\d+|{_EN_COMPOUND}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    rf"{_TR_COMPOUND}|{'|'.join(_TR_ONES)})"
)
_UNIT_RANK = {
    "day": 0, "gün": 0, "week": 1, "hafta": 1, "month": 2, "ay": 2, "year": 3, "yıl": 3, "sene": 3,
}  # fmt: skip
_RANGE_BEFORE = re.compile(
    rf"(?<!\w){_ANY_NUM}\s+(?:or|to|ila|veya|ya\s+da)\s+$"
    r"|(?<!\w)(?:hundred|thousand|million|dozen|yüz|bin|buçuk)(?:\s+and)?[\s-]+$"
)
_DASH_BEFORE = re.compile(rf"(?<!\w)({_ANY_NUM})(\s*)[-\u2013](\s*)$")
_LARGER_BEFORE = re.compile(
    rf"(?<!\w){_ANY_NUM}\s+(years?|months?|weeks?|yıl|sene|ay|hafta)(?:\s*,)?(?:\s+(?:and|ve))?\s+$"
    r"|(?<!\w)an?\s+(year|month|week)\s+and\s+$"  # "a year and two months ago"; "for a year, two ..." is not one
)


def _partial(low: str, start: int, num: str, unit: str, turkish: bool) -> bool:
    """The number matched at `start` is only the tail of a longer quantity."""
    head = low[max(0, start - 60) : start]
    if num[0].isdigit() and re.search(r"\d[.,/]$", head):
        return True
    if _RANGE_BEFORE.search(head):
        return True
    if num.isdigit() and len(num) > 1 and (num[0] == "0" or len(num) == 3) and re.search(r"\d\s$", head):
        return True  # "1 000"
    m = _DASH_BEFORE.search(head)
    # a spaced dash is a range only between two of a kind: "chapter 3 - two weeks ago" is not one
    if m and (not (m.group(2) or m.group(3)) or m.group(1)[0].isdigit() == num[0].isdigit()):
        return True
    if num.split()[0] in ("a", "an") and re.search(r"(?<!\w)(?:half|quarter)(?:\s+of)?\s+$", head):
        return True
    m = _LARGER_BEFORE.search(head)
    # "for 5 years and two weeks ago ..." is two statements
    if m and not re.search(r"(?<!\w)(?:for|after|in|over)\s+(?:about\s+|almost\s+|over\s+)?$", head[: m.start()]) \
            and _UNIT_RANK[(m.group(1) or m.group(2)).removesuffix("s")] > _UNIT_RANK[unit]:
        return True
    return turkish and re.search(rf"(?<!\w)(?:\d+|{'|'.join(_TR_ONES)})\s+$", head) is not None


def _is_partial(kind: str, m: re.Match[str], low: str) -> bool:
    if kind in ("ago", "tr_ago"):
        return _partial(low, m.start(), m.group(1), m.group(2), kind == "tr_ago")
    if kind == "rel_unit":
        return re.match(r"\s+(?:and\s+a\s+half|or\s+two)(?!\w)", low[m.end() :]) is not None
    if kind == "md":
        return m.group(3) is None and re.match(r"\.\d", low[m.end() :]) is not None
    if kind in ("dm", "tr_dm"):
        head = low[max(0, m.start() - 12) : m.start()]
        return re.search(r"\d[.,]$|(?<!\d)\d{1,2}\s*[-–/]\s*$", head) is not None
    return False


def _this_year(m: int, day: int, d: date) -> date | None:
    """That day in the year of `d` (29 February: the last year that had one, within four)."""
    for year in range(d.year, d.year - 5, -1):
        if day <= calendar.monthrange(year, m)[1]:
            return date(year, m, day)
    return None


def _resolve_one(kind: str, g: tuple[str | None, ...], d: date) -> tuple | None:
    if kind == "ago" or kind == "tr_ago":
        n = _num(g[0] or "")
        unit = {"gün": "day", "hafta": "week", "ay": "month", "yıl": "year", "sene": "year"}.get(
            g[1] or "", g[1]
        )
        if n is None or n > (99 if unit == "year" else 999):  # a century or more back is no date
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
        if not year_s:
            day = _this_year(m, day_n, d)
            return None if day is None else (day, DAY, 0, True)
        year = int(year_s)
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
        text.replace("İ", "i").replace("I", "ı").lower()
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
            if _is_partial(kind, m, low):
                taken.append((s, e))  # nothing else may read a piece of it
                continue
            try:
                r = _resolve_one(kind, m.groups(), d)
            except (ValueError, OverflowError):
                r = None
            if r is None:
                continue
            taken.append((s, e))
            weeks = r[2] if len(r) > 2 else 0
            unsure = len(r) > 3 or (kind in ("ago", "tr_ago") and m.group(1) in VAGUE)
            hits.append(DateRef(s, e, r[0], r[1], d if r[1] == WEEK else None, weeks, unsure))
    hits.sort(key=lambda h: h.start)
    return hits


def annotate(text: str, when: datetime | date, refs: list[DateRef] | None = None) -> str:
    """`text` with each resolvable expression followed by its resolution in brackets.
    Already-explicit full dates (an ISO date, or a day+month with a year) are left alone."""
    refs = find(text, when) if refs is None else refs
    out, pos = [], 0
    for r in refs:
        phrase = text[r.start : r.end]
        if r.uncertain:
            continue
        if r.grain == DAY and re.search(r"\d{4}", phrase):
            continue
        if r.grain == MONTH and re.search(r"\d{4}", phrase):
            continue
        out.append(text[pos : r.end])
        out.append(f" [{r.label()}]")
        pos = r.end
    out.append(text[pos:])
    return "".join(out)
