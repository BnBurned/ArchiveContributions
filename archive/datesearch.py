"""date_search: a period named in the question (or given by the caller) limits or favours the search (vB4.3).

    mem.recall("What did we discuss last week?", now="2023-05-17")      # date_search = "filter"
    mem.recall("What did Ada say?", since="2023-05-01", until="2023-05-31")

Three steps, none of them a language model:
  1. Find the date words with archive/dates.py (the parser the rest of Archive uses; English and
     Turkish) and add what it does not cover: bare months and years ("in May", "2023 yılında"),
     "this week/month/year", "the last 3 weeks", "on Friday", and the connectors since / after /
     before / until / between ... and / from ... to (Turkish: -den beri, -den önce, -den sonra,
     -e kadar, X ile Y arasında).
  2. Turn them into one closed day range [since, until] (either end may be open). Calendar units:
     "last week" is the calendar week before the one `now` is in, "in May 2023" the whole month.
  3. Decide whether the range limits the question at all. A question that asks WHEN something
     happened ("When did Ada adopt the cat?", "Ne zaman ...?") asks for a date; a date phrase inside
     it is not trusted as a limit: filter is lowered to boost.

The caller's `since` / `until` win: when either is given, the dates of the question are not used as
a range. In every case the date phrase is cut from the text that is searched.
Dates of messages come from the node (attrs["at"]); messages without one are never "in range".

What each mode does (Limbo.scope, archive/limbo/limbo.py):
  boost   candidates inside the range move up the packing order by a fixed number of places; the
          best three candidates of the ordinary ranking keep their precedence over everything
          outside the range, so strong evidence is never buried by a date.
  filter  only messages inside the range are searched (the store the question sees is narrowed:
          vector search, keyword search, backfill) and anything outside is dropped from the pack.
In both the date phrase is removed from the text that is searched: "last week" must not pull messages
that merely contain those words (this holds for the caller's since/until and for "when" questions too).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from archive import dates as D
from archive.contracts import NodeKind

MODES = ("off", "boost", "filter")
BOOST_PLACES = 10  # in boost mode a candidate in range moves up at least this many places ...
BOOST_SHARE = 4  # ... or len(order) // BOOST_SHARE, whichever is more
PROTECT_TOP = 3  # the best candidates of the plain ranking are never pushed behind out-of-range ones
MIN_QUERY_WORDS = 2  # fewer words left after cutting the phrase: the question is kept whole

_PREP = r"(?:in|on|during|at|of|for|over|within|throughout|around|from|by|since|until|till|before|after|between|through)"
_YEAR_RE = r"(?:19|20)\d{2}"


# --------------------------------------------------------------------------- now, bounds
def parse_now(now) -> datetime:
    """`now` as an aware datetime: None = the present (UTC); a datetime, a date or an ISO string."""
    if now is None:
        return datetime.now(UTC)
    if isinstance(now, datetime):
        return now if now.tzinfo else now.replace(tzinfo=UTC)
    if isinstance(now, date):
        return datetime(now.year, now.month, now.day, tzinfo=UTC)
    if isinstance(now, str):
        d = datetime.fromisoformat(now)
        return d if d.tzinfo else d.replace(tzinfo=UTC)
    raise TypeError(f"now must be a datetime, a date or an ISO string, not {type(now).__name__}")


def parse_bound(value, what: str) -> date | None:
    """A caller's since/until as a day (the time of day is ignored; both ends are inclusive)."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()[:10])
        except ValueError:
            pass
    raise ValueError(f"{what} must be a date, a datetime or an ISO date text (YYYY-MM-DD), got {value!r}")


# --------------------------------------------------------------------------- ranges
@dataclass(frozen=True)
class Period:
    since: date | None  # first day, inclusive; None = open
    until: date | None  # last day, inclusive; None = open
    source: str  # "caller" | "question"
    mode: str  # "boost" | "filter" (after lowering)
    phrase: str  # the words that gave the range ("" for the caller)
    query: str  # what to search for: the question without the phrase
    lowered: str = ""  # why filter became boost

    def contains(self, day: date | None) -> bool:
        if day is None:
            return False
        return (self.since is None or day >= self.since) and (self.until is None or day <= self.until)

    def label(self) -> str:
        a = self.since.isoformat() if self.since else "..."
        b = self.until.isoformat() if self.until else "..."
        return a if a == b else f"{a} - {b}"

    def as_dict(self) -> dict:
        return {"since": self.since, "until": self.until, "source": self.source, "mode": self.mode,
                "phrase": self.phrase, "query": self.query, "lowered": self.lowered}


def _month_bounds(d: date) -> tuple[date, date]:
    first = d.replace(day=1)
    nxt = (first.replace(day=28) + timedelta(days=4)).replace(day=1)
    return first, nxt - timedelta(days=1)


def _week_bounds(d: date) -> tuple[date, date]:
    mon = d - timedelta(days=d.weekday())
    return mon, mon + timedelta(days=6)


def month_window(month: int, today: date) -> tuple[date, date]:
    """The most recent month of that number that has started (this year or the last)."""
    y = today.year if month <= today.month else today.year - 1
    return _month_bounds(date(y, month, 1))


@dataclass
class _Ref:
    start: int
    end: int
    lo: date
    hi: date
    kind: str = "date"  # "date" | "year" | "rolling"
    mon: int = 0  # bare month (no year said): its number, so a year named in the same question can fix it


def _span_of(r: D.DateRef, text: str, today: date) -> _Ref:
    d = r.day
    phrase = text[r.start : r.end].lower()
    if r.grain == D.DAY:
        lo = hi = d
        if "weekend" in phrase or "hafta sonu" in phrase:
            hi = lo + timedelta(days=1)
        elif re.search(r"(?:days?|gün)\s+(?:ago|önce)", phrase) and (
                not re.match(r"(?:1|a|an|one|bir)\s", phrase) or re.search(r"hundred|yüz", phrase)):
            lo, hi = d - timedelta(days=1), d + timedelta(days=1)  # "3 days ago" is said loosely
        elif not re.search(r"\d{4}", phrase) and re.search(r"[a-zçğıöşü]+\.?\s+\d|\d(?:st|nd|rd|th)?\s+(?:of\s+)?[a-zçğıöşü]", phrase) \
                and not re.search(r"yesterday|today|tomorrow|dün|bugün|yarın|last|next|this|geçen|gelecek", phrase) \
                and d > today:  # "May 3" said before May 3 this year: last year's
            try:
                lo = hi = d.replace(year=d.year - 1)
            except ValueError:
                lo = hi = d - timedelta(days=365)
        return _Ref(r.start, r.end, lo, hi)
    if r.grain == D.WEEK:
        lo, hi = _week_bounds(d)
        return _Ref(r.start, r.end, lo, hi)
    if r.grain == D.MONTH:
        lo, hi = _month_bounds(d)
        return _Ref(r.start, r.end, lo, hi)
    return _Ref(r.start, r.end, date(d.year, 1, 1), date(d.year, 12, 31), "year")


_EN_MON = "|".join(sorted(D.MONTHS + ["jan", "feb", "mar", "apr", "jun", "jul", "aug", "sept", "sep", "oct", "nov", "dec"],
                          key=len, reverse=True))
_TR_MON = "|".join(D.TR_MONTHS)
_TR_SUF = r"(?:['’]?(?:ta|te|da|de|tan|ten|dan|den|ya|ye|a|e|ın|in|un|ün|ı|i)(?![a-zçğıöşü]))?"
_NUMW = {**{k: v for k, v in D.NUMBER_WORDS.items() if " " not in k}}
_EN_ROLL = re.compile(
    rf"(?<!\w)(?:in |over |during |within )?the\s+(?:last|past)\s+(\d{{1,3}}|{D._EN_HUNDRED}|{D._EN_COMPOUND}|{'|'.join(k for k in _NUMW if k.isalpha() and k not in ('a', 'an', 'on', 'bir', 'few', 'several', 'couple'))})\s+(day|week|month|year)s(?!\w)")
_TR_ROLL = re.compile(
    rf"(?<!\w)son\s+(\d{{1,3}}|birkaç|{D._TR_HUNDRED}|{D._TR_COMPOUND}|iki|üç|dört|beş|altı|yedi|sekiz|dokuz)\s+(gün|hafta|ay|yıl|sene)(?:da|de|içinde)?(?!\w)")
_THIS = re.compile(r"(?<!\w)(?:this|bu)\s+(week|month|year|hafta|ay|yıl|sene)(?!\w)")
_ON_WD = re.compile(rf"(?<!\w)on\s+({'|'.join(D.WEEKDAYS)})(?!\w)")
_EN_MONTH = re.compile(rf"(?<!\w){_PREP}\s+({_EN_MON})\.?(?!\s*\d)(?!\w)")
_TR_MONTH = re.compile(rf"(?<!\w)({_TR_MON})(?:(?:['’](?:ta|te|da|de|tan|ten|dan|den|ya|ye|a|e|ın|in))|(?:\s+ay(?:ı|ında|ından|a|ında|ında))|(?:ta|te|da|de|tan|ten|dan|den)(?![a-zçğıöşü]))(?!\w)")
_TR_MONTH_YEAR = re.compile(rf"(?<!\w)({_TR_MON})\s+({_YEAR_RE}){_TR_SUF}(?!\w)")
_EN_YEAR = re.compile(rf"(?<!\w)({_YEAR_RE})(?!\w)")
_TR_YEAR = re.compile(rf"(?<!\w)({_YEAR_RE})\s*(?:yılında|yılı|yılının|senesinde|['’]?(?:te|ta|de|da|ten|tan|den|dan)(?![a-zçğıöşü]))")
def _extra_refs(text: str, low: str, today: date) -> list[_Ref]:
    out: list[_Ref] = []
    for m in _EN_ROLL.finditer(low):
        n, unit = D._num(m.group(1)), m.group(2)
        days = {"day": 1, "week": 7, "month": 30, "year": 365}[unit] * n
        out.append(_Ref(m.start(), m.end(), today - timedelta(days=days), today, "rolling"))
    for m in _TR_ROLL.finditer(low):
        n = D._num(m.group(1))
        days = {"gün": 1, "hafta": 7, "ay": 30, "yıl": 365, "sene": 365}[m.group(2)] * n
        out.append(_Ref(m.start(), m.end(), today - timedelta(days=days), today, "rolling"))
    for m in _THIS.finditer(low):
        u = {"hafta": "week", "ay": "month", "yıl": "year", "sene": "year"}.get(m.group(1), m.group(1))
        lo, hi = _week_bounds(today) if u == "week" else _month_bounds(today) if u == "month" else (
            date(today.year, 1, 1), date(today.year, 12, 31))
        out.append(_Ref(m.start(), m.end(), lo, hi, "year" if u == "year" else "date"))
    for m in _ON_WD.finditer(low):
        wd = D.WEEKDAYS.index(m.group(1))
        day = today - timedelta(days=(today.weekday() - wd) % 7)
        out.append(_Ref(m.start(), m.end(), day, day))
    for m in _EN_MONTH.finditer(low):
        name = m.group(1)
        if name == "may" and "May" not in text[m.start():m.end()]:
            continue  # the verb
        mon = D._MON_ABBR.get(name[:3]) if name not in ("sept",) else 9
        if mon:
            lo, hi = month_window(mon, today)
            out.append(_Ref(m.start(1), m.end(), lo, hi, "date", mon))
    for m in _TR_MONTH_YEAR.finditer(low):
        lo, hi = _month_bounds(date(int(m.group(2)), D.TR_MONTHS[m.group(1)], 1))
        out.append(_Ref(m.start(), m.end(), lo, hi))
    for m in _TR_MONTH.finditer(low):
        lo, hi = month_window(D.TR_MONTHS[m.group(1)], today)
        out.append(_Ref(m.start(), m.end(), lo, hi, "date", D.TR_MONTHS[m.group(1)]))
    for m in _TR_YEAR.finditer(low):
        y = int(m.group(1))
        out.append(_Ref(m.start(), m.end(), date(y, 1, 1), date(y, 12, 31), "year"))
    return out


def _bare_years(low: str, taken: list[_Ref]) -> list[_Ref]:
    """"in 2023", "since 2021", and the second year of "between 2021 and 2023"."""
    out: list[_Ref] = []
    cands = [m for m in _EN_YEAR.finditer(low) if not any(r.start <= m.start() < r.end for r in taken)]
    prev: _Ref | None = None
    for m in cands:
        head = low[max(0, m.start() - 14): m.start()]
        ok = re.search(rf"(?<!\w){_PREP}\s+$", head) is not None
        if not ok and prev is not None and prev.kind == "year":
            gap = low[prev.end : m.start()]
            ok = re.fullmatch(r"\s*(?:and|to|until|till|through|-|–)\s*", gap) is not None
        if ok:
            y = int(m.group(1))
            prev = _Ref(m.start(), m.end(), date(y, 1, 1), date(y, 12, 31), "year")
            out.append(prev)
    return out


# --------------------------------------------------------------------------- connectors
_WHEN_EN = re.compile(
    r"(?<!\w)(?:when\s+(?:did|do|does|was|were|is|are|will|would|has|have|had|can|could|should)"
    r"|^\W*(?:and\s+|so\s+|but\s+)?when\b|what\s+(?:date|day|time|year|month|week)\b|which\s+(?:date|day|year|month|week)\b"
    r"|how\s+long\s+(?:ago|has|have|had|since|before|until)|how\s+(?:many|much)\s+(?:days?|weeks?|months?|years?)\s+"
    r"(?:ago|since|before|after|between|until|passed|has|have|had)|how\s+long\b[^?]*\b(?:ago|since))")
_WHEN_TR = re.compile(
    r"(?<!\w)(?:ne\s+zaman|hangi\s+(?:gün|tarih|tarihte|ay|yıl|hafta|saat|günde|ayda|yılda)|kaç\s+(?:gün|hafta|ay|yıl|sene)\s+"
    r"(?:önce|sonra|geçti)|ne\s+kadar\s+(?:önce|süre)|tarihi\s+ne)")


def asks_when(question: str) -> bool:
    """The question asks for a date or a time ("When did ...", "Ne zaman ...", "What day ...")."""
    low = _norm(question)
    return bool(_WHEN_EN.search(low) or _WHEN_TR.search(low))


@dataclass
class _Piece:
    lo: date | None
    hi: date | None
    cut: tuple[int, int]
    directional: bool = False


def _pieces(low: str, refs: list[_Ref]) -> list[_Piece]:
    """Group the references with the words around them into ranges (see module doc)."""
    pieces: list[_Piece] = []
    used: set[int] = set()
    one = timedelta(days=1)
    for i, r in enumerate(refs):
        if i in used:
            continue
        head = low[max(0, (refs[i - 1].end if i else 0)): r.start]
        tail_end = refs[i + 1].start if i + 1 < len(refs) else len(low)
        tail = low[r.end : tail_end]
        nxt = refs[i + 1] if i + 1 < len(refs) and (i + 1) not in used else None
        # between X and Y / from X to Y / X ile Y arasında
        gap = low[r.end : nxt.start] if nxt else ""
        pair = None
        if nxt is not None:
            base = refs[i - 1].end if i else 0
            mh = re.search(r"(?<!\w)(between|from)\s*$", head)
            if mh and re.fullmatch(r"\s*(?:and|to|until|till|through|-|–)\s*", gap):
                pair = (base + mh.start(), nxt.end)
            else:
                ma = re.match(r"\s*(?:arasında|arası|arasındaki)", low[nxt.end:])
                mk = re.match(r"\s*kadar(?!\w)", low[nxt.end:])
                if ma and re.fullmatch(r"\s*(?:ile|ve)\s*", gap):
                    pair = (r.start, nxt.end + ma.end())
                elif mk and re.search(r"(?:tan|ten|dan|den)$", low[r.start:r.end]) and not gap.strip():
                    pair = (r.start, nxt.end + mk.end())  # Haziran'dan Eylül'e kadar
        if pair is not None:
            pieces.append(_Piece(r.lo, nxt.hi, pair))
            used |= {i, i + 1}
            continue
        m = re.search(r"(?<!\w)(since|after|following|before|prior to|until|till|up to|by|from)\s*$", head)
        if m:
            w = m.group(1)
            cut = (max(0, (refs[i - 1].end if i else 0)) + m.start(), r.end)
            if w in ("since", "from"):
                pieces.append(_Piece(r.lo, None, cut, True))
            elif w in ("after", "following"):
                pieces.append(_Piece(r.hi + one, None, cut, True))
            elif w in ("before", "prior to"):
                pieces.append(_Piece(None, r.lo - one, cut, True))
            else:
                pieces.append(_Piece(None, r.hi, cut, True))
            continue
        m = re.match(r"\s*['’]?(?:den|dan|ten|tan)?\s*(beri|itibaren|önce|sonra)(?!\w)", tail)
        if m and not re.match(r"\s*(?:\d|bir|iki)", tail):
            w = m.group(1)
            cut = (r.start, r.end + m.end())
            if w in ("beri", "itibaren"):
                pieces.append(_Piece(r.lo, None, cut, True))
            elif w == "önce":
                pieces.append(_Piece(None, r.lo - one, cut, True))
            else:
                pieces.append(_Piece(r.hi + one, None, cut, True))
            continue
        m = re.match(r"\s*['’]?(?:e|a|ye|ya|ne|na)?\s*kadar(?!\w)", tail)
        if m:
            pieces.append(_Piece(None, r.hi, (r.start, r.end + m.end()), True))
            continue
        head_cut = re.search(rf"(?<!\w){_PREP}\s+$", head) if head else None
        start = r.start
        if head_cut and r.kind != "rolling":
            start = max(0, (refs[i - 1].end if i else 0)) + head_cut.start()
        tail_cut = re.match(r"['’]?(?:te|ta|de|da|ten|tan|den|dan|deki|daki|teki|taki)(?![a-zçğıöşü])", low[r.end:])
        pieces.append(_Piece(r.lo, r.hi, (start, r.end + (tail_cut.end() if tail_cut else 0))))
    return pieces


def _cut_text(text: str, spans: Iterable[tuple[int, int]]) -> str:
    out, pos = [], 0
    for s, e in sorted(spans):
        if s < pos:
            continue
        out.append(text[pos:s])
        pos = e
    out.append(text[pos:])
    s = re.sub(r"\s+", " ", "".join(out)).strip()
    s = re.sub(r"\s+([?.!,;:])", r"\1", s)
    return re.sub(r"^[,;:\s]+", "", s)


def _norm(text: str) -> str:
    """Lower case that keeps every character's position (Turkish dotted/dotless i when the text has an İ)."""
    tr = "İ" in text
    out = "".join("i" if c == "İ" else "ı" if (c == "I" and tr) else c.lower() for c in text)
    return out if len(out) == len(text) else text


def find_period(question: str, now: datetime) -> tuple[date | None, date | None, list[tuple[int, int]]] | None:
    """(since, until, spans of the words used) for the dates in a question, or None."""
    today = now.date()
    low = _norm(question)
    if len(low) != len(question):
        return None
    refs = [_span_of(r, low, today) for r in D.find(low, now)]
    for x in _extra_refs(question, low, today):
        if not any(x.start < r.end and r.start < x.end for r in refs):
            refs.append(x)
    refs.sort(key=lambda r: r.start)
    for y in _bare_years(low, refs):
        if not any(y.start < r.end and r.start < y.end for r in refs):
            refs.append(y)
    refs.sort(key=lambda r: r.start)
    if not refs:
        return None
    years = [r for r in refs if r.kind == "year"]
    absorbed: list[tuple[int, int]] = []
    if len(years) == 1 and any(r.mon for r in refs):  # "this year in March": the month of that year
        y = years[0].lo.year
        for r in refs:
            if r.mon:
                r.lo, r.hi = _month_bounds(date(y, r.mon, 1))
        absorbed = [(years[0].start, years[0].end)]
        refs = [r for r in refs if r is not years[0]]
    pieces = _pieces(low, refs)
    since: date | None = None
    until: date | None = None
    plain_lo: date | None = None
    plain_hi: date | None = None
    for p in pieces:
        if p.directional:
            if p.lo is not None:
                since = p.lo if since is None else max(since, p.lo)
            if p.hi is not None:
                until = p.hi if until is None else min(until, p.hi)
        else:
            plain_lo = p.lo if plain_lo is None else min(plain_lo, p.lo)
            plain_hi = p.hi if plain_hi is None else max(plain_hi, p.hi)
    if plain_lo is not None:
        since = plain_lo if since is None else max(since, plain_lo)
        until = plain_hi if until is None else min(until, plain_hi)
    if since is not None and until is not None and since > until:
        return None
    return since, until, [p.cut for p in pieces] + absorbed


def resolve(question: str, now, since=None, until=None, mode: str = "filter") -> Period | None:
    """The period for a recall, or None (nothing limits the search).

    Caller bounds win over the question's own dates. A question that asks when something
    happened is, in filter mode, only boosted. The date phrase is cut from the search text in all
    cases (unless fewer than MIN_QUERY_WORDS words would be left)."""
    a, b = parse_bound(since, "since"), parse_bound(until, "until")
    if a is not None and b is not None and a > b:
        raise ValueError(f"since ({a}) is after until ({b})")
    found = find_period(question, parse_now(now))
    spans = found[2] if found is not None else []
    query = _cut_text(question, spans) if spans else question
    if len(re.findall(r"\w+", query)) < MIN_QUERY_WORDS:
        query = question
    if a is not None or b is not None:  # the caller's range wins; a date phrase in the text is cut all the same
        return Period(a, b, "caller", mode, "", query)
    if found is None:
        return None
    lo, hi, spans = found
    phrase = "; ".join(question[s:e].strip() for s, e in sorted(spans))
    if asks_when(question):  # "When did ...": a date inside is not trusted as a limit
        return Period(lo, hi, "question", "boost", phrase, query,
                      "the question asks when something happened" if mode == "filter" else "")
    return Period(lo, hi, "question", mode, phrase, query)


# --------------------------------------------------------------------------- messages' days
_LABEL_DAY = re.compile(r"@ (\d{4}-\d{2}-\d{2})(?:[T ]\S+)?(?: \(part \d+/\d+\))?$")


def node_day(node) -> date | None:
    raw = node.attrs.get("at") if getattr(node, "attrs", None) else None
    if raw:
        try:
            day = date.fromisoformat(str(raw)[:10])
            m = _LABEL_DAY.search(node.label or "")
            # "at" is the session's start plus the turn number in seconds: a late session runs past
            # midnight, its label keeps the session's day
            if m and day - date.fromisoformat(m.group(1)) == timedelta(days=1):
                return date.fromisoformat(m.group(1))
            return day
        except ValueError:
            return None
    m = re.match(r"session (\d{4}-\d{2}-\d{2})", node.label or "")
    if m:
        return date.fromisoformat(m.group(1))
    return None


def day_index(store) -> dict[str, date | None]:
    """node id -> day (None: undated) for this store (a user's view only sees its own nodes)."""
    ids = store.node_ids(None)
    return {n.id: node_day(n) for n in store.get_nodes(ids)}


class ScopedStore:
    """The store as a question sees it under `filter`: searches return only the allowed nodes.
    Everything else is the real store's."""

    def __init__(self, inner, allowed: set[str]) -> None:
        self._inner, self._allowed = inner, allowed

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def knn(self, vector, k, kinds=None, exclude=()):
        if k <= 0:
            return []
        hits = self._inner.knn(vector, max(k, self._inner.count_nodes()), kinds, exclude)
        return [h for h in hits if h.id in self._allowed][:k]

    def text_search(self, query, k, kinds=None):
        if k <= 0:
            return []
        hits = self._inner.text_search(query, max(k, self._inner.count_nodes()), kinds)
        return [h for h in hits if h.id in self._allowed][:k]


class Scope:
    """One recall's period, attached to a Limbo as `Limbo.scope`."""

    def __init__(self, period: Period, days: dict[str, date | None]) -> None:
        self.period, self.days = period, days
        self.allowed = {n for n, d in days.items() if period.contains(d)}

    @property
    def mode(self) -> str:
        return self.period.mode

    def in_range(self, node_id: str) -> bool:
        return node_id in self.allowed

    def allows(self, node_id: str) -> bool:
        """May this node be added (compact pack neighbours)? Filter: only inside the range."""
        return self.mode != "filter" or node_id in self.allowed

    def reorder(self, order: list[str], pins: set[str]) -> list[str]:
        if self.mode == "filter":
            return [n for n in order if n in pins or n in self.allowed]
        shift = max(BOOST_PLACES, len(order) // BOOST_SHARE)
        keyed = []
        for i, n in enumerate(order):
            up = n in pins or i < PROTECT_TOP or n in self.allowed
            keyed.append((i - (shift if up else 0), i, n))
        keyed.sort()
        return [n for _, _, n in keyed]

    def memory_count(self, store) -> int:
        kept = set(store.node_ids([NodeKind.MEMORY]))
        return len(self.allowed & kept)

    def install(self, limbos: Iterable) -> list:
        """Attach to the limbos; returns what to give back to `uninstall`."""
        undo = []
        for lim in limbos:
            undo.append((lim, lim.store, getattr(lim, "scope", None)))
            lim.scope = self
            if self.mode == "filter":
                lim.store = ScopedStore(lim.store, self.allowed)
        return undo

    @staticmethod
    def uninstall(undo: list) -> None:
        for lim, store, scope in undo:
            lim.store, lim.scope = store, scope


# --------------------------------------------------------------------------- notes
def is_turkish(text: str) -> bool:
    from archive.nomatch import is_turkish as tr

    return tr(text)


def empty_note(question: str, period: Period, messages_in_range: int) -> str:
    """The text of a recall under `filter` when nothing in the period can be shown."""
    when = period.label()
    if is_turkish(question):
        if messages_in_range == 0:
            return f"Not: Hafızada {when} aralığında kayıtlı mesaj yok; başka tarihlerin mesajları bilerek gösterilmedi."
        return (f"Not: Hafızada {when} aralığında {messages_in_range} mesaj var ama hiçbiri soruyla eşleşmedi; "
                "başka tarihlerin mesajları bilerek gösterilmedi.")
    if messages_in_range == 0:
        return f"Note: the memory has no messages from {when}; messages from other dates are deliberately not shown."
    return (f"Note: the memory has {messages_in_range} messages from {when} but none matched the question; "
            "messages from other dates are deliberately not shown.")
