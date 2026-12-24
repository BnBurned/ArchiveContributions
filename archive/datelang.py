"""Date expressions in languages other than English (the English rules are in archive/dates.py).

The words come from the Unicode CLDR (archive/date_data.json.gz, written by scripts/gen_date_data.py;
licence in archive/licenses/UNICODE_LICENSE.txt) and are read on first use. A wrong date is worse
than none, so a hit needs all of:
  - the text's language: by its script, then by its function words. An English text is never read
    as another language. A single word ("hier", "jana") needs its language to be known; a phrase of
    several words or a full written date may stand alone;
  - one meaning among the languages that remain (Hindi कल, yesterday and tomorrow, is never read);
  - whole words, or for scripts without spaces none of the neighbours that make another word.
"""

from __future__ import annotations

import calendar
import gzip
import json
import re
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent / "date_data.json.gz"

_SOLO = "[\u0e01-\u0e4f\u0e81-\u0ecf\u1000-\u103f\u1780-\u17d3\u3005\u3007\u3041-\u30ff\u3400-\u9fff\uac00-\ud7af]"
_MARKS = ("\u0300-\u036f\u0591-\u05c7\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed"
          "\u0900-\u0963\u0971-\u0dff\u0f00-\u0fff")
_TOKEN = re.compile(rf"\d+|{_SOLO}|(?:(?!{_SOLO})(?:[^\W\d_]|[{_MARKS}]))+|[^\s'’‘ʼ\-‐\u2011\u200b-\u200f]")
_DROP = re.compile("[\u0591-\u05c7\u0640\u0654\u064b-\u0653\u0655-\u065f\u0670]")
_LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ı": "i"})
_SCRIPTS = (
    ("Latn", 0x41, 0x24F), ("Latn", 0x1E00, 0x1EFF), ("Grek", 0x370, 0x3FF), ("Cyrl", 0x400, 0x52F),
    ("Armn", 0x530, 0x58F), ("Hebr", 0x590, 0x5FF), ("Arab", 0x600, 0x6FF), ("Deva", 0x900, 0x97F),
    ("Beng", 0x980, 0x9FF), ("Guru", 0xA00, 0xA7F), ("Gujr", 0xA80, 0xAFF), ("Orya", 0xB00, 0xB7F),
    ("Taml", 0xB80, 0xBFF), ("Telu", 0xC00, 0xC7F), ("Knda", 0xC80, 0xCFF), ("Mlym", 0xD00, 0xD7F),
    ("Sinh", 0xD80, 0xDFF), ("Thai", 0xE00, 0xE7F), ("Laoo", 0xE80, 0xEFF), ("Mymr", 0x1000, 0x109F),
    ("Geor", 0x10A0, 0x10FF), ("Ethi", 0x1200, 0x137F), ("Khmr", 0x1780, 0x17FF),
    ("Kana", 0x3040, 0x30FF), ("Hani", 0x3005, 0x3007), ("Hani", 0x3400, 0x9FFF), ("Hang", 0xAC00, 0xD7AF),
)  # fmt: skip
_OTHER_SCRIPT = re.compile("[\u0370-\u1cff\u3000-\ud7af]")  # a letter of another script
_EN_MONTHS = frozenset("january february march april may june july august september october november december "
                       "jan feb mar apr jun jul aug sep sept oct nov dec".split())
# Function words that show English; none of them is a common word of another Latin-script language.
_EN_MARKS = frozenset("the and you with this that have what are your they about thanks would from when where how did does".split())
_EN_HINT = re.compile(rf"(?<![A-Za-z])(?:{'|'.join(sorted(_EN_MARKS))})(?![A-Za-z])", re.I)
_PARTICLE = re.compile(r"(?:에는|에도|에서|에|은|는|도|부터|까지|의|이었|였|이|가|요|야|와|과|처럼|만)(?![가-힣])|(?:에|부터|까지)(?=[는도만의])")
_PREFIX = {"Arab": "و", "Hebr": "ושב"}  # "and", "that" written onto the next word
# "2 years and a half", "2 years and 3 months": a quantity that goes on is not the quantity read
_AND = frozenset("and und et y e en och og i и і ve ja dan na và و ו और এবং และ και , ، 、".split())
_HALF = frozenset("halb halbe demi demie medio media meio meia mezzo mezza half halv halvt halva puoli puolitoista pół "
                  "половиной половина половиною buçuk نصف نیم חצי आधा साढ़े অর্ধেক ครึ่ง μισό μισή rưỡi setengah nusu 半 반".split())
_FILLERS = {".", ",", "º", "ª", "er", "e", "th", "،"}
_THAI_ERA = ["พ", ".", "ศ", "."]  # "Buddhist era", written before the year
_ERA_BEFORE = {"年", "년", "和", "成", "正"}  # an era year the templates cannot read: no half date
_LONE = 5  # letters of an ASCII word that may show its language by itself
_NOT_LONE = {"hr", "eu", "sw"}  # their short words are names elsewhere (sutra, bihar, jana)


def fold(s: str) -> str:
    return _DROP.sub("", s.replace("İ", "i").lower()).translate(_LETTERS)


def tokenize(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(text)]


def script_of(word: str) -> str:
    for c in word:
        if c.isalpha():
            o = ord(c)
            for name, lo, hi in _SCRIPTS:
                if lo <= o <= hi:
                    return name
    return ""


class _Data:
    def __init__(self) -> None:
        with gzip.open(DATA, "rb") as f:
            d = json.loads(f.read())
        self.langs: dict[str, str] = d["langs"]  # language -> script
        self.phr, self.mon, self.abbr, self.wday, self.num = d["phr"], d["mon"], d["abbr"], d["wday"], d["num"]
        self.marks = {k: frozenset(v.split()) for k, v in d["marks"].items()}
        self.year_before = {k: frozenset(v.split()) for k, v in d["year_before"].items()}
        self.year_after = {k: tuple(v.split()) for k, v in d["year_after"].items()}
        self.ambiguous = {k: frozenset(v.split()) for k, v in d["ambiguous_months"].items()}
        self.block = {k: (frozenset(a.split()), frozenset(b.split())) for k, (a, b) in d["block"].items()}
        self.index: dict[tuple[str, str], list[str]] = {}
        for key in self.phr:
            a, _, rest = key.partition(" ")
            self.index.setdefault((a, rest.partition(" ")[0]), []).append(key)
        self.fmt: dict[str, list[tuple[str, list]]] = {}  # language -> (kind, [(slot, words after)])
        for lang, patterns in d["fmt"].items():
            out = self.fmt[lang] = []
            for pattern in patterns:
                parts: list[tuple[str, list[str]]] = []
                for t in pattern.split():
                    if t in ("D", "M", "N", "Y"):
                        parts.append((t, []))
                    else:
                        parts[-1][1].append(t)
                for kind, drop in (("dmy", ""), ("md", "Y"), ("my", "D")):
                    v = (kind, [p for p in parts if p[0] != drop])
                    if v not in out:
                        out.append(v)
        self.month_start = {k.partition(" ")[0] for k in (*self.mon, *self.abbr)}
        self.num_start = {k.partition(" ")[0] for k in self.num}
        # the words of "N units ago" phrases: a unit named again after a hit continues the quantity
        self.unit_words = {w for k, v in self.phr.items() if any(c[1:2] in ("<", ">") for _, c in v)
                           for w in k.split(" ") if w != "#"}
        self.phrase_start = {a for a, _ in self.index}
        # a script without spaces gives a token per character
        self.month_len = max(k.count(" ") + 1 for k in (*self.mon, *self.abbr))


@lru_cache(maxsize=1)
def data() -> _Data:
    return _Data()


class _Text:
    """One text's tokens and the languages it may be in."""

    def __init__(self, text: str) -> None:
        self.text = text
        toks = tokenize(text)
        self.tok = [fold(t) for t, _, _ in toks]
        self.span = [(s, e) for _, s, e in toks]
        words = set(self.tok)
        scripts = {script_of(t) for t in words} - {""}
        self.latin_blocked = False
        self.cands: dict[str, set[str]] = {}  # script -> languages its function words show
        self.sure: set[str] = set()  # scripts where more than one word shows them
        english = len(words & _EN_MARKS)
        d = self.d = data()
        for s in scripts:
            # a lone letter ("a", "e") is a word in too many languages to show one
            seen = {w for w in words if len(w) > 1} if s == "Latn" else words
            score = {x: len(seen & m) for x, m in d.marks.items() if d.langs.get(x) == s}
            best = max(score.values(), default=0)
            if s == "Latn" and english and english >= best:
                self.latin_blocked = True
            elif best:
                self.cands[s] = {x for x, n in score.items() if n == best}
                if best > 1:
                    self.sure.add(s)
        self.blocked = self.latin_blocked and scripts == {"Latn"}  # an English text: nothing to read
        if "Kana" in scripts:
            self.cands["Hani"] = self.cands["Kana"] = {"ja"}

    def pick(self, entries, script: str, evident: bool, word: str = ""):
        """The one value of `entries` ([languages, value]) this text allows, else None."""
        if script == "Latn" and self.latin_blocked:
            return None
        known = self.cands.get(script)
        values = set()
        if known:
            values = {v for langs, v in entries if not known.isdisjoint(langs.split())}
        if not values:
            if script == "Latn" and not evident:
                # a long or non-ASCII word of one well-known language shows itself
                if (known and script in self.sure) or not word or (len(word) < _LONE and word.isascii()):
                    return None
                lone = {x for langs, _ in entries for x in langs.split() if x in self.d.marks}
                if not lone - _NOT_LONE:
                    return None
            values = {v for _, v in entries}
        return values.pop() if len(values) == 1 else None

    def number(self, i: int, langs: set[str] | None = None) -> tuple[int, int]:
        """(tokens used, value) of a number at token `i`; value -1 = hundred or more; (0, 0) = none."""
        if i >= len(self.tok):
            return 0, 0
        t = self.tok[i]
        if t.isdigit():
            return 1, int(t)
        if t not in self.d.num_start:
            return 0, 0
        for k in (5, 4, 3, 2, 1):
            if i + k <= len(self.tok):
                for names, value in self.d.num.get(" ".join(self.tok[i : i + k]), ()):
                    if langs is None or not langs.isdisjoint(names.split()):
                        return k, value
        return 0, 0

    def decimal_before(self, start: int) -> bool:
        return re.search(r"\d\s*[.,/:\-–]\s*$", self.text[max(0, start - 6) : start]) is not None

    def whole(self, i: int, j: int, script: str) -> bool:
        """Korean writes particles onto words: the hit starts a word and only a particle follows."""
        if script != "Hang":
            return True
        s, e = self.span[i][0], self.span[j - 1][1]
        if s and "\uac00" <= self.text[s - 1] <= "\ud7af":
            return False
        return not (e < len(self.text) and "\uac00" <= self.text[e] <= "\ud7af") or _PARTICLE.match(self.text, e) is not None


# --------------------------------------------------------------------------- phrases
def _phrase_at(t: _Text, i: int):
    """The longest relative phrase starting at token `i`: (end token, code, count, literal tokens)."""
    d, first = t.d, t.tok[i]
    starts = [first]
    for p in _PREFIX.get(script_of(first), ""):
        if first.startswith(p) and len(first) > 2:
            starts.append(first[1:])
    nk = t.number(i)[0]
    if nk:
        starts.append("#")
    if not nk and d.phrase_start.isdisjoint(starts):
        return None
    best = None
    for a in starts:
        after = i + (nk if a == "#" else 1)
        seconds = [""]
        if after < len(t.tok):
            seconds.append(t.tok[after])
            if t.number(after)[0]:
                seconds.append("#")
        for b in seconds:
            for key in d.index.get((a, b), ()):
                parts = key.split(" ")
                langs = {x for names, _ in d.phr[key] for x in names.split()}
                j, count, ok = i, None, True
                for n, p in enumerate(parts):
                    if p == "#":
                        k, v = t.number(j, langs)
                        if not k or v < 0:
                            ok = False
                            break
                        count, at, j = v, j, j + k
                    elif j < len(t.tok) and (t.tok[j] == p or (n == 0 and p == a)):
                        j += 1
                    else:
                        ok = False
                        break
                if not ok or (best and j <= best[0]):
                    continue
                script = next((s for p in parts if (s := script_of(p))), "")
                word = key if len(parts) == 1 else ""
                code = t.pick(d.phr[key], script, len(parts) > 1, word)
                if code is None or code == "?" or not t.whole(i, j, script):
                    continue
                if count is not None:
                    # "2-3 days ago", "a hundred and five days ago": only the tail of a quantity
                    back = (at - 1, at - 2, at - 3, at - 4) if at and t.tok[at - 1] in _AND else (at - 1, at - 2)
                    if t.decimal_before(t.span[at][0]) or any(t.number(x, langs)[0] for x in back if x >= 0):
                        continue
                if code[1:2] in ("<", ">") and _goes_on(t, j):
                    continue
                if key in d.block and _blocked(t, i, j, key):
                    continue
                best = (j, code, count)
    return best


def _goes_on(t: _Text, j: int) -> bool:
    """The words after token `j` add to the quantity: "and a half", "and 3 months"."""
    for x in range(j, min(j + 3, len(t.tok))):
        w = t.tok[x]
        bare = w[1:] if w[:1] in ("و", "ו") and len(w) > 2 else ""  # "and" written onto the word
        if w in _HALF or bare in _HALF:
            return True
        if w in _AND or bare:
            after = x + 1 if w in _AND else x
            k = t.number(after)[0]
            if k and not t.d.unit_words.isdisjoint(t.tok[after + k : after + k + 2]):
                return True
    return False


def _blocked(t: _Text, i: int, j: int, key: str) -> bool:
    before, after = t.d.block[key]
    if (i and t.tok[i - 1] in before) or (j < len(t.tok) and t.tok[j] in after):
        return True
    s = t.span[i][0]
    # German writes the noun "Morgen" (morning) with a capital
    return key == "morgen" and t.text[s] == "M" and re.search(r"(?:^|[.!?\n])\s*$", t.text[:s]) is None


def _add_months(d: date, n: int) -> date:
    m = d.month - 1 + n
    return date(d.year + m // 12, m % 12 + 1, 1)


def _resolve_code(code: str, count: int | None, d: date):
    """(day, grain, weeks, uncertain, days-ago count) of a phrase's code, or None."""
    unit = code[0]
    if unit in "cW":  # weekday: "c" = in the calendar week before/after, "W" = the latest/next one
        wd, n = int(code[1]), int(code[2:])
        if unit == "c" or n == 0:
            return d - timedelta(days=d.weekday()) + timedelta(weeks=n, days=wd), "day", 0, False, None
        step = (wd - d.weekday()) % 7 or 7 if n > 0 else -((d.weekday() - wd) % 7 or 7)
        return d + timedelta(days=step), "day", 0, False, None
    op = code[1]
    future = False
    if op in "<>":  # "N units ago" / "in N units"
        n = count if code[2:] == "#" else int(code[2:])
        if n is None or n > (99 if unit == "y" else 999):
            return None
        future = op == ">"  # "in 3 days" is often a duration: searched by, never written
        n = n if future else -n
    else:
        n = int(code[1:])
    ago = -n if op == "<" else None
    if unit == "d":
        return d + timedelta(days=n), "day", 0, future, ago
    if unit == "w":
        return d + timedelta(weeks=n), "week", n, future, ago
    if unit == "m":
        return _add_months(d, n), "month", 0, future, ago
    return date(d.year + n, 1, 1), "year", 0, future, ago


# --------------------------------------------------------------------------- written dates
def _months_at(t: _Text, j: int, abbr: bool):
    """(end token, entries, key) for each month name starting at token `j`."""
    if t.tok[j] not in t.d.month_start and t.tok[j][1:] not in t.d.mon:
        return
    for k in range(t.d.month_len, 0, -1):
        if j + k <= len(t.tok):
            key = " ".join(t.tok[j : j + k])
            if k == 1 and key.startswith("ב") and key[1:] in t.d.mon:  # Hebrew "in May"
                key = key[1:]
            if key in t.d.mon:
                yield j + k, t.d.mon[key], key
            elif abbr and key in t.d.abbr:
                yield j + k, t.d.abbr[key], key


def _template_at(t: _Text, i: int, lang: str, kind: str, parts: list):
    cjk = lang in ("zh", "ja", "ko", "yue")
    j, got, name = i, {}, ""
    n = len(t.tok)
    for p, (slot, lits) in enumerate(parts):
        if j >= n:
            return None
        if slot == "Y" and t.tok[j : j + 4] == _THAI_ERA and j + 4 < n:
            j += 4
        v = t.tok[j]
        if slot == "M":
            for end, entries, key in _months_at(t, j, abbr=kind == "dmy" or kind == "md"):
                months = {m for langs, m in entries if lang in langs.split()}
                if len(months) == 1:
                    j, got["M"], name = end, months.pop(), key
                    break
            else:
                return None
        elif not v.isdigit():
            return None
        elif slot == "Y":
            if len(v) != 4:
                return None
            got["Y"] = int(v)
            j += 1
        else:
            if len(v) > 2 or not 1 <= int(v) <= (31 if slot == "D" else 12):
                return None
            got["M" if slot == "N" else "D"] = int(v)
            j += 1
        last = p + 1 == len(parts)
        if cjk:  # 年 月 日 are what makes the numbers a date
            for lit in lits:
                if j < n and (t.tok[j] == lit or (lit == "日" and t.tok[j] in ("号", "號"))):
                    j += 1
                else:
                    return None
        elif not last:
            while j < n and (t.tok[j] in lits or t.tok[j] in _FILLERS):
                j += 1
    return j, got, name


def _date_at(t: _Text, i: int, day: date):
    """The written date starting at token `i`: (end token, day, grain, uncertain) or None."""
    first = t.tok[i]
    if not (first.isdigit() or first in t.d.month_start or first[1:] in t.d.mon):
        return None
    # the languages whose month names stand here; 月 and 월 mark numbered months
    langs: set[str] = set()
    for j in range(i, min(i + 6, len(t.tok))):
        if t.tok[j] in ("月", "월"):
            langs |= {"zh", "ja", "ko", "yue"}
        for _, entries, _ in _months_at(t, j, abbr=True):
            langs.update(x for names, _ in entries for x in names.split())
    if not langs:
        return None
    found: dict[tuple, list] = {}  # (end, kind, year, day) -> [[language, month]]
    names: dict[tuple, str] = {}
    for lang in sorted(langs & t.d.fmt.keys()):
        for kind, parts in t.d.fmt[lang]:
            r = _template_at(t, i, lang, kind, parts)
            if r is None:
                continue
            j, got, name = r
            k = (j, kind, got.get("Y"), got.get("D"))
            found.setdefault(k, []).append([lang, got["M"]])
            names[k] = name
    if not found:
        return None
    for k in sorted(found, key=lambda k: (-k[0], k[1] != "dmy")):
        j, kind, year, dd = k
        entries = found[k]
        script = t.d.langs[entries[0][0]]
        if script == "Latn" and names[k] == "may":
            continue  # English, or a verb
        # a case ending after an apostrophe (Ocak'ta) shows a month as well as a year would
        ending = re.match(r"['’]\w", t.text[t.span[j - 1][1] :]) is not None
        month = t.pick(entries, script, kind != "md" or ending, names[k])
        if month is None or not t.whole(i, j, script):
            continue
        # "31. August" in a list: an English month name needs the other language's words around
        if names[k] in _EN_MONTHS and kind == "md" and not t.cands.get(script):
            continue
        s = t.span[i][0]
        if t.decimal_before(s):
            continue
        if kind == "md" and i and t.tok[i - 1] in _ERA_BEFORE:
            continue
        if year is not None:
            if 2400 <= year <= 2700 and any(lang == "th" for lang, _ in entries):
                year -= 543  # Buddhist era
            if not 1900 <= year <= 2100:
                return None  # no shorter reading of a date from another century
        if kind == "my":
            return j, date(year, month, 1), "month", False
        if kind == "md":
            for y in range(day.year, day.year - 5, -1):
                if dd <= calendar.monthrange(y, month)[1]:
                    return j, date(y, month, dd), "day", True
            continue
        if dd <= calendar.monthrange(year, month)[1]:
            return j, date(year, month, dd), "day", False
    return None


# --------------------------------------------------------------------------- public
def possible(text: str) -> bool:
    """A cheap look: may `text` hold a date of another language? A text in Latin letters only with
    two English function words may not."""
    if not text.isascii() and _OTHER_SCRIPT.search(text):
        return True
    m = _EN_HINT.search(text)
    return m is None or _EN_HINT.search(text, m.end()) is None


def find(text: str, day: date, taken: list[tuple[int, int]]) -> list[tuple]:
    """Hits outside `taken`: (start, end, day, grain, weeks, uncertain, days-ago count)."""
    if not possible(text):
        return []
    t = _Text(text)
    out = []
    i, n = 0, 0 if t.blocked else len(t.tok)
    while i < n:
        s = t.span[i][0]
        if any(a <= s < b for a, b in taken):
            i += 1
            continue
        try:
            r = _date_at(t, i, day)
            if r is not None:
                j, when, grain, unsure = r
                hit = (s, t.span[j - 1][1], when, grain, 0, unsure, None)
            else:
                p = _phrase_at(t, i)
                hit = None
                if p is not None:
                    j, code, count = p
                    v = _resolve_code(code, count, day)
                    if v is not None:
                        hit = (s, t.span[j - 1][1], v[0], v[1], v[2], v[3], v[4])
        except (ValueError, OverflowError):
            hit = None
        if hit is None or any(hit[0] < b and a < hit[1] for a, b in taken):
            i += 1
            continue
        out.append(hit)
        i = j
    return out


def months_and_years(text: str) -> list[tuple[int, int, int | None, int | None]]:
    """Months and years said without a day, for questions: (start, end, month, None) for a bare
    month name, (start, end, None, year) for a year its words show to be one."""
    if not possible(text):
        return []
    t = _Text(text)
    d, out = t.d, []
    for i, w in enumerate(() if t.blocked else t.tok):
        s, e = t.span[i]
        script = script_of(w)
        if w.isdigit():
            if len(w) == 4 and 1900 <= int(w) <= 2100 and not t.decimal_before(s):
                prev = t.tok[i - 1] if i else ""
                nxt = t.tok[i + 1] if i + 1 < len(t.tok) else ""
                for langs in t.cands.values():
                    if (any(prev in d.year_before.get(x, ()) for x in langs)
                            or any(nxt and nxt in d.year_after.get(x, ()) for x in langs)):
                        out.append((s, e, None, int(w)))
                        break
                else:
                    if nxt in ("年", "년") or (t.cands.get("Latn") and re.match(r"['’]\w", text[e:])):
                        out.append((s, e, None, int(w)))
            elif len(w) <= 2 and 1 <= int(w) <= 12 and i + 1 < len(t.tok) and t.tok[i + 1] in ("月", "월"):
                if t.tok[i + 2 : i + 3] != ["前"] and not (i and t.tok[i - 1].isdigit()):
                    out.append((s, t.span[i + 1][1], int(w), None))
            continue
        for j, entries, key in _months_at(t, i, abbr=False):
            # without function words only a non-ASCII name is sure ("April" alone is English)
            if script == "Latn" and (key == "may" or (not t.cands.get("Latn") and key.isascii())):
                continue
            month = t.pick(entries, script, False, key)
            if month is None:
                continue
            if any(key in d.ambiguous.get(x, ()) for x in t.cands.get(script, ())):
                near = t.tok[j : j + 1] + t.tok[max(0, i - 1) : i]
                # or a case ending after an apostrophe (Mart'tan)
                if not any(x.isdigit() and len(x) == 4 for x in near) and not re.match(r"['’]\w", text[t.span[j - 1][1] :]):
                    continue
            out.append((s, t.span[j - 1][1], month, None))
            break
    return out


def mentions(text: str) -> bool:
    """Does `text` (not English) speak of a date: a phrase, a written date, a month or a weekday?"""
    if not possible(text):
        return False
    if find(text, date(2000, 1, 1), []) or months_and_years(text):
        return True
    t = _Text(text)
    for i, w in enumerate(t.tok):
        script = script_of(w)
        if script == "Latn" and not t.cands.get("Latn"):
            continue
        for k in (3, 2, 1):
            key = " ".join(t.tok[i : i + k])
            if i + k <= len(t.tok) and key in t.d.wday and len(key) > 2 and t.pick(t.d.wday[key], script, False) is not None:
                return True
    return False
