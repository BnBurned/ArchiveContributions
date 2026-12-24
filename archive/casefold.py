"""Case folding and words for matching (RULES R15), for every script.

fold(s): NFC, map İ/I/ı to i, str.casefold(), strip U+0307 (combining dot). Lossy and
symmetric on purpose: stored text and question are folded alike, so dotted and dotless i
collapse to one letter in every language.

index_text(s) is what the word indexes hold, tokens(s) its words; both serve the stored text
and the question alike. Beyond fold, by script and never by word list: full-width and
half-width forms become the usual ones, digits of every script 0-9, optional vowel signs of
Arabic and Hebrew are left out, combining marks stay inside their word, and a run of a script
written without spaces between words (Chinese, Japanese, Thai, Lao, Khmer, Myanmar; Korean,
whose particles are written onto the word) becomes overlapping pairs of characters.

For any text: tokens(index_text(s)) == tokens(s) and index_text(index_text(s)) == index_text(s).
"""

import re
import sys
import unicodedata

_I_MAP = str.maketrans({"İ": "i", "I": "i", "ı": "i"})
_WORD = re.compile(r"\w+")
_WIDTH = re.compile("[\u3000\uff00-\uffef]+")
# tatweel; Arabic harakat and Quranic marks; Hebrew accents and points
_OPTIONAL = ("\u0640", "\u0610-\u061a", "\u064b-\u065f", "\u0670", "\u06d6-\u06dc", "\u06df-\u06e4",
             "\u06e7\u06e8", "\u06ea-\u06ed", "\u0591-\u05bd", "\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7")
_HANGUL = "\uac00-\ud7a3"
# the letters (and their marks) of scripts that are cut into pairs; no punctuation, no digits
_SPACELESS = ("\u3005-\u3007\u3040-\u30fa\u30fc-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
              "\U00020000-\U0003ffff"                                  # Han, kana
              + _HANGUL +
              "\u0e01-\u0e3a\u0e40-\u0e4e"                             # Thai
              "\u0e81-\u0ecf\u0edc-\u0edf"                             # Lao
              "\u1780-\u17d3\u17d7\u17dc\u17dd"                        # Khmer
              "\u1000-\u103f\u1050-\u108f\uaa60-\uaa7f")               # Myanmar
_HAS_SPACELESS = re.compile(f"[{_SPACELESS}]")


class _Rules:
    """Patterns that need a look through the Unicode tables; made at the first non-ASCII text."""

    def __init__(self) -> None:
        marks: list[list[int]] = []
        self.plain: dict[int, str | None] = {}
        for cp in range(0x300, min(sys.maxunicode, 0x1FFFF) + 1):
            kind = unicodedata.category(chr(cp))
            if kind[0] == "M" and not (0x20D0 <= cp <= 0x20FF or 0xFE00 <= cp <= 0xFE0F):  # (not emoji parts)
                if marks and marks[-1][1] == cp - 1:
                    marks[-1][1] = cp
                else:
                    marks.append([cp, cp])
            elif kind == "Nd":
                self.plain[cp] = str(unicodedata.decimal(chr(cp)))
        optional = re.compile(f"[{''.join(_OPTIONAL)}]")
        self.plain.update((cp, None) for cp in range(0x0591, 0x06EE) if optional.match(chr(cp)))
        mark = "".join(f"{chr(a)}-{chr(b)}" for a, b in marks)
        unit = f"(?![{mark}])[{_SPACELESS}][{mark}]*"
        self.word = re.compile(rf"\w[\w{mark}]*")
        self.unit = re.compile(unit)
        self.run = re.compile(f"(?:{unit})+")


_rules: _Rules | None = None


def _get_rules() -> _Rules:
    global _rules
    if _rules is None:
        _rules = _Rules()
    return _rules


_NO_SPACES = re.compile(f"[{_SPACELESS.replace(_HANGUL, '')}]")


def joined_pair(t: str) -> bool:
    """Whether `t` is a token of a script written with no spaces at all: a piece of a longer
    word or sentence, so one match of it says less than a word does."""
    return not t.isascii() and _NO_SPACES.match(t) is not None


def fold(s: str) -> str:
    if s.isascii():
        return s.lower()
    s = unicodedata.normalize("NFC", s).translate(_I_MAP).casefold()
    return s.replace("\u0307", "")


def _pairs(rules: _Rules, m: re.Match) -> str:
    run = m[0]
    units = rules.unit.findall(run)
    if len(units) > 2:
        run = " ".join(a + b for a, b in zip(units, units[1:]))
    text, start, end = m.string, m.start(), m.end()
    before = " " if start and not text[start - 1].isspace() else ""
    after = " " if end < len(text) and not text[end].isspace() else ""
    return f"{before}{run}{after}"


def spaceless_cut(s: str, n: int) -> str:
    """`s` up to its `n`-th character of a script cut into pairs (all of it if it has fewer)."""
    if s.isascii():
        return s
    for k, m in enumerate(_HAS_SPACELESS.finditer(s), 1):
        if k == n:
            return s[: m.end()]
    return s


def index_text(s: str) -> str:
    """`s` as the word indexes hold it. ASCII, and whatever no rule touches, is fold(s)."""
    if s.isascii():
        return s.lower()
    rules = _get_rules()
    s = fold(s)
    if _WIDTH.search(s):
        s = fold(_WIDTH.sub(lambda m: unicodedata.normalize("NFKC", m[0]), s))
    s = s.translate(rules.plain)
    if _HAS_SPACELESS.search(s):
        s = rules.run.sub(lambda m: _pairs(rules, m), s)
    return s


def tokens(s: str) -> list[str]:
    """Folded words, for full-text matching."""
    if s.isascii():
        return _WORD.findall(s.lower())
    return _get_rules().word.findall(index_text(s))
