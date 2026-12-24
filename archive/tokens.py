"""Token counting. Default is a conservative, dependency-free estimate.

CharTokenCounter: ceil(size / chars_per_token), 3.5 characters per token. For ASCII text
`size` is its length. Other scripts take more tokens per character, so their characters
count for more (`_EXTRA`, by Unicode range). Digits beside such a script count too (at most one
for each of its characters), since many tokenizers give each digit a token. The estimate is meant
to err on the high side, so that budgets are kept. A model-exact counter can be injected
anywhere a TokenCounter is accepted.

`size` is never below the length, a text never counts less than a part of it (the packers rely
on both to skip what cannot fit).
"""

import math
import re

# (characters a character of these ranges counts for, beyond itself; the ranges). With 3.5
# characters per token, 2.5 means one token per character. Anything not listed from U+0370 on
# counts as much as a Han character, except general punctuation, arrows, mathematical and
# box-drawing signs (U+2000-U+25FF, U+2800-U+2BFF), which count like ASCII.
_EXTRA = (
    (0.75, ((0x0400, 0x052F), (0x0600, 0x064A), (0x0660, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0x2DE0, 0x2DFF),
            (0xA640, 0xA69F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFC))),  # Cyrillic, Arabic
    (1.0, ((0x0370, 0x03FF), (0x0900, 0x09FF), (0x0E00, 0x0E7F), (0x1F00, 0x1FFF))),  # Greek, Devanagari, Bengali, Thai
    (1.25, ((0x05C8, 0x05FF), (0xFB1D, 0xFB4F))),  # Hebrew
    (1.5, ((0x0530, 0x058F), (0x0B80, 0x0BFF), (0x10A0, 0x10FF), (0x1C90, 0x1CBF), (0x3040, 0x30FF),
           (0x31F0, 0x31FF), (0xFF66, 0xFF9F))),  # Armenian, Tamil, Georgian, kana
    (2.0, ((0x0A00, 0x0B7F), (0x0C00, 0x0DFF), (0xAC00, 0xD7AF))),  # other Indic, Sinhala, Hangul
    (2.5, ((0x0590, 0x05C7), (0x064B, 0x065F))),  # Hebrew points and Arabic vowel signs: a token each
    (3.0, ((0x1200, 0x139F), (0x2D80, 0x2DDF))),  # Ethiopic
)
_PLAIN = ((0x0000, 0x036F), (0x1E00, 0x1EFF), (0x2000, 0x200C), (0x200E, 0x25FF), (0x2800, 0x2BFF),
          (0x2C60, 0x2C7F), (0xA720, 0xA7FF), (0xFB00, 0xFB06), (0xFEFF, 0xFEFF),
          (0x1F000, 0x1FAFF), (0x200D, 0x200D), (0x2600, 0x27BF), (0xFE00, 0xFE0F))  # emoji and symbols: below
_OTHER = 2.5  # Han, CJK punctuation, full-width forms, symbols, joiners, every other script
# Letters with accents and combining accents: now and then in English, frequent in many Latin
# script languages. Those outside Latin-1 and Vietnamese, which English hardly ever uses, count
# for more, and so do emoji. All of these together are free up to one character in 16 of the text, so that
# English with a name or a smiley counts by its length.
_ACCENTED = re.compile("[\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff\u0300-\u036f\u1e00-\u1eff]+")
_RARE_ACCENTED = re.compile("[\u0100-\u024f]+")
_EMOJI = re.compile("[\u200d\u20e3\u2600-\u27bf\ufe00-\ufe0f\U0001f000-\U0001faff]+")
_LOOSE = re.compile("|".join(p.pattern for p in (_ACCENTED, _RARE_ACCENTED, _EMOJI)))
_ACCENT_EXTRA, _RARE_EXTRA, _EMOJI_EXTRA, _FREE_IN = 2.5, 8.0, 6.0, 16

def _char_class(ranges, negate: bool = False) -> str:
    body = "".join(f"\\U{a:08x}-\\U{b:08x}" for a, b in ranges)
    return f"[{'^' if negate else ''}{body}]"


def _patterns():
    listed = [r for _, ranges in _EXTRA for r in ranges]
    out = [(extra, re.compile(_char_class(ranges) + "+")) for extra, ranges in _EXTRA]
    out.append((_OTHER, re.compile(_char_class([*_PLAIN, *listed], negate=True) + "+")))
    return (out[-1], *out[:-1])


_BY_EXTRA = _patterns()  # the class of Han and whatever is not listed first
_WEIGHTED = re.compile(_char_class(_PLAIN, negate=True) + "+")
# every character that can add something; without one, the length is the size (the arrows and
# quotes of English text are not among them)
_ANY = re.compile(_char_class(((0x0000, 0x00BF), (0x00D7, 0x00D7), (0x00F7, 0x00F7), (0x0250, 0x02FF),
                               (0x2000, 0x200C), (0x200E, 0x20E2), (0x20E4, 0x25FF), (0x2800, 0x2BFF),
                               (0x2C60, 0x2C7F), (0xA720, 0xA7FF), (0xFB00, 0xFB06), (0xFEFF, 0xFEFF)), negate=True))


_ASCII = bytes(range(128))
_DIGITS, _DIGIT_EXTRA = b"0123456789", 2.5


def _extra(high: str, length: int, raw: bytes) -> float:
    """What a text of `length` characters and UTF-8 bytes `raw`, whose non-ASCII ones are `high`,
    counts beyond its length."""
    extra = 0.0
    if _LOOSE.search(high):
        loose = (_ACCENT_EXTRA * len("".join(_ACCENTED.findall(high))) + _RARE_EXTRA * len("".join(_RARE_ACCENTED.findall(high)))
                 + _EMOJI_EXTRA * len("".join(_EMOJI.findall(high))))
        extra = max(0.0, loose - length / _FREE_IN)
    runs = _WEIGHTED.findall(high)
    if runs:
        rest = "".join(runs)
        # dates, numbers and date notes beside another script leave no slack to hide in; a digit for
        # each of its characters at most, so that a stray one changes little in an English text
        extra += _DIGIT_EXTRA * min(len(rest), len(raw) - len(raw.translate(None, _DIGITS)))
        left = len(rest)
        for weight, pattern in _BY_EXTRA:
            found = pattern.findall(rest)
            if found:
                n = len("".join(found))
                extra += weight * n
                left -= n
                if not left:
                    break
    return extra


class CharTokenCounter:
    def __init__(self, chars_per_token: float = 3.5) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be > 0")
        self.chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        if text.isascii():
            return math.ceil(len(text) / self.chars_per_token)
        return math.ceil(self.size(text) / self.chars_per_token)

    def size(self, text: str) -> float:
        """What `text` counts in characters: count(text) is this over chars_per_token, rounded up."""
        if text.isascii():
            return len(text)
        # only the non-ASCII characters are looked at, taken out through UTF-8: fast for a long pack
        raw = text.encode("utf-8", "surrogatepass")
        high = raw.translate(None, _ASCII).decode("utf-8", "surrogatepass")
        if _ANY.search(high) is None:  # arrows, quotes, dashes of English text
            return len(text)
        return len(text) + _extra(high, len(text), raw)


DEFAULT_COUNTER = CharTokenCounter()


class TokenizerCounter:
    """Exact token counts from a Hugging Face `tokenizers` file (tokenizer.json).

    count(text) = number of ids `Tokenizer.encode(text, add_special_tokens=False)`
    returns. Needs the optional `tokenizers` package (imported on first use only).
    Results are memoised by text: the packers count the same blocks many times.
    """

    def __init__(self, path: str, cache_size: int = 200_000) -> None:
        from tokenizers import Tokenizer  # optional dependency

        self.path = str(path)
        self._tok = Tokenizer.from_file(self.path)
        self._memo: dict[str, int] = {}
        self._cache_size = cache_size

    def clear_memo(self) -> None:
        self._memo.clear()

    def count(self, text: str) -> int:
        if not text:
            return 0
        n = self._memo.get(text)
        if n is None:
            n = len(self._tok.encode(text, add_special_tokens=False).ids)
            if len(self._memo) >= self._cache_size:
                self._memo.clear()
            self._memo[text] = n
        return n


def make_counter(spec: str):
    """"char" (default estimate) or a path to a tokenizer.json."""
    return DEFAULT_COUNTER if spec in ("", "char") else TokenizerCounter(spec)
