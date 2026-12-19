"""Turkish-aware case folding for matching (RULES R15).

fold(s): NFC, map İ/I/ı to i, str.casefold(), strip U+0307 (combining dot).
Lossy and symmetric on purpose: dotted and dotless i collapse to one letter.
"""

import re
import unicodedata

_I_MAP = str.maketrans({"İ": "i", "I": "i", "ı": "i"})
_TOKEN = re.compile(r"\w+", re.UNICODE)


def fold(s: str) -> str:
    s = unicodedata.normalize("NFC", s).translate(_I_MAP).casefold()
    return s.replace("̇", "")


def tokens(s: str) -> list[str]:
    """Folded word tokens, for full-text matching."""
    return _TOKEN.findall(fold(s))
