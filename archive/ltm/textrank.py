"""Okapi BM25 for the stores' `text_search` (opt-in, default off).

score(d, q) = sum over distinct query terms t in d of
    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    idf(t)  = ln(1 + (N - df + 0.5) / (df + 0.5))      (never negative)

`tf` counts the term in the document (label twice + text, as indexed), `dl` is the
document length in tokens, `avgdl` and `N` are taken over the same set of nodes the
search is restricted to (kind filter), `df` is the number of those documents that
contain the term. The default scoring stays the older length-normalised tf-idf.
"""

from __future__ import annotations

import math

TEXT_RANKS = ("tfidf", "bm25")
DEFAULT_K1 = 1.2
DEFAULT_B = 0.75


def check_text_rank(mode: str, k1: float, b: float) -> None:
    if mode not in TEXT_RANKS:
        raise ValueError(f"text_rank must be one of {TEXT_RANKS}, not {mode!r}")
    if k1 < 0 or not 0.0 <= b <= 1.0:
        raise ValueError("bm25 needs k1 >= 0 and 0 <= b <= 1")


def idf(n: int, df: int) -> float:
    return math.log(1.0 + (n - df + 0.5) / (df + 0.5))


def term_score(tf: int, dl: int, avgdl: float, idf_t: float, k1: float, b: float) -> float:
    return idf_t * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avgdl))
