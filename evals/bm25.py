"""Okapi BM25 stores for the paper's baselines. The product ranks words by tf-idf only.

score(d, q) = sum over distinct query terms t in d of
    idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    idf(t)  = ln(1 + (N - df + 0.5) / (df + 0.5))      (never negative)

`dl` is the document length in tokens, `avgdl` and `N` are taken over the nodes the search is
restricted to (kind filter), `df` is the number of those that contain the term.
"""

from __future__ import annotations

import math
from collections import Counter

from archive.casefold import tokens
from archive.contracts import NodeKind, ScoredId
from archive.ltm import InMemoryLTM
from archive.ltm.sqlite_store import SQLiteLTM, _fts_query

K1 = 1.2
B = 0.75


def _rank(q: set[str], docs: dict[str, tuple[Counter[str], int]], df: Counter[str], n: int,
          total: int, k: int, k1: float, b: float) -> list[ScoredId]:
    avgdl = total / n if n else 1.0
    idf = {t: math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in df}
    hits = []
    for i, (c, dl) in docs.items():
        s = sum(
            idf[t] * c[t] * (k1 + 1.0) / (c[t] + k1 * (1.0 - b + b * dl / avgdl))
            for t in q
            if t in c
        )
        if s > 0:
            hits.append(ScoredId(i, s))
    hits.sort(key=lambda h: (-h.score, h.id))
    return hits[:k]


class BM25InMemoryLTM(InMemoryLTM):
    def __init__(self, *args, k1: float = K1, b: float = B, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.k1, self.b = k1, b

    def text_search(self, query, k, kinds=None) -> list[ScoredId]:
        q = set(tokens(query))
        if k <= 0 or not q:
            return []
        ks = None if kinds is None else {NodeKind(x) for x in kinds}
        ids = [i for i, v in self._versions.items() if ks is None or v[-1].kind in ks]
        allowed = set(ids)
        df: Counter[str] = Counter()
        docs = {}
        for t in q:
            hit = [i for i in self._postings.get(t, ()) if i in allowed]
            if hit:
                df[t] = len(hit)
                for i in hit:
                    docs[i] = (self._doc_counts[i], self._doc_len[i])
        total = sum(self._doc_len.get(i, 0) for i in ids)
        return _rank(q, docs, df, len(ids), total, k, self.k1, self.b)


class BM25SQLiteLTM(SQLiteLTM):
    def __init__(self, *args, k1: float = K1, b: float = B, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.k1, self.b = k1, b

    def text_search(self, query, k, kinds=None) -> list[ScoredId]:
        with self._fast():
            key = self._kind_key(kinds)
            q = set(tokens(query))
            match = _fts_query(query)
            if k <= 0 or not q or match is None:
                return []
            kind_of = self._kinds()
            wanted = {i for i, kd in kind_of.items() if key is None or kd in key}
            docs = {}
            for nid, body in self._db.execute("SELECT id, body FROM nodes_fts WHERE nodes_fts MATCH ?", (match,)):
                if nid in wanted:
                    toks = tokens(body)
                    docs[nid] = (Counter(toks), len(toks) or 1)
            n = total = 0
            for nid, body in self._db.execute("SELECT id, body FROM nodes_fts"):
                if nid in wanted:
                    n += 1
                    total += len(tokens(body)) or 1
            df = Counter(t for c, _ in docs.values() for t in q if t in c)
            return _rank(q, docs, df, n, total, k, self.k1, self.b)
