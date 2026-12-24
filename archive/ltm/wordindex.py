"""WordIndex: the RAM inverted index behind SQLiteLTM.text_search (switch `ram_index`).

It returns exactly what the FTS5 path returns. That path picks rows with FTS5 MATCH and counts
terms with archive.casefold.tokens, and the two tokenizers can disagree (combining marks,
private-use and very new characters, a query word made of "_"). Characters are classified by
asking SQLite itself; a term that FTS5 may miss in some stored text is "risky", and a query with
a risky term takes its candidate rows from FTS5 (the counts still come from the index).
"""

from __future__ import annotations

import math
import sqlite3
import sys
import threading
import unicodedata
from array import array
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

from archive.casefold import fold, tokens
from archive.contracts import NodeKind, ScoredId

KIND_VALUES = [k.value for k in NodeKind]
KIND_CODE = {k: i for i, k in enumerate(KIND_VALUES)}
_COMPENSATED = sum([1.0, 1e100, 1.0, -1e100]) == 2.0  # Python 3.12 sum() is compensated
_MAX_PLAIN = 30_000  # FTS5 cuts longer tokens


class _Probe:
    """A scratch FTS5 table with the stores' tokenizer. Nothing stays in it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.db: sqlite3.Connection | None = None
        self.good: set[str] = set()  # characters on which the two tokenizers agree
        self.bad: set[str] = set()

    def _open(self) -> sqlite3.Connection:
        if self.db is None:
            db = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
            db.execute("CREATE VIRTUAL TABLE p USING fts5(body, tokenize = 'unicode61 remove_diacritics 0')")
            db.execute("CREATE VIRTUAL TABLE v USING fts5vocab(p, 'instance')")
            self.db = db
        return self.db

    @contextmanager
    def _holding(self, text: str) -> Iterator[sqlite3.Connection]:
        """The table holding `text`, never committed: no trace of it is left."""
        db = self._open()
        db.execute("BEGIN")
        try:
            db.execute("INSERT INTO p (body) VALUES (?)", (text,))
            yield db
        finally:
            db.execute("ROLLBACK")

    def _tokens(self, text: str) -> int:
        with self._holding(text) as db:
            return db.execute("SELECT count(*) FROM v").fetchone()[0]

    def _agrees(self, ch: str) -> bool:
        if ch == "\x00":
            return False
        if unicodedata.category(ch)[0] == "M":
            return True  # inside a word of casefold.tokens; where FTS5 splits there, a term is a phrase
        word = ch.isalnum()  # what \w matches besides "_"
        inside = self._tokens(f"a{ch}b")
        if ch == "_" or not word:
            return inside == 2 and self._tokens(ch) == 0  # a separator for FTS5
        return inside == 1 and self._tokens(ch) == 1

    def odd_chars(self, text: str) -> bool:
        """Whether `text` has a character on which FTS5 and casefold.tokens differ."""
        chars = set(text)
        if chars <= self.good:
            return False
        with self.lock:
            for ch in chars - self.good - self.bad:
                (self.good if self._agrees(ch) else self.bad).add(ch)
        return not chars.isdisjoint(self.bad)

    def missed(self, body: str, terms) -> list[str]:
        """The terms that MATCH does not find in `body`."""
        with self.lock, self._holding(body) as db:
            return [t for t in terms
                    if not db.execute("SELECT 1 FROM p WHERE p MATCH ?", (f'"{t}"',)).fetchone()]


_PROBE = _Probe()


def _grown(a: np.ndarray, size: int) -> np.ndarray:
    if size <= a.shape[0]:
        return a
    b = np.zeros(size + size // 4 + 64, dtype=a.dtype)
    b[: a.shape[0]] = a
    return b


class WordIndex:
    """term -> int32 pairs (document number, count). Document numbers follow insertion;
    `_rank` keeps their order by id for ties. Documents are added or replaced, never removed:
    removing a node drops the whole index."""

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.doc: dict[str, int] = {}
        self._sorted: list[str] = []
        self._rank = np.zeros(0, dtype=np.int32)
        self._len = np.zeros(0, dtype=np.int32)
        self._kind = np.zeros(0, dtype=np.int8)
        self.post: dict[str, array] = {}
        self.risky: dict[str, set[int]] = {}
        self.kind_n = [0] * len(KIND_VALUES)

    @classmethod
    def build(cls, rows, kind_of: dict[str, str]) -> WordIndex:
        """`rows`: (id, stored index body); only ids in `kind_of` are indexed."""
        index = cls()
        docs = [(nid, body) for nid, body in rows if nid in kind_of]
        docs.sort(key=lambda r: r[0])
        n = len(docs)
        index.ids = [r[0] for r in docs]
        index._sorted = list(index.ids)
        index.doc = {nid: i for i, nid in enumerate(index.ids)}
        index._rank = np.arange(n, dtype=np.int32)
        index._len = np.zeros(n, dtype=np.int32)
        index._kind = np.zeros(n, dtype=np.int8)
        for d, (nid, body) in enumerate(docs):
            index._put(d, KIND_CODE[kind_of[nid]], body)
        return index

    def __len__(self) -> int:
        return len(self.ids)

    def _put(self, d: int, kind: int, body: str) -> None:
        folded = fold(body)
        toks = tokens(body)
        counts = Counter(toks)
        self._len[d] = len(toks) or 1
        self._kind[d] = kind
        self.kind_n[kind] += 1
        post = self.post
        for t, c in counts.items():
            p = post.get(t)
            if p is None:
                post[sys.intern(t)] = array("i", (d, c))
            else:
                p.append(d)
                p.append(c)
        if folded != body or _PROBE.odd_chars(body) or len(body) > _MAX_PLAIN:
            missed = _PROBE.missed(body, counts)
        else:
            missed = [t for t in counts if "_" in t and not t.strip("_")]
        for t in missed:
            self.risky.setdefault(t, set()).add(d)

    def add(self, nid: str, kind: str, body: str) -> None:
        d = len(self.ids)
        pos = bisect_left(self._sorted, nid)
        self._sorted.insert(pos, nid)
        self.ids.append(nid)
        self.doc[nid] = d
        self._rank = _grown(self._rank, d + 1)
        self._len = _grown(self._len, d + 1)
        self._kind = _grown(self._kind, d + 1)
        if pos < d:
            head = self._rank[:d]
            head[head >= pos] += 1
        self._rank[d] = pos
        self._put(d, KIND_CODE[kind], body)

    def replace(self, nid: str, old_body: str, body: str) -> None:
        """New text for an indexed node; nothing of the old text stays."""
        d = self.doc[nid]
        kind = int(self._kind[d])
        self.kind_n[kind] -= 1
        for t in set(tokens(old_body)):
            p = self.post.get(t)
            if p is None:
                continue
            pairs = np.frombuffer(p, dtype=np.int32).reshape(-1, 2)
            left = pairs[pairs[:, 0] != d].tobytes()
            del pairs  # the buffer must be free before the array is replaced
            if left:
                self.post[t] = array("i", left)
            else:
                del self.post[t]
            missed = self.risky.get(t)
            if missed is not None:
                missed.discard(d)
                if not missed:
                    del self.risky[t]
        self._put(d, kind, body)

    def _codes(self, key: frozenset[str] | None) -> list[int]:
        return [i for i, k in enumerate(KIND_VALUES) if key is None or k in key]

    def _pairs(self, term: str, allowed: np.ndarray | None):
        p = self.post.get(term)
        if p is None:
            return None
        pairs = np.frombuffer(p, dtype=np.int32).reshape(-1, 2)
        docs, tf = pairs[:, 0], pairs[:, 1]
        if allowed is not None:
            keep = allowed[docs]
            docs, tf = docs[keep], tf[keep]
        return docs, tf

    def doc_freq(self, term: str, key: frozenset[str] | None) -> tuple[int, int]:
        codes = self._codes(key)
        allowed = None if key is None else np.isin(self._kind[: len(self.ids)], codes)
        got = self._pairs(term, allowed)
        return (0 if got is None else int(got[0].size)), sum(self.kind_n[c] for c in codes)

    def search(
        self, q: set[str], k: int, key: frozenset[str] | None, *, candidates=None,
    ) -> list[ScoredId]:
        """The k best by (-score, id). `candidates()`: ids FTS5 matches, asked for only when the
        query has a risky term."""
        size = len(self.ids)
        codes = self._codes(key)
        n = sum(self.kind_n[c] for c in codes)
        allowed = None if key is None else np.isin(self._kind[:size], codes)
        if candidates is not None and any(t in self.risky for t in q):
            matched = np.zeros(size, dtype=bool)
            doc = self.doc
            matched[[doc[i] for i in candidates() if i in doc]] = True
            allowed = matched if allowed is None else allowed & matched
        total = np.zeros(size)
        lost = np.zeros(size)  # the low part of the compensated sum
        for t in q:  # the same order as the plain path: float sums depend on it
            got = self._pairs(t, allowed)
            if got is None or not got[0].size:
                continue
            docs, tf = got
            tf = tf.astype(np.float64)
            dl = self._len[docs].astype(np.float64)
            df = int(docs.size)
            x = (tf / dl) * math.log(1 + n / df)
            s = total[docs]
            new = s + x
            if _COMPENSATED:
                lost[docs] += np.where(np.abs(s) >= np.abs(x), (s - new) + x, (x - new) + s)
            total[docs] = new
        if _COMPENSATED:
            total += np.where(np.isfinite(lost), lost, 0.0)
        idx = np.flatnonzero(total > 0)
        if not idx.size:
            return []
        s = total[idx]
        if k < s.size:
            kth = np.partition(s, s.size - k)[s.size - k]
            best = s >= kth  # every tie of the k-th score survives, then id decides
            idx, s = idx[best], s[best]
        order = np.lexsort((self._rank[idx], -s))[:k]
        ids = self.ids
        return [ScoredId(ids[i], float(v)) for i, v in zip(idx[order], s[order], strict=True)]
