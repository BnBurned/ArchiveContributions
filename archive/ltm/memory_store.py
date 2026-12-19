"""InMemoryLTM: the reference LongTermStore.

Plain dicts and a brute-force numpy kNN. It defines the behaviour every
store must match (tests/contract/test_ltm_contract.py) and is the fast store
for unit tests. It keeps everything for its lifetime but persists nothing.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

import numpy as np

from archive.casefold import tokens
from archive.contracts import (
    AccessEvent,
    AccessReason,
    Clock,
    Edge,
    Episode,
    Node,
    NodeKind,
    ScoredId,
    Vector,
    utcnow,
)
from archive.errors import DuplicateId, EmbedderMismatch, NotFound
from archive.ltm import textrank

DIRECTIONS = ("out", "in", "both")


def check_vector(vector: Vector, dim: int | None) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float32)
    if v.ndim != 1 or not np.all(np.isfinite(v)):
        raise ValueError("vector must be a finite 1-D array")
    if dim is not None and v.shape[0] != dim:
        raise EmbedderMismatch(f"vector dim {v.shape[0]} != store dim {dim}")
    return v


def check_weight(weight: float) -> None:
    if not 0.0 < weight <= 1.0:
        raise ValueError("edge weight must be in (0, 1]")


def _rank_text(docs: dict[str, str], query_tokens: set[str], k: int) -> list[ScoredId]:
    """Length-normalised tf-idf over folded tokens; only matching docs."""
    counted = {i: Counter(tokens(text)) for i, text in docs.items()}
    n = len(counted)
    df = Counter(t for c in counted.values() for t in query_tokens if t in c)
    hits = []
    for i, c in counted.items():
        length = sum(c.values()) or 1
        s = sum((c[t] / length) * math.log(1 + n / df[t]) for t in query_tokens if t in c)
        if s > 0:
            hits.append(ScoredId(i, s))
    hits.sort(key=lambda h: (-h.score, h.id))
    return hits[:k]


def top_k(ids: Sequence[str], scores: np.ndarray, idx: np.ndarray, k: int) -> list[ScoredId]:
    """The k best of scores[idx], ordered by (-score, id).

    `ids` must be sorted, so index order is id order and ties break by id
    exactly like sorting every hit. Selection is O(n), only the k kept are sorted.
    """
    if k <= 0 or idx.size == 0:
        return []
    s = scores[idx]
    if k < s.size:
        kth = np.partition(s, s.size - k)[s.size - k]
        keep = s >= kth  # every tie of the k-th score survives, then id decides
        idx, s = idx[keep], s[keep]
    order = np.lexsort((idx, -s))[:k]
    return [ScoredId(ids[i], float(v)) for i, v in zip(idx[order], s[order], strict=True)]


def _index_of(ids: list[str], node_id: str) -> int | None:
    n = bisect_left(ids, node_id)
    return n if n < len(ids) and ids[n] == node_id else None


class InMemoryLTM:
    def __init__(
        self,
        embedder_id: str,
        clock: Clock = utcnow,
        *,
        text_rank: str = "tfidf",
        bm25_k1: float = textrank.DEFAULT_K1,
        bm25_b: float = textrank.DEFAULT_B,
    ) -> None:
        textrank.check_text_rank(text_rank, bm25_k1, bm25_b)
        self.text_rank, self.bm25_k1, self.bm25_b = text_rank, bm25_k1, bm25_b
        self.embedder_id = embedder_id
        self._clock = clock
        self._versions: dict[str, list[Node]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._dim: int | None = None
        self._edges: dict[str, Edge] = {}
        self._out: dict[str, set[str]] = defaultdict(set)
        self._in: dict[str, set[str]] = defaultdict(set)
        self._episodes: dict[str, Episode] = {}
        self._access: dict[str, list[AccessEvent]] = defaultdict(list)
        # search indexes, derived from the data above and kept in step with it
        self._matrix: tuple[list[str], np.ndarray, np.ndarray] | None = None
        self._masks: dict[frozenset[NodeKind] | None, np.ndarray] = {}
        self._doc_counts: dict[str, Counter[str]] = {}
        self._doc_len: dict[str, int] = {}
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._kind_counts: Counter[NodeKind] = Counter()
        self._kind_len: Counter[NodeKind] = Counter()  # summed doc lengths per kind (bm25 avgdl)

    # ---------------------------------------------------------------- nodes
    def add_node(self, node: Node, vector: Vector | None = None, index_extra: str = "") -> Node:
        if node.id in self._versions:
            raise DuplicateId(node.id)
        v = None if vector is None else check_vector(vector, self._dim)
        stored = replace(node, version=1, valid_from=self._clock(), valid_to=None)
        self._versions[node.id] = [stored]
        self._kind_counts[NodeKind(stored.kind)] += 1
        self._index_text(stored, index_extra)
        if v is not None:
            self._set_vector(node.id, v)
        return stored

    def _set_vector(self, node_id: str, v: np.ndarray) -> None:
        self._dim = v.shape[0]
        self._vectors[node_id] = v
        self._matrix = None
        self._masks = {}

    def _index_text(self, node: Node, extra: str = "") -> None:
        old = self._doc_counts.get(node.id)
        if old is not None:
            for t in old:
                self._postings[t].discard(node.id)
            self._kind_len[NodeKind(node.kind)] -= self._doc_len[node.id]
        c = Counter(tokens(f"{node.label} {node.label} {extra} {node.text}" if extra else f"{node.label} {node.label} {node.text}"))
        self._doc_counts[node.id] = c
        self._doc_len[node.id] = sum(c.values()) or 1
        self._kind_len[NodeKind(node.kind)] += self._doc_len[node.id]
        for t in c:
            self._postings[t].add(node.id)

    def get_node(self, node_id: str, as_of: datetime | None = None) -> Node | None:
        versions = self._versions.get(node_id)
        if not versions:
            return None
        if as_of is None:
            return versions[-1]
        for n in reversed(versions):
            if n.valid_from <= as_of and (n.valid_to is None or as_of < n.valid_to):
                return n
        return None

    def get_nodes(self, node_ids: Iterable[str]) -> list[Node]:
        return [self._versions[i][-1] for i in node_ids if i in self._versions]

    def update_node(
        self,
        node_id: str,
        *,
        label: str | None = None,
        text: str | None = None,
        attrs: dict[str, Any] | None = None,
        vector: Vector | None = None,
    ) -> Node:
        versions = self._versions.get(node_id)
        if not versions:
            raise NotFound(node_id)
        v = None if vector is None else check_vector(vector, self._dim)
        now = self._clock()
        cur = versions[-1]
        versions[-1] = replace(cur, valid_to=now)
        new = replace(
            cur,
            label=cur.label if label is None else label,
            text=cur.text if text is None else text,
            attrs=cur.attrs if attrs is None else attrs,
            version=cur.version + 1,
            valid_from=now,
            valid_to=None,
        )
        versions.append(new)
        if label is not None or text is not None:
            self._index_text(new)
        if v is not None:
            self._set_vector(node_id, v)
        return new

    def node_history(self, node_id: str) -> list[Node]:
        return list(self._versions.get(node_id, []))

    def node_ids(self, kinds: Iterable[NodeKind] | None = None) -> list[str]:
        ks = None if kinds is None else set(kinds)
        return sorted(i for i, v in self._versions.items() if ks is None or v[-1].kind in ks)

    def count_nodes(self) -> int:
        return len(self._versions)

    # ---------------------------------------------------------------- edges
    def add_edge(self, edge: Edge) -> Edge:
        if edge.id in self._edges:
            raise DuplicateId(edge.id)
        for end in (edge.src, edge.dst):
            if end not in self._versions:
                raise NotFound(end)
        check_weight(edge.weight)
        stored = replace(edge, valid_from=self._clock(), valid_to=None)
        self._edges[edge.id] = stored
        self._out[edge.src].add(edge.id)
        self._in[edge.dst].add(edge.id)
        return stored

    def close_edge(self, edge_id: str) -> None:
        e = self._edges.get(edge_id)
        if e is None:
            raise NotFound(edge_id)
        if e.valid_to is None:
            self._edges[edge_id] = replace(e, valid_to=self._clock())

    def edges_of(self, node_id: str, direction: str = "both") -> list[Edge]:
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}")
        ids: set[str] = set()
        if direction in ("out", "both"):
            ids |= self._out.get(node_id, set())
        if direction in ("in", "both"):
            ids |= self._in.get(node_id, set())
        return [self._edges[i] for i in sorted(ids) if self._edges[i].valid_to is None]

    def degree(self, node_id: str) -> int:
        return len(self.edges_of(node_id, "both"))

    # ------------------------------------------------------ vectors, search
    def get_vector(self, node_id: str) -> Vector | None:
        v = self._vectors.get(node_id)
        return None if v is None else v.copy()  # callers must not reach the stored array

    def knn(
        self,
        vector: Vector,
        k: int,
        kinds: Iterable[NodeKind] | None = None,
        exclude: Iterable[str] = (),
    ) -> list[ScoredId]:
        if k <= 0 or not self._vectors:
            return []
        q = check_vector(vector, self._dim)
        if self._matrix is None:
            ids = sorted(self._vectors)
            kinds_of = np.array([NodeKind(self._versions[i][-1].kind).value for i in ids])
            self._matrix = (ids, np.stack([self._vectors[i] for i in ids]), kinds_of)
        ids, mat, kinds_of = self._matrix
        key = None if kinds is None else frozenset(NodeKind(k) for k in kinds)
        if key not in self._masks:
            mask = np.ones(len(ids), dtype=bool)
            if key is not None:
                mask = np.isin(kinds_of, [k.value for k in key])
            self._masks[key] = mask
        mask = self._masks[key]
        skip = [n for i in set(exclude) if (n := _index_of(ids, i)) is not None]
        if skip:
            mask = mask.copy()
            mask[skip] = False
        return top_k(ids, mat @ q, np.flatnonzero(mask), k)

    def text_search(
        self, query: str, k: int, kinds: Iterable[NodeKind] | None = None
    ) -> list[ScoredId]:
        q = set(tokens(query))
        if k <= 0 or not q:
            return []
        ks = None if kinds is None else {NodeKind(x) for x in kinds}

        def ok(i: str) -> bool:
            return ks is None or self._versions[i][-1].kind in ks

        # Same scoring as _rank_text over every node, but only matching nodes are visited.
        n = len(self._versions) if ks is None else sum(self._kind_counts[x] for x in ks)
        df: Counter[str] = Counter()
        cands: set[str] = set()
        for t in q:
            hit = [i for i in self._postings.get(t, ()) if ok(i)]
            if hit:
                df[t] = len(hit)
                cands.update(hit)
        bm25 = self.text_rank == "bm25"
        if bm25:
            total = sum(self._kind_len.values()) if ks is None else sum(self._kind_len[x] for x in ks)
            avgdl = total / n if n else 1.0
            idf = {t: textrank.idf(n, df[t]) for t in df}
        hits = []
        for i in cands:
            c, length = self._doc_counts[i], self._doc_len[i]
            if bm25:
                s = sum(
                    textrank.term_score(c[t], length, avgdl, idf[t], self.bm25_k1, self.bm25_b)
                    for t in q
                    if t in c
                )
            else:
                s = sum((c[t] / length) * math.log(1 + n / df[t]) for t in q if t in c)
            if s > 0:
                hits.append(ScoredId(i, s))
        hits.sort(key=lambda h: (-h.score, h.id))
        return hits[:k]

    def doc_freq(self, term: str, kinds: Iterable[NodeKind] | None = None) -> tuple[int, int]:
        """(documents containing `term`, documents) among `kinds` (None = all); for PRF idf."""
        ks = None if kinds is None else {NodeKind(x) for x in kinds}
        n = len(self._versions) if ks is None else sum(self._kind_counts[x] for x in ks)
        df = sum(1 for i in self._postings.get(term, ()) if ks is None or self._versions[i][-1].kind in ks)
        return df, n

    # ---------------------------------------------------- episodes, access
    def add_episode(self, episode: Episode) -> Episode:
        if episode.id in self._episodes:
            raise DuplicateId(episode.id)
        stored = episode if episode.occurred_at else replace(episode, occurred_at=self._clock())
        self._episodes[episode.id] = stored
        return stored

    def episodes(
        self,
        task_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> list[Episode]:
        eps = [
            e
            for e in self._episodes.values()
            if (task_id is None or e.task_id == task_id)
            and (since is None or e.occurred_at >= since)
            and (until is None or e.occurred_at < until)
        ]
        eps.sort(key=lambda e: (e.occurred_at, e.id))
        if limit is not None:
            eps = eps[-limit:] if limit > 0 else []
        return eps

    def get_episode(self, episode_id: str) -> Episode | None:
        return self._episodes.get(episode_id)

    def episode_search(self, query: str, k: int) -> list[ScoredId]:
        q = set(tokens(query))
        if k <= 0 or not q:
            return []
        return _rank_text({i: e.content for i, e in self._episodes.items()}, q, k)

    def log_access(
        self, node_ids: Iterable[str], reason: AccessReason, task_id: str | None = None
    ) -> None:
        ids = list(node_ids)
        for i in ids:
            if i not in self._versions:
                raise NotFound(i)
        now = self._clock()
        for i in ids:
            self._access[i].append(AccessEvent(i, now, AccessReason(reason), task_id))

    def access_history(self, node_id: str) -> list[AccessEvent]:
        return list(self._access.get(node_id, []))

    def close(self) -> None:
        return None
