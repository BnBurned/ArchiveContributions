"""InMemoryLTM: the reference LongTermStore.

Plain dicts and a brute-force numpy kNN. It defines the behaviour every
store must match (tests/contract/test_ltm_contract.py) and is the fast store
for unit tests. It keeps everything for its lifetime but persists nothing.
"""

from __future__ import annotations

import math
import threading
import weakref
from bisect import bisect_left
from contextlib import contextmanager
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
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
from archive.shorten import shorten
from archive.errors import DuplicateId, EmbedderMismatch, NotFound

DIRECTIONS = ("out", "in", "both")
SEP = "\x1f"  # SQLiteLTM joins a user name and an id with it: no store accepts it inside an id


def check_id(identifier: str) -> None:
    if SEP in identifier:
        raise ValueError("ids may not contain the character U+001F")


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
    ) -> None:
        self.embedder_id = embedder_id
        self._clock = clock
        self._versions: dict[str, list[Node]] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._dim: int | None = None
        self.length: int | None = None  # search with this many numbers of each vector (None: all)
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
        self._extra: dict[str, str] = {}  # extra index words per node (context_index)
        # vB4.1: one lock, all-or-nothing writes (`tx`), a change counter, a date cache
        self.lock = threading.RLock()
        self._undo: list[Callable[[], None]] | None = None
        self._rev = 0
        self._dates: dict[str, tuple[int, str | None]] = {}
        self.user = ""
        self._packed: dict = {}  # what the packers keep per node (see cached_nodes)
        self._watchers: list[weakref.WeakMethod] = []

    # ------------------------------------------------- transactions (vB4.1)
    @contextmanager
    def tx(self) -> Iterator[None]:
        """All-or-nothing writes. Re-entrant: an inner block that fails is undone alone."""
        with self.lock:
            outer = self._undo is None
            if outer:
                self._undo = []
            mark = len(self._undo)
            try:
                yield
            except BaseException:
                undo = self._undo
                while len(undo) > mark:
                    undo.pop()()
                self._rev += 1
                self._packed.clear()
                raise
            finally:
                if outer:
                    self._undo = None

    @contextmanager
    def op(self, snapshot: bool = False) -> Iterator[None]:
        with self.lock:
            yield

    def _log(self, undo: Callable[[], None]) -> None:
        if self._undo is not None:
            self._undo.append(undo)

    def set_cache(self, *, ram_index: bool, keep: bool, links: bool = True) -> None:
        """As SQLiteLTM.set_cache; this store holds everything in RAM anyway."""

    def warm(self) -> None:
        """As SQLiteLTM.warm."""

    def drop_caches(self) -> None:
        """As SQLiteLTM.drop_caches; there is no copy to free."""

    def content_key(self) -> int:
        return self._rev

    def checkpoint(self) -> bool:
        return True

    def users(self) -> list[str]:
        return [""]

    def dated_text(self, node: Node, compute) -> str:
        hit = self._dates.get(node.id)
        if hit is not None and hit[0] == node.version:
            return node.text if hit[1] is None else hit[1]
        text = compute(node)
        self.set_dated(node, None if text == node.text else text)
        return text

    def set_dated(self, node: Node, text: str | None) -> None:
        self._dates[node.id] = (node.version, text)

    # ---------------------------------------------------------------- nodes
    def add_node(self, node: Node, vector: Vector | None = None, index_extra: str = "") -> Node:
        check_id(node.id)
        if node.id in self._versions:
            raise DuplicateId(node.id)
        v = None if vector is None else check_vector(vector, self._dim)
        with self.lock:
            stored = replace(node, version=1, valid_from=self._clock(), valid_to=None)
            self._versions[node.id] = [stored]
            self._kind_counts[NodeKind(stored.kind)] += 1
            self._index_text(stored, index_extra)
            if v is not None:
                self._set_vector(node.id, v)
            self._rev += 1
            self._log(lambda: self._remove_node(node.id))
            return stored

    def _remove_node(self, node_id: str) -> tuple[list[Node], np.ndarray | None, str] | None:
        """Drop a node from every structure (no edges); returns what is needed to put it back."""
        versions = self._versions.pop(node_id, None)
        if versions is None:
            return None
        cur = versions[-1]
        self._kind_counts[NodeKind(cur.kind)] -= 1
        self._unindex(cur)
        vec = self._vectors.pop(node_id, None)
        extra = self._extra.pop(node_id, "")
        self._matrix = None
        self._masks = {}
        self._dates.pop(node_id, None)
        return versions, vec, extra

    def _restore_node(self, node_id: str, versions: list[Node], vec: np.ndarray | None, extra: str) -> None:
        self._versions[node_id] = versions
        self._kind_counts[NodeKind(versions[-1].kind)] += 1
        self._index_text(versions[-1], extra)
        if vec is not None:
            self._set_vector(node_id, vec)

    def _unindex(self, node: Node) -> None:
        old = self._doc_counts.pop(node.id, None)
        if old is not None:
            for t in old:
                self._postings[t].discard(node.id)
                if not self._postings[t]:
                    del self._postings[t]
            del self._doc_len[node.id]

    def _set_vector(self, node_id: str, v: np.ndarray) -> None:
        self._dim = v.shape[0]
        self._vectors[node_id] = v
        self._matrix = None
        self._masks = {}

    def _index_text(self, node: Node, extra: str = "") -> None:
        self._extra[node.id] = extra
        old = self._doc_counts.get(node.id)
        if old is not None:
            for t in old:
                self._postings[t].discard(node.id)
        c = Counter(tokens(f"{node.label} {node.label} {extra} {node.text}" if extra else f"{node.label} {node.label} {node.text}"))
        self._doc_counts[node.id] = c
        self._doc_len[node.id] = sum(c.values()) or 1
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
        old_vec, old_extra = self._vectors.get(node_id), self._extra.get(node_id, "")
        old_list = list(versions)
        old_dim = self._dim

        def undo() -> None:
            self._versions[node_id] = old_list
            self._index_text(old_list[-1], old_extra)
            if old_vec is not None:
                self._vectors[node_id] = old_vec
            else:
                self._vectors.pop(node_id, None)
            self._dim = old_dim
            self._matrix, self._masks = None, {}

        self._log(undo)
        self._rev += 1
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
        check_id(edge.id)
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
        self._rev += 1
        self._log(lambda: self._drop_edge(edge.id))
        return stored

    def _drop_edge(self, edge_id: str) -> Edge | None:
        e = self._edges.pop(edge_id, None)
        if e is not None:
            self._out[e.src].discard(edge_id)
            self._in[e.dst].discard(edge_id)
        return e

    def close_edge(self, edge_id: str) -> None:
        e = self._edges.get(edge_id)
        if e is None:
            raise NotFound(edge_id)
        if e.valid_to is None:
            self._edges[edge_id] = replace(e, valid_to=self._clock())
            self._rev += 1
            self._log(lambda: self._edges.__setitem__(edge_id, e))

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
    def set_length(self, length: int | None) -> None:
        """Search with the first `length` numbers of the vectors (None: all of them)."""
        if length != self.length:
            self.length, self._matrix, self._masks = length, None, {}

    def fit(self, vectors: np.ndarray) -> np.ndarray:
        """`vectors` of the stored size (one, or one per row) cut to the search length."""
        v = np.asarray(vectors, dtype=np.float32)
        return shorten(v, self.length) if self.length and v.shape[-1] == self._dim > self.length else v

    def stored_vector(self, node_id: str) -> Vector | None:
        v = self._vectors.get(node_id)
        return None if v is None else v.copy()  # callers must not reach the stored array

    def get_vector(self, node_id: str) -> Vector | None:
        """The vector as searches use it (see set_length)."""
        v = self.stored_vector(node_id)
        return None if v is None else self.fit(v)

    def knn(
        self,
        vector: Vector,
        k: int,
        kinds: Iterable[NodeKind] | None = None,
        exclude: Iterable[str] = (),
    ) -> list[ScoredId]:
        if k <= 0 or not self._vectors:
            return []
        short = self.length if self.length and self.length < (self._dim or 0) else None
        q = check_vector(self.fit(vector), short or self._dim)
        if self._matrix is None:
            ids = sorted(self._vectors)
            kinds_of = np.array([NodeKind(self._versions[i][-1].kind).value for i in ids])
            mat = np.stack([self._vectors[i][:short] for i in ids])
            self._matrix = (ids, shorten(mat, short) if short else mat, kinds_of)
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
        hits = []
        for i in cands:
            c, length = self._doc_counts[i], self._doc_len[i]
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
        check_id(episode.id)
        if episode.id in self._episodes:
            raise DuplicateId(episode.id)
        stored = episode if episode.occurred_at else replace(episode, occurred_at=self._clock())
        self._episodes[episode.id] = stored
        self._log(lambda: self._episodes.pop(episode.id, None))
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
            self._log(lambda i=i: self._access[i].pop())

    def access_history(self, node_id: str) -> list[AccessEvent]:
        return list(self._access.get(node_id, []))

    # ----------------------------------------------------- hard operations
    def purge_nodes(self, node_ids: Iterable[str]) -> dict[str, int]:
        """Remove nodes for good: versions, vector, text index, edges, access records, date cache
        and the episodes that mention them. Unknown ids are skipped; counts are returned."""
        with self.lock:
            out = dict.fromkeys(("nodes", "versions", "vectors", "edges", "access", "episodes", "dates"), 0)
            ids = sorted({i for i in node_ids if i in self._versions})
            if not ids:
                return out
            gone = set(ids)
            edges = [e for e in self._edges.values() if e.src in gone or e.dst in gone]
            eps = [e for e in self._episodes.values() if gone & set(e.mentions)]
            saved = {}
            for i in ids:
                acc = self._access.pop(i, [])
                dated = self._dates.get(i)
                item = self._remove_node(i)
                saved[i] = (item, acc, dated)
                out["versions"] += len(item[0]) - 1
                out["vectors"] += item[1] is not None
                out["access"] += len(acc)
                out["dates"] += dated is not None
            for e in edges:
                self._drop_edge(e.id)
            for e in eps:
                self._episodes.pop(e.id, None)
            out.update(nodes=len(ids), edges=len(edges), episodes=len(eps))
            self._rev += 1
            self._forget_copies()

            def undo() -> None:
                for i, (item, acc, dated) in saved.items():
                    self._restore_node(i, *item)
                    if acc:
                        self._access[i] = acc
                    if dated is not None:
                        self._dates[i] = dated
                for e in edges:
                    self._edges[e.id] = e
                    self._out[e.src].add(e.id)
                    self._in[e.dst].add(e.id)
                for e in eps:
                    self._episodes[e.id] = e

            self._log(undo)
            return out

    def purge_user(self) -> dict[str, int]:
        with self.lock:
            out = self.purge_nodes(list(self._versions))
            n = len(self._episodes)
            eps = dict(self._episodes)
            self._episodes.clear()
            self._log(lambda: self._episodes.update(eps))
            out["episodes"] += n
            return out

    def rewrite_node(
        self,
        node_id: str,
        *,
        label: str | None = None,
        text: str | None = None,
        attrs: dict[str, Any] | None = None,
        vector: Vector | None = None,
        index_extra: str = "",
    ) -> Node:
        """Change a node in place without keeping the old text (no old versions, new index
        entries, no date cache entry, no episode that mentions it)."""
        with self.lock:
            versions = self._versions.get(node_id)
            if not versions:
                raise NotFound(node_id)
            v = None if vector is None else check_vector(vector, self._dim)
            cur = versions[-1]
            saved = (list(versions), self._vectors.get(node_id), self._extra.get(node_id, ""),
                     self._dates.get(node_id), self._dim)
            eps = [e for e in self._episodes.values() if node_id in e.mentions]
            new = replace(
                cur,
                label=cur.label if label is None else label,
                text=cur.text if text is None else text,
                attrs=cur.attrs if attrs is None else attrs,
                version=cur.version + 1,
                valid_from=self._clock(),
                valid_to=None,
            )
            self._versions[node_id] = [new]
            self._index_text(new, index_extra)
            if v is not None:
                self._set_vector(node_id, v)
            self._dates.pop(node_id, None)
            for e in eps:
                self._episodes.pop(e.id, None)
            self._rev += 1
            self._forget_copies()

            def undo() -> None:
                self._versions[node_id] = saved[0]
                self._index_text(saved[0][-1], saved[2])
                if saved[1] is not None:
                    self._vectors[node_id] = saved[1]
                else:
                    self._vectors.pop(node_id, None)
                if saved[3] is not None:
                    self._dates[node_id] = saved[3]
                self._dim = saved[4]
                self._matrix, self._masks = None, {}
                for e in eps:
                    self._episodes[e.id] = e

            self._log(undo)
            return new

    def reindex_node(self, node_id: str, vector: Vector, index_extra: str = "") -> None:
        """New vector and text index entry for a node whose own text did not change."""
        with self.lock:
            versions = self._versions.get(node_id)
            if not versions:
                raise NotFound(node_id)
            v = check_vector(vector, self._dim)
            old_vec, old_extra = self._vectors.get(node_id), self._extra.get(node_id, "")
            self._index_text(versions[-1], index_extra)
            self._set_vector(node_id, v)
            self._rev += 1

            def undo() -> None:
                self._index_text(versions[-1], old_extra)
                if old_vec is not None:
                    self._vectors[node_id] = old_vec
                self._matrix, self._masks = None, {}

            self._log(undo)

    def close(self) -> None:
        return None

    # ---------------------------------------------------- packer reads (vB6)
    def cached_nodes(self, node_ids: Iterable[str]) -> tuple[dict, list[Node | None]]:
        """(where the packers keep their work, the current node objects of `node_ids`), see
        SQLiteLTM.cached_nodes."""
        with self.lock:
            return self._packed, [v[-1] if (v := self._versions.get(i)) else None for i in node_ids]

    def on_removal(self, method) -> None:
        """As SQLiteLTM.on_removal."""
        self._watchers.append(weakref.WeakMethod(method))

    def _forget_copies(self) -> None:
        self._packed.clear()
        self._watchers = [w for w in self._watchers if w() is not None]
        for watcher in self._watchers:
            watcher()()
