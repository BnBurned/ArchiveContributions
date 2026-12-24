"""Limbo: task-scoped swap memory, preloaded from the long-term graph.

Implements context/ARCHITECTURE.md §2 exactly:
  2.1 queries from STM (task, focused step, open steps)
  2.2 candidate score = w_sim*sim + w_graph*act + w_text*txt + ref
  2.3 seeds (refs, kNN, full text), spreading activation over edges with
      1/sqrt(degree) damping (a fan-effect analogue), embedding expansion
  2.4 first-fit greedy packing into the token budget, pins first
  2.5 preload clears; refocus keeps pins; access is logged
Search text is embedded with the embedder's query mode when it has one (ADR-0017).
Optional rerank (ADR-0017, off by default): a second, stronger embedder re-orders the
whole candidate pool (scored + backfill) by its cosine to the queries before packing.
Deterministic: every set is iterated sorted, ties broken by node id.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta

import numpy as np

from archive import native
from archive.context.render import node_parts, node_relations, one_line, render_node
from archive.contracts import (
    AccessReason,
    Embedder,
    LimboConfig,
    LimboEntry,
    LongTermStore,
    Node,
    NodeKind,
    PreloadReport,
    StepStatus,
    TokenCounter,
)
from archive.dates import annotate as annotate_dates
from archive.embed import embed_queries
from archive.limbo import qexpand, speaker as spk
from archive.limbo.helper import releases_gil
from archive.ltm.memory_store import check_vector
from archive.ltm.sqlite_store import SQLiteLTM, UserStore
from archive.errors import EmbedderMismatch, LockTimeout, NoActiveTask, NotFound
from archive.stm import ShortTermMemory
from archive.tokens import DEFAULT_COUNTER, CharTokenCounter

OPEN = (StepStatus.TODO, StepStatus.DOING, StepStatus.BLOCKED)
MAX_STEP_QUERIES = 5
STEP_WEIGHT = 0.5
SUB_WEIGHT = 0.6  # decompose: weight of a sub-query next to the main query (fused by max)
# Archived TASK nodes are history: reachable through tools, never preloaded,
# seeded or traversed (they link to everything a past task used).
LOADABLE = tuple(k for k in NodeKind if k != NodeKind.TASK)
RELATION_MODES = ("auto", "always", "never")  # LimboConfig.relations (ADR-0013)
MAX_RELATIONS = 4
ID_MODES = ("short", "full")  # LimboConfig.ids (ADR-0014)
LABELLED_EDGES = 16  # a node with more edges gets a relation bound without reading their labels
TURN_ID = re.compile(r"^(?P<sid>.+):(?P<num>\d{5,})(?:#p(?P<part>\d+))?$")  # "<session>:<turn>[#p<part>]"


log = logging.getLogger(__name__)
native_fallbacks = 0  # recalls whose compiled scoring failed and were done in Python


def _native_failed() -> None:
    global native_fallbacks
    native_fallbacks += 1
    log.warning("compiled scoring failed; done in Python", exc_info=True)


def _row_sims(qv: np.ndarray, qw: np.ndarray, mat: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """`np.max(qw * np.maximum(0.0, qv @ v))` for every row v of `mat` named in `rows`, to the
    same bits: a stack of the same products, each row starting on a 16-float boundary as a copy
    of its own would (with one query the BLAS result depends on that)."""
    dim = mat.shape[1]
    if dim % 16:
        block = np.zeros((len(rows), dim + 16 - dim % 16), mat.dtype)
        block[:, :dim] = mat[rows]
        block = block[:, :dim]
    else:
        block = mat[rows]
    return np.max(qw * np.maximum(0.0, np.matmul(qv, block[:, :, None])[:, :, 0]), axis=1)


@dataclass
class _Scores:
    sim: dict[str, float] = field(default_factory=dict)
    txt: dict[str, float] = field(default_factory=dict)
    ref: set[str] = field(default_factory=set)
    act: dict[str, float] = field(default_factory=dict)
    hops: dict[str, int] = field(default_factory=dict)
    reasons: dict[str, list[str]] = field(default_factory=dict)
    top: float = 0.0  # best query similarity among candidates (graph_gate)
    target: str | None = None  # S: the one speaker the query names

    def bump(self, node_id: str, a: float, reason: str, hops: int) -> bool:
        if a <= self.act.get(node_id, 0.0):
            return False
        self.act[node_id] = a
        self.reasons.setdefault(node_id, []).append(reason)
        self.hops.setdefault(node_id, hops)
        return True


class _Current(dict):
    """node id -> the store's node object; `kept` is the store's place for per-node work."""

    kept: dict


class Limbo:
    def __init__(
        self,
        store: LongTermStore,
        embedder: Embedder,
        counter: TokenCounter = DEFAULT_COUNTER,
        config: LimboConfig | None = None,
        *,
        reranker: Embedder | None = None,
        cross_encoder=None,
    ) -> None:
        if store.embedder_id != embedder.embedder_id:
            raise EmbedderMismatch(f"store {store.embedder_id} vs embedder {embedder.embedder_id}")
        self.store = store
        self.embedder = embedder
        self.counter = counter
        self.config = config or LimboConfig()
        # Two-stage mode (ADR-0017): the store keeps the cheap embedder's vectors; the
        # reranker's vectors are computed on first use and kept for the process.
        self.reranker = reranker
        self.cross_encoder = cross_encoder  # archive.rerank.CrossEncoder (config.xr_pool > 0)
        self._rerank_vecs: dict[tuple[str, str], np.ndarray] = {}
        self._qmemo: tuple[tuple[str, ...], np.ndarray] | None = None
        self._spk: dict[str, str] = {}
        self._spk_names: dict[str, tuple[str, ...]] = {}
        self._spk_key = -1
        self._last_sc = _Scores()
        # keyword hits of the current load: (query text, k, hits); scoring and backfill share them
        self._packing = False
        self._text_memo: tuple[str, int, list] | None = None
        # parallel_recall: the memory's helper thread (None: everything in the calling thread) and
        # the keyword seeds found while it embedded the question
        self.helper = None
        self._seed_memo: tuple[str, list] | None = None
        # compiled scoring: (matrix, content key, {query bytes: matrix @ query}) of the current load.
        # The matrix is held weakly: purge and drop_caches must be able to free it.
        self._product_memo: tuple[weakref.ref, tuple, dict[bytes, np.ndarray]] | None = None
        # node id -> least characters its relation list can have (None: no edges), for one content
        self._shortest: tuple[object, dict[str, int | None]] = (None, {})
        self.stale_sim: float | None = None  # replaces config.stale_sim while vectors are shortened
        self.compact_cfg = None  # archive.limbo.compact.CompactConfig: compact pack on (vB3.AIO.2)
        self.scope = None  # archive.datesearch.Scope while a recall is limited to a period (vB4.3)
        self.updates = None  # archive.updates.UpdateIndex: notes on outdated turns (vB4.3 part C)
        watch = getattr(store, "on_removal", None)
        if watch is not None:
            watch(self.forget_shown)
        if self.config.ids not in ID_MODES:
            raise ValueError(f"LimboConfig.ids must be one of {ID_MODES}, not {self.config.ids!r}")
        if self.config.relations not in RELATION_MODES:
            raise ValueError(
                f"LimboConfig.relations must be one of {RELATION_MODES}, "
                f"not {self.config.relations!r}"
            )
        if self.config.order not in ("score", "time"):
            raise ValueError(
                f"LimboConfig.order must be 'score' or 'time', not {self.config.order!r}"
            )
        self.clear()

    # ---------------------------------------------------------- properties
    @property
    def entries(self) -> tuple[LimboEntry, ...]:
        return tuple(self._entries)

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(e.node_id for e in self._entries)

    @property
    def used_tokens(self) -> int:
        return sum(e.tokens for e in self._entries)

    @property
    def task_id(self) -> str | None:
        return self._task_id

    @property
    def pinned(self) -> tuple[str, ...]:
        return tuple(self._pins)

    def render(self) -> str:
        if self._compact is not None:  # compact_pack (archive/limbo/compact.py)
            return self._compact
        return "\n".join(self._blocks[e.node_id] for e in self._entries)

    # ----------------------------------------------------------- lifecycle
    def clear(self) -> None:
        self._entries: list[LimboEntry] = []
        self._blocks: dict[str, str] = {}
        self._compact: str | None = None
        self._pins: list[str] = []
        self.stale_newer: dict[str, str] = {}  # F: stale node id -> its newer near-duplicate
        self._aliases: dict[str, str] = {}  # node id -> "#n" (ADR-0014), per task
        self._by_alias: dict[str, str] = {}
        self._task_id: str | None = None
        self._last_stm: ShortTermMemory | None = None
        self._last_budget = 0

    def drop_memos(self) -> None:
        """Free what is kept between loads and was made from stored text; the last shown block
        stays."""
        self._spk, self._spk_names, self._spk_key = {}, {}, -1
        self._qmemo = None
        self._shortest = (None, {})
        self._seed_memo = None
        self._rerank_vecs.clear()
        self._last_sc = _Scores()
        clear = getattr(self.counter, "clear_memo", None)  # a counter that remembers texts
        if clear is not None:
            clear()

    def forget_shown(self) -> None:
        """Stored text was removed: keep no copy, not even of the last block. Pins and
        references (ids) stay."""
        self.drop_memos()
        self._entries, self._blocks, self._compact = [], {}, None
        self.stale_newer = {}

    def preload(self, stm: ShortTermMemory, budget_tokens: int) -> PreloadReport:
        if stm.task is None:
            raise NoActiveTask("preload needs a task")
        self.clear()
        self._task_id = stm.task.id
        return self._pack(stm, budget_tokens, refocus=False)

    def refocus(self, stm: ShortTermMemory, budget_tokens: int) -> PreloadReport:
        if stm.task is None:
            raise NoActiveTask("refocus needs a task")
        if stm.task.id != self._task_id:  # a task change always clears (R5)
            return self.preload(stm, budget_tokens)
        return self._pack(stm, budget_tokens, refocus=True)

    def pin(self, node_id: str) -> PreloadReport:
        node_id = self.resolve(node_id)
        if self.store.get_node(node_id) is None:
            raise NotFound(node_id)
        if self._last_stm is None:
            raise NoActiveTask("pin needs a preloaded task")
        if node_id not in self._pins:
            self._pins.append(node_id)
        return self._pack(self._last_stm, self._last_budget, refocus=True)

    def resolve(self, ref: str) -> str:
        """Node id for a short reference ("#3" or "3") given in this task, else `ref`."""
        key = ref.strip()
        key = key if key.startswith("#") else f"#{key}"
        return self._by_alias.get(key, ref)

    def _dated_node(self, node: Node) -> Node:
        """`node` with relative dates resolved; stores that remember the result (SQLiteLTM,
        InMemoryLTM) skip the work for a node version they have seen."""
        remember = getattr(self.store, "dated_text", None)
        if remember is None:
            return _dated(node)
        raw = node.attrs.get("at") if node.attrs else None
        if not raw or not node.text:
            return node
        text = remember(node, lambda n: _dated(n).text)
        return node if text == node.text else replace(node, text=text)

    def _current(self, ids: list[str]) -> _Current | None:
        """The store's own node objects of `ids`, read in one batch, as validity tokens for
        _prepared, with the store's place for what is kept; None for a store that cannot say
        (nothing is kept then). Good for one load only."""
        read = getattr(self.store, "cached_nodes", None)
        if read is None:
            return None
        kept, nodes = read(ids)
        current = _Current((i, n) for i, n in zip(ids, nodes, strict=True) if n is not None)
        current.kept = kept
        return current

    def _prepared(self, table: object, nid: str, current: _Current | None, make):
        """`make(node)`, remembered per node in `table`; None if there is no such node. `make`
        may only depend on the node itself and on what `table` names."""
        raw = None if current is None else current.get(nid)
        if raw is None:  # not read in the batch: made anew
            node = self.store.get_node(nid)
            return None if node is None else make(node)
        kept = current.kept.setdefault(table, {})
        hit = kept.get(nid)
        if hit is not None and hit[0] is raw:
            return hit[1]
        node = self.store.get_node(nid)
        if node is None:
            return None
        made = make(node)
        kept[nid] = (raw, made)
        return made

    def _skip_unfit(self, table: object, order: list[str], pos: int, current: _Current,
                    text_at: int, extra: int, room: int) -> int:
        """The first index from `pos` of `order` that needs a look: its text (field `text_at` of
        what `_prepared` keeps, plus `extra` characters) fits `room` tokens of the char counter,
        or nothing valid is kept for it. The ones before it would only be rejected."""
        kept = current.kept.get(table, {})
        per_token, ceil = self.counter.chars_per_token, math.ceil
        for j in range(pos, len(order)):
            nid = order[j]
            raw, hit = current.get(nid), kept.get(nid)
            if raw is None or hit is None or hit[0] is not raw:
                return j
            text = hit[1][text_at]
            if text is None or ceil((len(text) + extra) / per_token) <= room:
                return j
        return len(order)

    def _relation_memo(self) -> dict | None:
        """Where `_shortest_relations` keeps its answers; None when the store cannot say
        whether its content changed (a write transaction has not counted its changes yet)."""
        key = getattr(self.store, "content_key", None)
        core = getattr(self.store, "core", None)
        if key is None or core is None or core.wdepth:
            return None
        now = key()
        if self._shortest[0] != now:
            self._shortest = (now, {})
        return self._shortest[1]

    def _shortest_relations(self, nid: str, memo: dict) -> int | None:
        """Least characters of the list that `render_node` writes after "relations: ", whatever
        nodes are preferred; None for a node without edges (it gets no line)."""
        if nid in memo:
            return memo[nid]
        edges = self.store.edges_of(nid, "both")
        least = None
        if edges:
            # "rel → label" and "← rel label" are the label and the relation plus three
            parts = [len(e.relation) + 3 for e in edges]
            if len(edges) <= LABELLED_EDGES:
                others = [e.dst if e.src == nid else e.src for e in edges]
                labels = {n.id: n.label for n in self.store.get_nodes(set(others))}
                parts = [p + len(one_line(labels.get(o, o))) for p, o in zip(parts, others, strict=True)]
            taken = min(len(parts), MAX_RELATIONS)
            least = sum(sorted(parts)[:taken]) + 2 * (taken - 1)
        memo[nid] = least
        return least

    def _plain_parts(self, node: Node) -> tuple[Node, str, str]:
        """(node as it is rendered, text before its reference, text after it)."""
        if self.config.resolve_dates:
            node = self._dated_node(node)
        return (node, *node_parts(node))

    def _ref(self, node_id: str) -> str | None:
        """Header reference: the node's short alias (existing or next free), or
        None for full ids. A new alias is committed only when the node is packed."""
        if self.config.ids != "short":
            return None
        return self._aliases.get(node_id) or f"#{len(self._aliases) + 1}"

    def unpin(self, node_id: str) -> None:
        if node_id in self._pins:
            self._pins.remove(node_id)

    # ------------------------------------------------------------- scoring
    def _queries(self, stm: ShortTermMemory) -> list[tuple[str, str, float]]:
        task = stm.task
        out = [("task", f"{task.title}\n{task.instruction}".strip(), 1.0)]
        focus = stm.focused()
        if focus is not None:
            out.append(("focus", focus.text, self.config.focus_boost))
        others = [s for s in stm.open_steps() if focus is None or s.id != focus.id]
        out.extend(("step", s.text, STEP_WEIGHT) for s in others[:MAX_STEP_QUERIES])
        return out

    def _query_vectors(self, texts: list[str], meanwhile=None) -> np.ndarray:
        """Query vectors, embedded once per distinct query set: scoring and backfill
        of one load search with the same texts. `meanwhile`: store work that does not need the
        vectors, done in this thread while the helper thread embeds."""
        key = tuple(texts)
        if self._qmemo is None or self._qmemo[0] != key:
            job = None
            if meanwhile is not None and self.helper is not None and releases_gil(self.embedder):
                job = self.helper.submit(embed_queries, self.embedder, texts)
            if job is None:
                vectors = embed_queries(self.embedder, texts)
            else:
                try:
                    meanwhile()
                except Exception:  # it only works ahead: the same work runs again and reports
                    log.debug("work ahead of the question vector failed", exc_info=True)
                finally:
                    job.wait()  # no thread runs on after this call
                vectors = job.result()
            self._qmemo = (key, vectors)
        fit = getattr(self.store, "fit", None)  # the store may search with shorter vectors
        return self._qmemo[1] if fit is None else fit(self._qmemo[1])

    def _ahead(self, stm: ShortTermMemory, queries: list):
        """The work of `_score` that needs no question vector, or None when it cannot be done
        ahead: that takes a SQLite store whose state this thread holds still (a snapshot)."""
        core = getattr(self.store, "core", None)
        if self.helper is None or not self._packing or core is None:
            return None
        if not core.snapshot or core.owner != threading.get_ident():
            return None

        def work() -> None:
            c = self.config
            with self.store.op():
                if c.speaker_bonus or c.speaker_penalty:
                    self._speakers()
                where = self._native_store()
                if where is not None:
                    where[0].scoring_view(LOADABLE)  # vectors and row kinds
                if c.use_text:
                    text = self._seed_text(stm, queries)
                    self._seed_memo = (text, self._seed_hits(text))

        return work

    def _seed_text(self, stm: ShortTermMemory, queries: list) -> str:
        focus = stm.focused()
        return queries[0][1] + (f" {focus.text}" if focus is not None else "")

    def _seeds(self, text: str) -> list:
        """`_seed_hits(text)`, or what was found ahead of the question vector."""
        memo, self._seed_memo = self._seed_memo, None
        return memo[1] if memo is not None and memo[0] == text else self._seed_hits(text)

    def _refs(self, stm: ShortTermMemory) -> list[str]:
        ids = list(stm.task.refs)
        for s in stm.open_steps():
            ids.extend(s.refs)
        return sorted({i for i in ids if self._loadable(i)})

    def _loadable(self, node_id: str) -> bool:
        if node_id not in self._kinds:
            node = self.store.get_node(node_id)
            self._kinds[node_id] = node is not None and node.kind != NodeKind.TASK
        return self._kinds[node_id]

    def _vector(self, cache: dict[str, np.ndarray | None], node_id: str) -> np.ndarray | None:
        if node_id not in cache:
            cache[node_id] = self.store.get_vector(node_id)
        return cache[node_id]

    def _sim(self, sc: _Scores, qv: np.ndarray, qw: np.ndarray, cache: dict, ids) -> None:
        for nid in ids:
            if nid in sc.sim:
                continue
            v = self._vector(cache, nid)
            sc.sim[nid] = 0.0 if v is None else float(np.max(qw * np.maximum(0.0, qv @ v)))

    def _total(self, sc: _Scores, nid: str) -> float:
        c = self.config
        act = sc.act.get(nid, 0.0)
        if c.graph_gate > 0 and sc.top > 0 and sc.hops.get(nid, 0) > 0:
            act *= min(1.0, sc.sim.get(nid, 0.0) / (c.graph_gate * sc.top))
        total = (
            c.w_sim * sc.sim.get(nid, 0.0)
            + c.w_graph * act
            + c.w_text * sc.txt.get(nid, 0.0)
            + (1.0 if nid in sc.ref else 0.0)
        )
        if sc.target is not None:  # S: speaker prior
            who = self._spk.get(nid)
            if who == sc.target:
                total += c.speaker_bonus
            elif who is not None:
                total -= c.speaker_penalty
        return total

    def _speakers(self) -> dict[str, tuple[str, ...]]:
        """Speaker names of the store (id -> speaker kept in self._spk); cached per store size."""
        key = getattr(self.store, "content_key", self.store.count_nodes)()
        n = key
        if self._spk_key != n:
            ids = self.store.node_ids([NodeKind.MEMORY])
            self._spk = spk.collect(self.store.get_nodes(ids))
            distinct = set(self._spk.values())
            self._spk_names = spk.names(distinct) if 2 <= len(distinct) <= spk.MAX_SPEAKERS else {}
            self._spk_key = n
        return self._spk_names

    def _target_speaker(self, stm: ShortTermMemory) -> str | None:
        names = self._speakers()
        return spk.mentioned(stm.task.title, names) if names else None

    def _seed_k(self, budget: int | None) -> int:
        c = self.config
        if c.seed_tokens > 0 and budget is not None:
            return max(c.seed_k, int(budget) // c.seed_tokens)
        return c.seed_k

    def _seed_hits(self, text: str) -> list:
        """Keyword seeds of the main query. During a load that will backfill, the longer
        backfill ranking is fetched at once (its prefix is the seed ranking)."""
        c = self.config
        k = c.text_seed_k
        backfills = self.reranker is not None or c.relevance_floor <= 0
        if not (self._packing and backfills and c.backfill_k > k > 0):
            return self.store.text_search(text, k, kinds=LOADABLE)
        hits = self.store.text_search(text, c.backfill_k, kinds=LOADABLE)
        self._text_memo = (text, c.backfill_k, hits)
        return hits[:k]

    def _score(self, stm: ShortTermMemory, budget: int | None = None) -> _Scores:
        c = self.config
        sc = _Scores()
        self._kinds: dict[str, bool] = {}
        queries = self._queries(stm)
        subs = [("sub", t, SUB_WEIGHT) for t in qexpand.sub_queries(queries[0][1])] if c.decompose else []
        queries = queries + subs
        qv = self._query_vectors([q[1] for q in queries], self._ahead(stm, queries))
        qw = np.array([q[2] for q in queries], dtype=np.float32)
        cache: dict[str, np.ndarray | None] = {}
        if c.speaker_bonus or c.speaker_penalty:
            sc.target = self._target_speaker(stm)

        # 2.3.1 seeds
        for nid in self._refs(stm):
            sc.ref.add(nid)
            sc.bump(nid, 1.0, "ref", 0)
        for (name, _, w), q in zip(queries, qv, strict=True):
            for hit in self.store.knn(q, self._seed_k(budget), kinds=LOADABLE):
                sc.bump(hit.id, w * max(0.0, hit.score), f"knn:{name}", 0)
        if c.use_text:
            focus = stm.focused()
            hits = self._seeds(self._seed_text(stm, queries))
            if hits and hits[0].score > 0:
                top = hits[0].score
                for hit in hits:
                    sc.txt[hit.id] = hit.score / top
                    sc.bump(hit.id, sc.txt[hit.id], "text", 0)
            for _, st, w in subs:  # B: sub-query text seeds, max-fused
                sh = self.store.text_search(st, c.text_seed_k, kinds=LOADABLE)
                if sh and sh[0].score > 0:
                    for hit in sh:
                        v = w * hit.score / sh[0].score
                        if v > sc.txt.get(hit.id, 0.0):
                            sc.txt[hit.id] = v
                        sc.bump(hit.id, v, "text:sub", 0)
            if c.prf_weight > 0:
                self._prf(sc, queries[0][1] + (f" {focus.text}" if focus is not None else ""))

        # 2.3.2 spreading activation over edges
        if c.use_graph:
            frontier = sorted(sc.act)
            for h in range(1, c.max_hops + 1):
                changed: set[str] = set()
                for u in frontier:
                    damp = c.hop_decay / math.sqrt(max(1, self.store.degree(u)))
                    for e in self.store.edges_of(u, "both"):
                        x = e.dst if e.src == u else e.src
                        if not self._loadable(x):
                            continue
                        if sc.bump(x, sc.act[u] * e.weight * damp, f"edge:{e.relation}:{u}", h):
                            changed.add(x)
                frontier = sorted(changed)
                if not frontier:
                    break

        # 2.3.3 embedding expansion around the current best nodes
        self._sim(sc, qv, qw, cache, sorted(sc.act))
        sc.top = max(sc.sim.values(), default=0.0)
        if c.use_expand:
            ranked = sorted(sc.act, key=lambda n: (-self._total(sc, n), n))
            for u in ranked[: c.expand_top]:
                vu = self._vector(cache, u)
                if vu is None:
                    continue
                base = max(sc.act.get(u, 0.0), sc.sim.get(u, 0.0))
                for hit in self.store.knn(vu, c.expand_k, kinds=LOADABLE, exclude=[u]):
                    if hit.score > 0:
                        hops = sc.hops.get(u, 0) + 1
                        sc.bump(hit.id, base * hit.score * c.expand_decay, f"near:{u}", hops)
            self._sim(sc, qv, qw, cache, sorted(sc.act))
            sc.top = max(sc.sim.values(), default=0.0)
        return sc

    def _prf(self, sc: _Scores, query: str) -> None:
        """B: pseudo-relevance feedback. High-idf terms of the best seeds (not in the
        query) drive one extra text search; its hits join the seeds with `prf_weight`."""
        c = self.config
        top = sorted(sc.act, key=lambda n: (-sc.act[n], n))[: c.prf_docs]
        nodes = [self.store.get_node(n) for n in top]
        docs = [f"{n.label} {n.text}" for n in nodes if n is not None]
        df_fn = getattr(self.store, "doc_freq", None)
        df = (lambda t: df_fn(t, LOADABLE)) if df_fn else None
        terms = qexpand.prf_terms(docs, query, df, c.prf_terms)
        if not terms:
            return
        hits = self.store.text_search(" ".join(terms), c.text_seed_k, kinds=LOADABLE)
        if hits and hits[0].score > 0:
            for hit in hits:
                v = c.prf_weight * hit.score / hits[0].score
                if v > sc.txt.get(hit.id, 0.0):
                    sc.txt[hit.id] = v
                sc.bump(hit.id, v, "text:prf", 0)

    def candidates(self, stm: ShortTermMemory, budget: int | None = None) -> list[LimboEntry]:
        """All scored candidates, best first, before min_score and packing.
        `tokens` is 0 here: blocks are rendered only when packed. `budget` only
        matters when `seed_tokens` > 0 (v2)."""
        if stm.task is None:
            raise NoActiveTask("candidates needs a task")
        self._product_memo = None
        out = self._native_candidates(stm, budget)
        if out is None:
            sc = self._score(stm, budget)
            self._last_sc = sc  # only the Python path keeps the parts of the score
            out = [
                LimboEntry(n, self._total(sc, n), 0, tuple(sc.reasons.get(n, ())), sc.hops.get(n, 0))
                for n in sc.act
            ]
            out.sort(key=lambda e: (-e.score, e.node_id))
        if self.reranker is not None:
            out = self._rerank(stm, out)
        return out

    # ------------------------------------------------- compiled scoring
    def _native_store(self) -> tuple[SQLiteLTM, str] | None:
        """(SQLite view, user prefix of its ids) when scoring can run in archive._native. A
        subclass of this class or of a store, a wrapped store (date search) and InMemoryLTM stay
        on the Python path."""
        if native.lib is None or type(self) is not Limbo:
            return None
        store = self.store
        if type(store) is SQLiteLTM:
            return store, ""
        if type(store) is UserStore and type(store._r) is SQLiteLTM:
            return store._r, store._pre
        return None

    def _native_candidates(self, stm: ShortTermMemory, budget: int | None) -> list[LimboEntry] | None:
        """`_score` and `_total` of every candidate, best first; None: do it in Python."""
        where = self._native_store()
        # pseudo-relevance feedback reads the scores halfway: Python only
        if where is None or self.config.prf_weight > 0 or self.config.expand_top < 0:
            return None
        queries = self._queries(stm)  # embedded before the lock: its errors are the embedder's
        subs = []
        if self.config.decompose:
            subs = [("sub", t, SUB_WEIGHT) for t in qexpand.sub_queries(queries[0][1])]
        queries = queries + subs
        qv = self._query_vectors([q[1] for q in queries], self._ahead(stm, queries))
        try:
            with where[0].op():  # caches in step with the file, unchanged until done
                return self._native_score(stm, budget, queries, subs, qv, *where)
        except LockTimeout:  # not the compiled part: Python would only wait again
            raise
        except Exception:
            _native_failed()
            return None

    def _product(self, raw: SQLiteLTM, mat: np.ndarray, q: np.ndarray) -> np.ndarray:
        """mat @ q, once per query and load: backfill searches with the seed queries again."""
        if not self._packing:
            return mat @ q
        memo, content = self._product_memo, raw.content_key()
        if memo is None or memo[0]() is not mat or memo[1] != content:
            memo = self._product_memo = (weakref.ref(mat), content, {})
        key = q.tobytes()
        if key not in memo[2]:
            memo[2][key] = mat @ q
        return memo[2][key]

    def _native_score(
        self, stm: ShortTermMemory, budget: int | None, queries: list, subs: list, qv: np.ndarray,
        raw: SQLiteLTM, prefix: str,
    ) -> list[LimboEntry]:  # fmt: skip
        c = self.config
        self._kinds = {}
        qw = np.array([q[2] for q in queries], dtype=np.float32)
        target = self._target_speaker(stm) if c.speaker_bonus or c.speaker_penalty else None
        ids, mat, mask = raw.scoring_view(LOADABLE)
        mask = mask.view(np.uint8)
        scorer = native.lib.Scorer(
            raw._adj, raw._kinds(), ids, raw.edges_of, len(prefix.encode()),
            (c.w_sim, c.w_graph, c.w_text, c.graph_gate, c.speaker_bonus, c.speaker_penalty),
            target, self._spk,
        )  # fmt: skip

        scorer.refs([prefix + i for i in self._refs(stm)])
        k = self._seed_k(budget)
        if k > 0 and ids:
            for (name, _, w), q in zip(queries, qv, strict=True):
                q = check_vector(q, mat.shape[1])
                scorer.knn(self._product(raw, mat, q), mask, k, w, f"knn:{name}")
        if c.use_text:
            hits = self._seeds(self._seed_text(stm, queries))
            if hits and hits[0].score > 0:
                top = hits[0].score
                scorer.text_seeds([prefix + h.id for h in hits], [h.score / top for h in hits], "text", False)
            for _, st, w in subs:
                sh = self.store.text_search(st, c.text_seed_k, kinds=LOADABLE)
                if sh and sh[0].score > 0:
                    values = [w * h.score / sh[0].score for h in sh]
                    scorer.text_seeds([prefix + h.id for h in sh], values, "text:sub", True)
        if c.use_graph:
            scorer.spread(c.max_hops, c.hop_decay)

        def similarities() -> None:
            rows = np.frombuffer(scorer.sim_rows(), dtype=np.int64)
            scorer.set_sims(_row_sims(qv, qw, mat, rows) if len(rows) else None)

        similarities()
        if c.use_expand:
            for u, row in scorer.expansion(c.expand_top):
                if c.expand_k > 0:
                    scorer.expand(u, row, mat @ mat[row].copy(), mask, c.expand_k, c.expand_decay)
            similarities()
        return [LimboEntry(n, total, 0, reasons, hops) for n, total, reasons, hops in scorer.candidates()]

    def _native_backfill(
        self, stm: ShortTermMemory, exclude: set[str], queries: list, qv: np.ndarray,
        raw: SQLiteLTM, prefix: str,
    ) -> list[str]:  # fmt: skip
        k = self.config.backfill_k
        with raw.op():
            ids, mat, mask = raw.scoring_view(LOADABLE)
            scores = [self._product(raw, mat, check_vector(q, mat.shape[1])) for q in qv] if ids else []
            hits = self._backfill_text(stm, queries[0][1], k)
            return native.lib.backfill(
                ids, len(prefix.encode()), scores, mask.view(np.uint8) if ids else None,
                [h.id for h in hits], list(exclude), k,
            )  # fmt: skip

    def _backfill_text(self, stm: ShortTermMemory, task_text: str, k: int) -> list:
        focus = stm.focused()
        text = task_text + (f" {focus.text}" if focus is not None else "")
        memo = self._text_memo
        if memo is not None and memo[0] == text and memo[1] >= k:
            return memo[2][: max(k, 0)]
        return self.store.text_search(text, k, kinds=LOADABLE)

    def _rerank(self, stm: ShortTermMemory, base: list[LimboEntry]) -> list[LimboEntry]:
        """Two-stage mode: the pool is every scored candidate plus the first backfill
        batch; its score becomes the reranker's max weighted cosine to the queries."""
        have = {e.node_id for e in base}
        nodes = self.store.get_nodes([e.node_id for e in base] + self._backfill(stm, have))
        if not nodes:
            return base
        queries = self._queries(stm)
        qv = embed_queries(self.reranker, [q[1] for q in queries])
        qw = np.array([q[2] for q in queries], dtype=np.float32)
        keys = [(n.id, n.embed_text()) for n in nodes]
        todo = [k for k in keys if k not in self._rerank_vecs]
        if todo:
            vecs = self.reranker.embed([k[1] for k in todo])
            self._rerank_vecs.update(zip(todo, vecs, strict=True))
        nv = np.stack([self._rerank_vecs[k] for k in keys])
        sims = np.max(qw[:, None] * np.maximum(0.0, qv @ nv.T), axis=0)
        info = {e.node_id: e for e in base}
        out = [
            LimboEntry(n.id, float(sim), 0,
                       info[n.id].reasons if n.id in info else ("backfill",),
                       info[n.id].hops if n.id in info else 0)
            for n, sim in zip(nodes, sims, strict=True)
        ]  # fmt: skip
        out.sort(key=lambda e: (-e.score, e.node_id))
        return out

    def _backfill(self, stm: ShortTermMemory, exclude: set[str]) -> list[str]:
        """v2: hybrid-search ranking used only to fill budget left after the
        scored candidates (ADR-0011). Lets the loaded amount grow with the window."""
        k = self.config.backfill_k
        queries = self._queries(stm)
        qv = self._query_vectors([q[1] for q in queries])
        where = self._native_store()
        if where is not None and k > 0:
            try:
                return self._native_backfill(stm, exclude, queries, qv, *where)
            except LockTimeout:
                raise
            except Exception:
                _native_failed()
        lists = [self.store.knn(q, k, kinds=LOADABLE) for q in qv]
        lists.append(self._backfill_text(stm, queries[0][1], k))
        scores: dict[str, float] = {}
        for ranking in lists:
            for rank, hit in enumerate(ranking, 1):
                scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (60 + rank)
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        return [i for i in ranked if i not in exclude][:k]

    def _stale(self, entries: list, blocks: dict, nodes: dict, used: int, budget: int) -> int:
        """Phase 2 (F): reorder (and optionally mark) older near-duplicates. In place."""
        if self.config.stale_mode not in ("order", "mark"):
            raise ValueError(f"stale_mode must be off, order or mark, not {self.config.stale_mode!r}")
        ids = [e.node_id for e in entries if nodes[e.node_id].attrs.get("at")]
        vecs = {i: self.store.get_vector(i) for i in ids}
        ids = [i for i in ids if vecs[i] is not None]
        if len(ids) < 2:
            return used
        m = np.stack([vecs[i] for i in ids])
        m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        sim = m @ m.T
        at = {i: str(nodes[i].attrs["at"]) for i in ids}
        newer: dict[str, str] = {}  # stale id -> its newest near-duplicate
        floor = self.stale_sim or self.config.stale_sim
        for a in range(len(ids)):
            for b in range(len(ids)):
                if a != b and sim[a, b] >= floor and at[ids[a]] < at[ids[b]]:
                    cur = newer.get(ids[a])
                    if cur is None or at[ids[b]] > at[cur]:
                        newer[ids[a]] = ids[b]
        self.stale_newer = newer
        if not newer:
            return used
        pos = {e.node_id: float(k) for k, e in enumerate(entries)}
        key = {i: (max(pos[i], pos[newer[i]]) + 0.5 if i in newer else pos[i]) for i in pos}
        entries.sort(key=lambda e: key[e.node_id])
        if self.config.stale_mode == "mark":
            for k, e in enumerate(list(entries)):
                n = newer.get(e.node_id)
                if n is None:
                    continue
                tag = self._aliases.get(n) or n
                block = blocks[e.node_id] + f"\n  (older; newer version: {tag})"
                tokens = self.counter.count(block + "\n")
                if used - e.tokens + tokens > budget:
                    continue
                used += tokens - e.tokens
                blocks[e.node_id] = block
                entries[k] = replace(e, tokens=tokens)
        return used

    def _xrerank(self, stm: ShortTermMemory, order: list[str], pins: set[str]) -> list[str]:
        from archive.rerank import reorder

        c = self.config
        rest = [n for n in order if n not in pins]
        pool, tail = rest[: c.xr_pool], rest[c.xr_pool :]
        nodes = [self.store.get_node(n) for n in pool]
        pool = [n for n, nd in zip(pool, nodes, strict=True) if nd is not None]
        nodes = [nd for nd in nodes if nd is not None]
        q = stm.task.title
        focus = stm.focused()
        if focus is not None:
            q += "\n" + focus.text
        sc = self.cross_encoder.scores(q, [nd.embed_text() for nd in nodes])
        new = reorder(pool, sc, c.xr_mode, c.xr_cut)
        return [n for n in order if n in pins] + new + ([] if c.xr_cut is not None else tail)

    def _rescore(self, stm: ShortTermMemory, order: list[str], pins: set[str]) -> list[str]:
        """Last chance to re-order the candidates before packing (the eval baselines use it)."""
        return order

    def _by_density(self, ids: list[str], kept: dict) -> list[str]:
        """Order by score per estimated token (cost_alpha, T-125); stable on ties."""
        a = self.config.cost_alpha
        current = self._current(ids)

        def density(nid: str) -> float:
            node = current.get(nid) if current is not None else self.store.get_node(nid)
            est = 12 + (len(node.label) + len(node.text)) / 4 if node is not None else 12
            return kept[nid].score / max(1.0, est / 100.0) ** a

        return sorted(ids, key=lambda n: -density(n))

    def _mmr(self, ids: list[str], kept: dict) -> list[str]:
        """Greedy maximal marginal relevance order of `ids` (scored candidates)."""
        lam = self.config.mmr_lambda
        vecs = [self.store.get_vector(n) for n in ids]
        dim = next((len(v) for v in vecs if v is not None), 0)
        if not ids or dim == 0:
            return ids
        m = np.stack([v if v is not None else np.zeros(dim, np.float32) for v in vecs])
        score = np.array([kept[n].score for n in ids], dtype=np.float32)
        near = np.zeros(len(ids), dtype=np.float32)  # max cosine to anything chosen
        left = np.ones(len(ids), dtype=bool)
        out: list[str] = []
        for _ in range(len(ids)):
            gain = np.where(left, score - lam * near, -np.inf)
            i = int(np.argmax(gain))
            out.append(ids[i])
            left[i] = False
            near = np.maximum(near, m @ m[i])
        return out

    # ------------------------------------------------------------- packing
    def _pack(self, stm: ShortTermMemory, budget: int, *, refocus: bool) -> PreloadReport:
        self._packing, self._text_memo, self._seed_memo = True, None, None
        try:
            return self._pack_load(stm, budget, refocus=refocus)
        finally:
            self._packing, self._text_memo, self._seed_memo = False, None, None

    def _pack_load(self, stm: ShortTermMemory, budget: int, *, refocus: bool) -> PreloadReport:
        t0 = time.perf_counter()
        budget = max(0, int(budget))
        cands = self.candidates(stm, budget)
        # a reranked pool is already the shortlist: all of it is packable, in its order
        floor = self.config.min_score if self.reranker is None else -math.inf
        if self.config.relevance_floor > 0 and cands:  # fill until relevance drops
            floor = max(floor, self.config.relevance_floor * cands[0].score)
        kept = {e.node_id: e for e in cands if e.score >= floor}
        pins = [p for p in self._pins if self.store.get_node(p) is not None]
        # pins may be any kind (the model asked for it explicitly)
        order = pins + [n for n in kept if n not in pins]
        if self.config.mmr_lambda > 0:
            order = pins + self._mmr([n for n in order if n not in pins], kept)
        if self.config.cost_alpha > 0:
            order = pins + self._by_density([n for n in order if n not in pins], kept)
        prefer = set(kept) | set(pins)
        use_backfill = self.config.backfill_k > 0 and self.config.relevance_floor <= 0
        backfill = self._backfill(stm, set(order)) if use_backfill else []
        order += backfill
        if self.config.xr_pool > 0 and self.cross_encoder is not None:
            order = self._xrerank(stm, order, set(pins))
        order = self._rescore(stm, order, set(pins))
        if self.scope is not None:  # vB4.3 date_search: favour or keep only the period
            order = self.scope.reorder(order, set(pins))
        if self.compact_cfg is not None:  # vB3.AIO.2: other rendering, own budget accounting
            from archive.limbo import compact

            return compact.pack(self, stm, budget, order, kept, pins, cands, refocus, t0)

        before = self.node_ids
        entries: list[LimboEntry] = []
        blocks: dict[str, str] = {}
        nodes = {}
        used = 0
        mode = self.config.relations
        # A rendered block is never shorter than its header and text lines, and the
        # char counter is monotone in length, so a node whose bound already overflows
        # is skipped before its relations are fetched. Same result, far fewer renders.
        bound = type(self.counter) is CharTokenCounter  # a subclass may count differently
        current = self._current(order)
        table = ("plain", bool(self.config.resolve_dates))
        for nid in order:
            prep = self._prepared(table, nid, current, self._plain_parts)
            if prep is None:
                continue
            node, head, tail = prep
            ref = self._ref(nid)
            block = head + (ref or f"id={node.id}") + tail  # render_node without relations
            if mode == "always":
                if bound and used + self.counter.count(block + "\n") > budget:
                    continue
                rels = node_relations(self.store, nid, MAX_RELATIONS, prefer)
                block = render_node(node, rels, ref)
            tokens = self.counter.count(block + "\n")
            if used + tokens > budget:
                continue
            base = kept.get(nid)
            reasons = (("pin",) if nid in pins else ()) + (base.reasons if base else ())
            if base is None and nid not in pins:
                reasons = ("backfill",)
            entries.append(
                LimboEntry(nid, base.score if base else 0.0, tokens, reasons,
                           base.hops if base else 0)
            )  # fmt: skip
            blocks[nid] = block
            nodes[nid] = node
            used += tokens
            if ref is not None and nid not in self._aliases:  # commit the alias
                self._aliases[nid] = ref
                self._by_alias[ref] = nid

        if mode == "auto":  # links only if room: add relations back, in load order
            memo = self._relation_memo() if bound else None
            for i, entry in enumerate(entries):
                if used >= budget:
                    break
                nid = entry.node_id
                # a relations line only adds text: skip the lookup when the shortest one is too long
                if bound:
                    head = blocks[nid] + "\n  relations: \n"
                    size = self.counter.size(head)
                    room = budget - used + entry.tokens
                    if math.ceil(size / self.counter.chars_per_token) > room:
                        continue
                    if memo is not None:
                        least = self._shortest_relations(nid, memo)
                        if least is not None and size != len(head):
                            least -= least / 16  # a longer text has more accents free (tokens.py)
                        if least is None or math.ceil((size + least) / self.counter.chars_per_token) > room:
                            continue
                rels = node_relations(self.store, nid, MAX_RELATIONS, prefer)
                if not rels:
                    continue
                block = render_node(nodes[nid], rels, self._aliases.get(nid))
                tokens = self.counter.count(block + "\n")
                if used - entry.tokens + tokens > budget:
                    continue
                used += tokens - entry.tokens
                blocks[nid] = block
                entries[i] = replace(entry, tokens=tokens)

        if self.config.stale_mode != "off":
            used = self._stale(entries, blocks, nodes, used, budget)

        if self.updates is not None:  # vB4.3 part C: note on turns that have a newer statement
            from archive.updates import apply_default, clean_text

            for k in blocks:  # names, texts and relation lines are user text: they cannot imitate the note
                blocks[k] = clean_text(blocks[k])
            used = apply_default(self, entries, blocks, nodes, used, budget, pins)

        if self.config.order == "time":  # render chronologically; packing unchanged
            sessions: dict = {}

            def order_of(e: LimboEntry) -> tuple:
                parts = self._prepared("time", e.node_id, current, _time_parts)
                return _time_order(self.store, parts or _time_parts(nodes[e.node_id]), sessions)

            entries.sort(key=order_of)
        self._entries, self._blocks = entries, blocks
        self._compact = None
        self._last_stm, self._last_budget = stm, budget
        loaded = self.node_ids
        new = [n for n in loaded if n not in before] if refocus else list(loaded)
        if new:
            self.store.log_access(new, AccessReason.PRELOAD, stm.task.id)
        return PreloadReport(
            task_id=stm.task.id,
            budget_tokens=budget,
            used_tokens=used,
            loaded=loaded,
            candidates=len(cands),
            evicted=tuple(n for n in before if n not in loaded) if refocus else (),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _dated(node: Node) -> Node:
    """`node` with relative dates in its text resolved against attrs["at"] (T-125)."""
    raw = node.attrs.get("at") if node.attrs else None
    if not raw or not node.text:
        return node
    try:
        at = datetime.fromisoformat(str(raw))
    except ValueError:
        return node
    from archive.datesearch import node_day

    day = node_day(node)  # the session's day: "at" of late turns can run past midnight
    if day is not None and day != at.date():
        at = datetime.combine(day, at.time(), at.tzinfo)
    text = annotate_dates(node.text, at)
    return node if text == node.text else replace(node, text=text)


def time_key(store, node: Node, sessions: dict) -> tuple[str, str, str, int, int]:
    """Sort key of the time order. Turns of a session stay together, in turn order: sessions go by
    their start time, then by when they were stored. Anything else goes by attrs["at"] alone.
    `sessions` caches the session lookups of one sort."""
    return _time_order(store, _time_parts(node), sessions)


def _time_parts(node: Node) -> tuple:
    """What time_key takes from the node itself: (key of a node outside a session, session id,
    turn, part, session start or None if it cannot be computed)."""
    at = str(node.attrs.get("at") or "")
    plain = (at, "", "", 0, 0)
    m = TURN_ID.match(node.id) if at and node.kind == NodeKind.MEMORY else None
    if m is None:
        return plain, None, 0, 0, None
    sid, num, part = m["sid"], int(m["num"]), int(m["part"] or 1)
    start = at
    if node.label.rpartition(" @ ")[2] != at:  # "at" is the session start plus the turn's offset
        try:
            start = (datetime.fromisoformat(at) - timedelta(seconds=num, milliseconds=part - 1)).isoformat()
        except (ValueError, OverflowError):
            start = None
    return plain, sid, num, part, start


def _time_order(store, parts: tuple, sessions: dict) -> tuple[str, str, str, int, int]:
    plain, sid, num, part, start = parts
    if sid is None:
        return plain
    if sid not in sessions:
        s = store.get_node(sid)
        ok = s is not None and s.kind == NodeKind.ENTITY and s.label.startswith("session ")
        sessions[sid] = (s.valid_from.isoformat() if s.valid_from else "") if ok else None
    if sessions[sid] is None or start is None:
        return plain
    return (start, sessions[sid], sid, num, part)


def entry_ids(entries: Sequence[LimboEntry]) -> list[str]:
    return [e.node_id for e in entries]
