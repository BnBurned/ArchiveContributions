"""Baselines (evals/README.md §2). All rank candidates and pack them with the
same renderer and first-fit packer as Limbo; `recency` packs chat lines."""

from __future__ import annotations

import time
from collections import defaultdict

from archive.context.tools import rrf
from archive.contracts import Embedder, LongTermStore, Step, TokenCounter
from evals.bench.world import BenchTask, World
from evals.conditions import register
from evals.conditions.base import LoadResult
from evals.conditions.packing import pack, pack_lines

POOL = 200


def query_text(bt: BenchTask, step: Step | None) -> str:
    q = f"{bt.task.title}\n{bt.task.instruction}".strip()
    return f"{q}\n{step.text}" if step is not None else q


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


class _Base:
    """`pool` = how many ranked candidates a baseline may pack (default POOL).
    Raise it so a baseline can fill large budgets (uncapped comparison)."""

    name = "base"
    pool = POOL

    def __init__(self, pool: int = POOL) -> None:
        self.pool = pool

    def setup(
        self, world: World, store: LongTermStore, embedder: Embedder, counter: TokenCounter
    ) -> None:
        self.world, self.store, self.embedder, self.counter = world, store, embedder, counter

    def rank(self, bt: BenchTask, step: Step | None) -> list[str]:
        raise NotImplementedError

    def load(self, bt: BenchTask, step: Step | None, stm_text: str, budget: int) -> LoadResult:
        t0 = time.perf_counter()
        ids, text = pack(self.store, self.rank(bt, step), budget, self.counter)
        return LoadResult(tuple(ids), self.counter.count(text), _ms(t0), text)


@register("no_memory")
class NoMemory(_Base):
    name = "no_memory"

    def rank(self, bt, step):
        return []


@register("bm25")
class BM25(_Base):
    name = "bm25"

    def rank(self, bt, step):
        return [h.id for h in self.store.text_search(query_text(bt, step), self.pool)]


@register("vector_rag")
class VectorRAG(_Base):
    name = "vector_rag"

    def rank(self, bt, step):
        q = self.embedder.embed([query_text(bt, step)])[0]
        return [h.id for h in self.store.knn(q, self.pool)]


@register("hybrid_rrf")
class HybridRRF(_Base):
    name = "hybrid_rrf"

    def rank(self, bt, step):
        text = query_text(bt, step)
        q = self.embedder.embed([text])[0]
        fused = rrf(self.store.knn(q, self.pool), self.store.text_search(text, self.pool))
        return [h.id for h in fused[: self.pool]]


@register("graph_bfs")
class GraphBFS(_Base):
    """Text-search seeds, then breadth-first over edges: (hops, seed rank, id)."""

    name = "graph_bfs"

    def __init__(self, seeds: int = 10, depth: int = 3, pool: int = POOL) -> None:
        super().__init__(pool)
        self.n_seeds, self.depth = seeds, depth

    def rank(self, bt, step):
        seeds = [h.id for h in self.store.text_search(query_text(bt, step), self.n_seeds)]
        order: dict[str, tuple[int, int, str]] = {s: (0, r, s) for r, s in enumerate(seeds)}
        frontier = seeds
        for hop in range(1, self.depth + 1):
            nxt = []
            for u in frontier:
                rank_u = order[u][1]
                for e in self.store.edges_of(u):
                    x = e.dst if e.src == u else e.src
                    if x not in order:
                        order[x] = (hop, rank_u, x)
                        nxt.append(x)
            frontier = sorted(nxt)
            if len(order) >= self.pool:
                break
        return sorted(order, key=lambda i: order[i])[: self.pool]


@register("ppr")
class PPR(_Base):
    """Personalised PageRank (HippoRAG-style) from vector seeds, restart alpha."""

    name = "ppr"

    def __init__(
        self, alpha: float = 0.5, iters: int = 20, seeds: int = 10, pool: int = POOL
    ) -> None:
        super().__init__(pool)
        self.alpha, self.iters, self.n_seeds = alpha, iters, seeds

    def setup(self, world, store, embedder, counter):
        super().setup(world, store, embedder, counter)
        self.adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for e in world.edges:
            self.adj[e.src].append((e.dst, e.weight))
            self.adj[e.dst].append((e.src, e.weight))
        self.wsum = {u: sum(w for _, w in nbrs) for u, nbrs in self.adj.items()}

    def rank(self, bt, step):
        q = self.embedder.embed([query_text(bt, step)])[0]
        hits = [h for h in self.store.knn(q, self.n_seeds) if h.score > 0]
        if not hits:
            return []
        total = sum(h.score for h in hits)
        restart = {h.id: h.score / total for h in hits}
        p = dict(restart)
        for _ in range(self.iters):
            nxt: dict[str, float] = defaultdict(float)
            for u, mass in p.items():
                nbrs = self.adj.get(u)
                if not nbrs:
                    nxt[u] += (1 - self.alpha) * mass  # dangling: keep the mass
                    continue
                share = (1 - self.alpha) * mass / self.wsum[u]
                for v, w in nbrs:
                    nxt[v] += share * w
            for s, r in restart.items():
                nxt[s] += self.alpha * r
            p = nxt
        ranked = sorted(p.items(), key=lambda kv: (-kv[1], kv[0]))
        return [i for i, s in ranked[: self.pool] if s > 0]


@register("recency")
class Recency(_Base):
    """The chat-history window: newest episodes first until the budget is full."""

    name = "recency"

    def setup(self, world, store, embedder, counter):
        super().setup(world, store, embedder, counter)
        eps = store.episodes()
        eps.reverse()
        self.eps = eps
        self.lines = [f"[{e.occurred_at.isoformat()}] {e.role}: {e.content}" for e in eps]

    def load(self, bt, step, stm_text, budget):
        t0 = time.perf_counter()
        idx, text = pack_lines(self.lines, budget, self.counter)
        ids: list[str] = []
        seen: set[str] = set()
        for i in idx:
            for m in self.eps[i].mentions:
                if m not in seen:
                    seen.add(m)
                    ids.append(m)
        return LoadResult(tuple(ids), self.counter.count(text), _ms(t0), text)


@register("oracle")
class Oracle(_Base):
    """Upper bound: gold only. The only condition the runner gives gold to (R8)."""

    name = "oracle"

    def rank(self, bt, step):
        gold = bt.gold if step is None else bt.step_gold.get(step.id, frozenset())
        return sorted(gold)
