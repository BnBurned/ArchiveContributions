"""Plain ("sade") baselines: only memory-node blocks, no relation lines, same
packing budget as Limbo. Same code as the earlier scriptler/ortak.py; registered
here so the runner can use them (pool 1000 like the earlier fair comparison)."""

from __future__ import annotations

from archive.context.render import render_node
from archive.contracts import NodeKind
from evals.conditions import register
from evals.conditions.base import LoadResult
from evals.conditions.baselines import BM25, HybridRRF

SADE_POOL = 1000


class _Sade:
    # Phase 2 (E): optional cross-encoder rerank of the first xr_pool memory nodes
    xr_pool = 0
    xr_mode = "pure"
    xr_cut = None
    cross_encoder = None

    def _ranked(self, bt, step):
        ranked = self.rank(bt, step)
        if self.xr_pool <= 0 or self.cross_encoder is None:
            return ranked
        from archive.rerank import reorder

        mem = [i for i in ranked if self.store.get_node(i).kind == NodeKind.MEMORY]
        pool, tail = mem[: self.xr_pool], mem[self.xr_pool :]
        q = bt.task.title
        sc = self.cross_encoder.scores(q, [self.store.get_node(i).embed_text() for i in pool])
        return reorder(pool, sc, self.xr_mode, self.xr_cut) + ([] if self.xr_cut is not None else tail)

    def load(self, bt, step, stm, budget):
        used, ids, out = 0, [], []
        for nid in self._ranked(bt, step):
            n = self.store.get_node(nid)
            if n.kind != NodeKind.MEMORY:
                continue
            b = render_node(n, (), f"#{len(ids) + 1}")
            t = self.counter.count(b + "\n")
            if used + t > budget:
                continue
            used += t
            ids.append(nid)
            out.append(b)
        text = "\n".join(out)
        return LoadResult(tuple(ids), self.counter.count(text), 0.0, text)


@register("bm25_sade")
class BM25Sade(_Sade, BM25):
    name = "bm25_sade"

    def __init__(self, pool: int = SADE_POOL, xr_pool: int = 0, xr_mode: str = "pure",
                 xr_cut: float | None = None) -> None:
        super().__init__(pool)
        self.xr_pool, self.xr_mode, self.xr_cut = xr_pool, xr_mode, xr_cut


@register("hibrit_sade")
class HibritSade(_Sade, HybridRRF):
    name = "hibrit_sade"

    def __init__(self, pool: int = SADE_POOL, xr_pool: int = 0, xr_mode: str = "pure",
                 xr_cut: float | None = None) -> None:
        super().__init__(pool)
        self.xr_pool, self.xr_mode, self.xr_cut = xr_pool, xr_mode, xr_cut
