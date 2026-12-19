"""T-118 research (manager): one ranking for the whole candidate pool.

T-119 found that about half of v5's missed evidence at 4k/8k is in the candidate pool only
through the v2 backfill (hybrid search), which `_pack` appends after *every* graph-scored
candidate, however weak. Here backfill nodes get the same score formula as the rest
(w_sim * cosine to the queries + w_text * normalised full-text score) and the whole pool is
sorted once. No new parameters; nothing outside this module changes.
"""

from __future__ import annotations

import numpy as np

from archive.contracts import LimboEntry
from archive.limbo.limbo import LOADABLE, Limbo
from evals.conditions import register
from evals.conditions.limbo import LimboCondition, frozen_config


class UnifiedLimbo(Limbo):
    def candidates(self, stm, budget=None):
        base = super().candidates(stm, budget)
        have = {e.node_id for e in base}
        extra = self._backfill(stm, have)
        if not extra:
            return base
        queries = self._queries(stm)
        qv = self.embedder.embed([q[1] for q in queries])
        qw = np.array([q[2] for q in queries], dtype=np.float32)
        focus = stm.focused()
        text = queries[0][1] + (f" {focus.text}" if focus is not None else "")
        hits = self.store.text_search(text, max(len(extra), self.config.backfill_k), kinds=LOADABLE)
        top = hits[0].score if hits and hits[0].score > 0 else 0.0
        txt = {h.id: h.score / top for h in hits} if top else {}
        c = self.config
        out = list(base)
        for nid in extra:
            v = self.store.get_vector(nid)
            sim = 0.0 if v is None else float(np.max(qw * np.maximum(0.0, qv @ v)))
            score = c.w_sim * sim + c.w_text * txt.get(nid, 0.0)
            out.append(LimboEntry(nid, score, 0, ("backfill",), 0))
        out.sort(key=lambda e: (-e.score, e.node_id))
        return out


class UnifiedCondition(LimboCondition):
    def setup(self, world, store, embedder, counter):
        super().setup(world, store, embedder, counter)
        self.limbo = UnifiedLimbo(store, embedder, counter, self.config)


@register("r_unified")
def _unified(**kw):
    cfg = {**frozen_config("limbo_v2_config"), "relations": "auto", "ids": "short"}
    return UnifiedCondition("r_unified", **{**cfg, **kw})
