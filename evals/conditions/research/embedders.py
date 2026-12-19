"""T-120 research condition: Limbo with query-passage prefix separation.

The default Limbo calls embedder.embed() for both documents and queries.
Models like E5 and EmbeddingGemma need different prefixes for queries vs
passages (e.g. "query: " vs "passage: "). This condition subclasses Limbo so
the backfill ranking uses embed_query() for the queries.

Known limitation: Limbo._score (inherited) still calls embed() for the main
scoring queries, so query prefixes are not applied there. Fixing that needs an
_override of _score or a contract change (proposed in the note).

Condition name: r_embed_qp (query-prefix aware).
"""

from __future__ import annotations

from archive.limbo.limbo import LOADABLE, Limbo
from archive.stm import ShortTermMemory
from evals.conditions import register
from evals.conditions.limbo import LimboCondition, frozen_config


class _QueryPrefixLimbo(Limbo):
    """Limbo that uses embed_query() for query embeddings in backfill."""

    def _backfill(self, stm: ShortTermMemory, exclude: set[str]) -> list[str]:
        k = self.config.backfill_k
        queries = self._queries(stm)
        texts = [q[1] for q in queries]
        if hasattr(self.embedder, "embed_query"):
            qv = self.embedder.embed_query(texts)
        else:
            qv = self.embedder.embed(texts)
        lists = [self.store.knn(q, k, kinds=LOADABLE) for q in qv]
        focus = stm.focused()
        text = queries[0][1] + (f" {focus.text}" if focus is not None else "")
        lists.append(self.store.text_search(text, k, kinds=LOADABLE))
        scores: dict[str, float] = {}
        for ranking in lists:
            for rank, hit in enumerate(ranking, 1):
                scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (60 + rank)
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        return [i for i in ranked if i not in exclude][:k]


class QueryPrefixLimboCondition(LimboCondition):
    """Limbo that uses embed_query() for query embeddings in backfill."""

    def setup(self, world, store, embedder, counter):
        self.store = store
        self.counter = counter
        self.limbo = _QueryPrefixLimbo(store, embedder, counter, self.config)
        self.stm = ShortTermMemory()
        self.carry: dict[str, float] = {}
        self.task_rank: list[str] = []


@register("r_embed_qp")
def _r_embed_qp(**kw):
    """Query-prefix aware Limbo (backfill only). Same frozen config as limbo_v4."""
    cfg = {**frozen_config("limbo_v2_config"), "relations": "auto", "ids": "short"}
    return QueryPrefixLimboCondition("r_embed_qp", **{**cfg, **kw})
