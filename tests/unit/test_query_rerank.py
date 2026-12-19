"""ADR-0017: query-mode embedding and the optional two-stage rerank in Limbo."""

import numpy as np
import pytest

from archive.casefold import tokens
from archive.contracts import LimboConfig, Node, NodeKind, Task
from archive.embed import DEFAULT_EMBEDDER, embed_queries
from archive.limbo import Limbo
from archive.ltm import InMemoryLTM
from archive.stm import ShortTermMemory

TOPICS = ["rover", "poster", "wheel"]
CFG = LimboConfig(seed_k=3, text_seed_k=0, use_text=False, min_score=0.05)


def _norm(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (m / n).astype(np.float32)


class KW:
    embedder_id = "kw@test:3"
    dim = 3

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, t in enumerate(texts):
            for tok in tokens(t):
                if tok in TOPICS:
                    out[r, TOPICS.index(tok)] += 1.0
        return _norm(out)


class KWQuery(KW):
    """Same memory vectors; every query lands on "poster" (shows query mode is used)."""

    def __init__(self):
        self.query_calls = 0

    def embed_query(self, texts):
        self.query_calls += 1
        return self.embed(["poster"] * len(texts))


class WheelReranker:
    """A second embedder that thinks only wheels matter."""

    embedder_id = "wheel@test:2"
    dim = 2

    def __init__(self):
        self.doc_calls = 0

    def embed(self, texts):
        self.doc_calls += 1
        return _norm(np.array([[1.0, 0.0] if "wheel" in t else [0.0, 1.0] for t in texts]))

    def embed_query(self, texts):
        return _norm(np.array([[1.0, 0.0]] * len(texts)))


def store(clock, emb):
    s = InMemoryLTM(emb.embedder_id, clock)
    for i, label in [("A", "rover"), ("P", "poster"), ("W", "rover wheel")]:
        n = Node(i, NodeKind.CONCEPT, label, "")
        s.add_node(n, emb.embed([n.embed_text()])[0])
    return s


def stm(title="rover"):
    m = ShortTermMemory()
    m.start(Task("t1", title), [])
    return m


def test_default_embedder_is_gemma():
    assert DEFAULT_EMBEDDER == "gemma"


def test_embed_queries_falls_back_to_embed():
    kw = KW()
    assert np.array_equal(embed_queries(kw, ["rover"]), kw.embed(["rover"]))
    q = KWQuery()
    assert np.array_equal(embed_queries(q, ["rover"]), q.embed(["poster"]))


def test_limbo_searches_with_query_mode(clock):
    plain = Limbo(store(clock, KW()), KW(), config=CFG)
    assert plain.candidates(stm())[0].node_id == "A"
    q = KWQuery()
    lim = Limbo(store(clock, q), q, config=CFG)
    assert lim.candidates(stm())[0].node_id == "P"
    assert q.query_calls > 0


def test_rerank_is_off_by_default(clock):
    lim = Limbo(store(clock, KW()), KW(), config=CFG)
    assert lim.reranker is None
    assert lim.preload(stm(), 10_000).loaded[0] == "A"


def test_rerank_reorders_the_pool_and_loads_all_of_it(clock):
    rr = WheelReranker()
    lim = Limbo(store(clock, KW()), KW(), config=CFG, reranker=rr)
    cands = lim.candidates(stm())
    assert cands[0].node_id == "W"
    assert cands[0].score == pytest.approx(1.0)
    rep = lim.preload(stm(), 10_000)
    assert rep.loaded[0] == "W"
    # a reranked pool is the shortlist: zero reranker cosine does not drop a node
    assert set(rep.loaded) == {e.node_id for e in cands}
    calls = rr.doc_calls
    lim.refocus(stm(), 10_000)
    assert rr.doc_calls == calls  # reranker vectors are kept, not recomputed


def test_cached_embedder_keeps_query_and_document_vectors_apart(tmp_path):
    from evals.embed_cache import CachedEmbedder

    c = CachedEmbedder("hashing", path=str(tmp_path / "c.sqlite3"))
    assert not hasattr(c, "embed_query")  # hashing has no query mode
    c._inner = KWQuery()
    c.embedder_id = c._inner.embedder_id
    doc = c.embed(["rover"])
    q = c.embed_query(["rover"])
    assert not np.array_equal(doc, q)
    assert np.array_equal(c.embed_query(["rover"]), q)
