"""T-112 (taken over by the manager): query-side methods for multi-evidence recall.

Every condition here keeps Limbo exactly as it is (frozen v1 config, native seeds,
spreading activation and expansion over the native seeds) and adds one *method
ranking* built from a changed query. The final order is reciprocal rank fusion
(Cormack et al. 2009, k=60) of the native candidate order and the method ranking;
native candidates the fusion did not place follow, then the list is packed with
`evals.conditions.packing.pack` (Limbo's rendering, the runner's budget).

`r_query_control` uses the same fusion with the method ranking = plain kNN on the
original query, so fusion itself is never credited to a method: compare every
method with the control as well as with `limbo`.

Expansions never become new seeds for Limbo's graph stage (a follow-up if a
method wins). No model besides the run's embedder: word vectors are the
embedder's own encoding of a single word (for model2vec, the mean of that word's
static token vectors).
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import fields, replace

import numpy as np

from archive.casefold import tokens
from archive.contracts import LimboConfig, Step, Task
from archive.limbo.limbo import LOADABLE
from evals.bench.world import BenchTask
from evals.conditions import register
from evals.conditions.base import LoadResult
from evals.conditions.limbo import LimboCondition
from evals.conditions.packing import pack

RRF_K = 60
MIN_WORD = 3
MAX_DF = 0.05  # query words in more than 5% of memories are treated as stop words


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    score: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for r, nid in enumerate(ranking, 1):
            score[nid] += 1.0 / (k + r)
    return sorted(score, key=lambda i: (-score[i], i))


class _Corpus:
    """Lexical statistics and word vectors over the loadable memories (built once)."""

    def __init__(self, store, embedder) -> None:
        self.ids: list[str] = []
        self.toks: dict[str, list[str]] = {}
        for nid in store.node_ids(kinds=LOADABLE):
            node = store.get_node(nid)
            if node is None:
                continue
            self.ids.append(nid)
            self.toks[nid] = tokens(f"{node.label} {node.text}")
        self.n = max(1, len(self.ids))
        self.df: Counter[str] = Counter()
        for t in self.toks.values():
            self.df.update(set(t))
        self.avg_len = sum(len(t) for t in self.toks.values()) / self.n
        self.vocab = sorted(self.df)
        self.word_index = {w: i for i, w in enumerate(self.vocab)}
        self._embedder = embedder
        self._wv: np.ndarray | None = None

    def idf(self, w: str) -> float:
        return math.log(1 + self.n / (self.df.get(w, 0) + 0.5))

    def content(self, text: str) -> list[str]:
        """Query words that carry content: long enough, not near-stop words."""
        seen: list[str] = []
        for w in tokens(text):
            if len(w) >= MIN_WORD and self.df.get(w, 0) / self.n <= MAX_DF and w not in seen:
                seen.append(w)
        return seen

    def word_vectors(self) -> np.ndarray:
        if self._wv is None:
            self._wv = (
                self._embedder.embed(self.vocab)
                if self.vocab
                else np.zeros((0, self._embedder.dim), dtype=np.float32)
            )
        return self._wv


class QueryCondition(LimboCondition):
    """Native Limbo ranking fused with a method ranking (see module docstring)."""

    method = "control"

    def __init__(self, name: str, *, pool: int = 60, **params: object) -> None:
        limbo_keys = {"clear", "refocus"} | {f.name for f in fields(LimboConfig)}
        cfg = {k: v for k, v in params.items() if k in limbo_keys}
        super().__init__(name, **cfg)
        self.pool = int(pool)
        self.params = {k: v for k, v in params.items() if k not in cfg}

    def setup(self, world, store, embedder, counter) -> None:
        super().setup(world, store, embedder, counter)
        self.embedder = embedder
        self.corpus = _Corpus(store, embedder)
        self.prepare()

    def prepare(self) -> None:  # per-method structures
        pass

    # the query text Limbo searches with: task title + instruction, plus the focused step
    def query_text(self) -> str:
        task = self.stm.task
        text = f"{task.title}\n{task.instruction}".strip()
        focus = self.stm.focused()
        return text + (f" {focus.text}" if focus is not None else "")

    def knn_ids(self, vec: np.ndarray, k: int | None = None) -> list[str]:
        return [h.id for h in self.store.knn(vec, k or self.pool, kinds=LOADABLE)]

    def text_ids(self, text: str, k: int | None = None) -> list[str]:
        return [h.id for h in self.store.text_search(text, k or self.pool, kinds=LOADABLE)]

    def qvec(self, text: str) -> np.ndarray:
        return self.embedder.embed([text])[0]

    def method_ranking(self, q: str) -> list[str]:
        return self.knn_ids(self.qvec(q))

    def load(self, bt: BenchTask, step: Step | None, stm_text: str, budget: int) -> LoadResult:
        t0 = time.perf_counter()
        if step is None:
            task = Task(bt.task.id, bt.task.title, bt.task.instruction, bt.task.refs)
            self.stm.start(task, [replace(s) for s in bt.steps])
        else:
            self.stm.focus(step.id)
        native = [
            e.node_id
            for e in self.limbo.candidates(self.stm, budget)
            if e.score >= self.config.min_score
        ]
        fused = rrf([native, self.method_ranking(self.query_text())])
        order = fused + [n for n in native if n not in set(fused)]
        ids, text = pack(self.store, order, budget, self.counter)
        return LoadResult(tuple(ids), self.counter.count(text), _ms(t0), text)


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------- methods


class VectorPRF(QueryCondition):
    """Rocchio PRF on embeddings: q' = q + beta * mean(top-m kNN vectors), re-run kNN.
    Rocchio 1971; Li et al. 2023 (TOIS) on vector PRF for dense retrievers.
    Params: top_m (3), beta (0.5)."""

    def method_ranking(self, q: str) -> list[str]:
        m, beta = int(self.params.get("top_m", 3)), float(self.params.get("beta", 0.5))
        qv = self.qvec(q)
        top = self.knn_ids(qv, m)
        vs = [v for v in (self.store.get_vector(i) for i in top) if v is not None]
        if vs:
            qv = qv + beta * np.mean(vs, axis=0)
            qv = qv / (np.linalg.norm(qv) or 1.0)
        return self.knn_ids(qv.astype(np.float32))


class LexicalPRF(QueryCondition):
    """RM3-style lexical PRF: expansion terms from the top-m full-text hits, weighted by
    hit score x term frequency x idf, added to the query, full text re-run, fused with kNN.
    Lavrenko & Croft 2001; Abdul-Jaleel et al. 2004 (RM3). Params: top_m (5), terms (5)."""

    def method_ranking(self, q: str) -> list[str]:
        m, n_terms = int(self.params.get("top_m", 5)), int(self.params.get("terms", 5))
        qw = set(tokens(q))
        weight: Counter[str] = Counter()
        for h in self.store.text_search(q, m, kinds=LOADABLE):
            toks = self.corpus.toks.get(h.id, [])
            for w, c in Counter(toks).items():
                if w not in qw and len(w) >= MIN_WORD:
                    weight[w] += h.score * c / max(1, len(toks)) * self.corpus.idf(w)
        extra = [w for w, _ in sorted(weight.items(), key=lambda kv: (-kv[1], kv[0]))[:n_terms]]
        q2 = f"{q} {' '.join(extra)}"
        return rrf([self.text_ids(q2), self.knn_ids(self.qvec(q))])


class VocabExpansion(QueryCondition):
    """Static-vocabulary expansion: for each content word of the query, the `terms` most
    similar words of the store's own vocabulary under the run's embedder (single-word
    encodings = the static token table for model2vec), added as extra text and kNN query.
    Kuzi et al. 2016 (CIKM); Roy et al. 2016. Params: terms (3), min_cos (0.0)."""

    def method_ranking(self, q: str) -> list[str]:
        n_terms, floor = int(self.params.get("terms", 3)), float(self.params.get("min_cos", 0.0))
        words = self.corpus.content(q)
        wv = self.corpus.word_vectors()
        extra: list[str] = []
        if words and len(wv):
            sims = self.embedder.embed(words) @ wv.T
            for i, w in enumerate(words):
                got = 0
                for j in np.argsort(-sims[i], kind="stable"):
                    if got >= n_terms or sims[i, j] < floor:
                        break
                    cand = self.corpus.vocab[j]
                    # skip the word itself and its inflections (same 4-letter stem)
                    if cand in words or cand in extra or cand[:4] == w[:4]:
                        continue
                    extra.append(cand)
                    got += 1
        if not extra:
            return self.knn_ids(self.qvec(q))
        exp = f"{q} {' '.join(extra)}"
        return rrf([self.text_ids(exp), self.knn_ids(self.qvec(exp))])


class CorpusThesaurus(QueryCondition):
    """Corpus-derived association thesaurus: positive PMI of word pairs co-occurring in a
    memory, built in setup; each content query word adds its top `terms` associates
    (co-occurring at least twice). Qiu & Frei 1993; Xu & Croft 1996 (local context
    analysis, which uses top-ranked documents; this is the global variant).
    Params: terms (3)."""

    def prepare(self) -> None:
        self.co: dict[str, Counter[str]] = defaultdict(Counter)
        for toks in self.corpus.toks.values():
            ws = sorted({w for w in toks if len(w) >= MIN_WORD})
            if len(ws) > 60:  # long documents add mostly noise and quadratic cost
                ws = sorted(ws, key=lambda w: (-self.corpus.idf(w), w))[:60]
            for a in ws:
                for b in ws:
                    if a != b:
                        self.co[a][b] += 1

    def method_ranking(self, q: str) -> list[str]:
        n_terms = int(self.params.get("terms", 3))
        n = self.corpus.n
        extra: list[str] = []
        words = self.corpus.content(q)
        for w in words:
            dfa = self.corpus.df.get(w, 0)
            scored = []
            for b, c in self.co.get(w, {}).items():
                if c < 2 or b in words:
                    continue
                pmi = math.log(c * n / (dfa * self.corpus.df[b]))
                if pmi > 0:
                    scored.append((-pmi * math.log(1 + c), b))
            extra += [b for _, b in sorted(scored)[:n_terms] if b not in extra]
        if not extra:
            return self.knn_ids(self.qvec(q))
        return rrf([self.text_ids(f"{q} {' '.join(extra)}"), self.knn_ids(self.qvec(q))])


class MaxSim(QueryCondition):
    """Late interaction with static word vectors: score(memory) = sum over content query
    words of idf(word) x max cosine to the memory's words (ColBERT MaxSim, Khattab &
    Zaharia 2020, with the run's embedder's single-word vectors instead of contextual
    token vectors). Keeps a rare instance word from being averaged away. Params: none."""

    def prepare(self) -> None:
        self.node_words = {
            nid: np.array(sorted({self.corpus.word_index[w] for w in t}), dtype=np.int64)
            for nid, t in self.corpus.toks.items()
        }

    def method_ranking(self, q: str) -> list[str]:
        words = self.corpus.content(q) or [w for w in tokens(q) if len(w) >= MIN_WORD]
        wv = self.corpus.word_vectors()
        if not words or not len(wv):
            return self.knn_ids(self.qvec(q))
        qv = self.embedder.embed(words)
        sims = np.maximum(0.0, qv @ wv.T)  # (query words, vocab)
        idf = np.array([self.corpus.idf(w) for w in words], dtype=np.float32)
        scores = {}
        for nid, idx in self.node_words.items():
            if idx.size:
                scores[nid] = float(idf @ sims[:, idx].max(axis=1))
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[: self.pool]
        return rrf([ranked, self.knn_ids(self.qvec(q))])


_SPLIT = re.compile(r"\band\b|\bor\b|\bboth\b|,|;|\?", re.IGNORECASE)
_NAME = re.compile(r"\b[A-ZÇĞİÖŞÜ][\wçğıöşü'’-]+")


class Decompose(QueryCondition):
    """Heuristic decomposition: facets = the query split on conjunctions / punctuation,
    plus one facet per capitalised name with the rest of the query; one kNN per facet,
    fused by RRF. LLM decomposition (e.g. SETR, Lee et al. 2025) is out of scope.
    Params: none."""

    def method_ranking(self, q: str) -> list[str]:
        facets = [f.strip() for f in _SPLIT.split(q) if len(f.strip().split()) >= 2]
        names = sorted({m.group(0) for m in _NAME.finditer(q)})
        rest = _NAME.sub(" ", q)
        facets += [f"{n} {rest}" for n in names] if len(names) > 1 else []
        facets = list(dict.fromkeys([q, *facets]))
        vecs = self.embedder.embed(facets)
        return rrf([self.knn_ids(v) for v in vecs])


class BM25(QueryCondition):
    """BM25 (Robertson & Zaragoza 2009) over label + text, fused with kNN by RRF, instead of
    Limbo's normalised tf-idf. Params: k1 (1.2), b (0.75)."""

    def prepare(self) -> None:
        self.post: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.dl = {}
        for nid, toks in self.corpus.toks.items():
            self.dl[nid] = len(toks)
            for w, c in Counter(toks).items():
                self.post[w].append((nid, c))

    def method_ranking(self, q: str) -> list[str]:
        k1, b = float(self.params.get("k1", 1.2)), float(self.params.get("b", 0.75))
        n, avg = self.corpus.n, self.corpus.avg_len or 1.0
        s: dict[str, float] = defaultdict(float)
        for w in set(tokens(q)):
            post = self.post.get(w)
            if not post:
                continue
            idf = math.log(1 + (n - len(post) + 0.5) / (len(post) + 0.5))
            for nid, c in post:
                s[nid] += idf * c * (k1 + 1) / (c + k1 * (1 - b + b * self.dl[nid] / avg))
        ranked = sorted(s, key=lambda i: (-s[i], i))[: self.pool]
        return rrf([ranked, self.knn_ids(self.qvec(q))])


class TwoRound(QueryCondition):
    """Multi-round retrieval without an LLM: round 1 kNN top-m; the highest-idf words of
    those hits not in the query (`terms`) form a round-2 query (query + words), searched
    by kNN and full text; all fused. IRCoT (Trivedi et al. 2023) is the LLM version.
    Params: top_m (5), terms (5)."""

    def method_ranking(self, q: str) -> list[str]:
        m, n_terms = int(self.params.get("top_m", 5)), int(self.params.get("terms", 5))
        qv = self.qvec(q)
        r1 = self.knn_ids(qv)
        qw = set(tokens(q))
        weight: Counter[str] = Counter()
        for nid in r1[:m]:
            for w in set(self.corpus.toks.get(nid, [])):
                if w not in qw and len(w) >= MIN_WORD and self.corpus.df[w] >= 2:
                    weight[w] += self.corpus.idf(w)
        extra = [w for w, _ in sorted(weight.items(), key=lambda kv: (-kv[1], kv[0]))[:n_terms]]
        q2 = f"{q} {' '.join(extra)}"
        return rrf([r1, self.knn_ids(self.qvec(q2)), self.text_ids(q2)])


def vocab_terms(corpus: _Corpus, embedder, q: str, n_terms: int, floor: float = 0.0) -> list[str]:
    """`n_terms` nearest store words per content query word (same rule as VocabExpansion)."""
    words = corpus.content(q)
    wv = corpus.word_vectors()
    extra: list[str] = []
    if not words or not len(wv):
        return extra
    sims = embedder.embed(words) @ wv.T
    for i, w in enumerate(words):
        got = 0
        for j in np.argsort(-sims[i], kind="stable"):
            if got >= n_terms or sims[i, j] < floor:
                break
            cand = corpus.vocab[j]
            if cand in words or cand in extra or cand[:4] == w[:4]:
                continue
            extra.append(cand)
            got += 1
    return extra


class VocabNative(LimboCondition):
    """Post-hoc variant (designed after the RRF results, dev only): the vocabulary
    expansion terms are appended to the task instruction before Limbo runs, so they
    enter Limbo's own kNN and full-text seeds, its graph stage and its packer; no
    rank fusion. Step loads keep the expanded task. Params: terms (1)."""

    def __init__(self, name: str, *, terms: int = 1, **config: object) -> None:
        super().__init__(name, **config)
        self.terms = int(terms)

    def setup(self, world, store, embedder, counter) -> None:
        super().setup(world, store, embedder, counter)
        self.embedder = embedder
        self.corpus = _Corpus(store, embedder)

    def extra_terms(self, q: str) -> list[str]:
        return vocab_terms(self.corpus, self.embedder, q, self.terms)

    def load(self, bt: BenchTask, step: Step | None, stm_text: str, budget: int) -> LoadResult:
        if step is None:
            q = f"{bt.task.title}\n{bt.task.instruction}".strip()
            extra = self.extra_terms(q)
            if extra:
                task = replace(bt.task, instruction=f"{bt.task.instruction} {' '.join(extra)}")
                bt = replace(bt, task=task)
        return super().load(bt, step, stm_text, budget)


class RepeatNative(VocabNative):
    """Control for VocabNative: append the query's own content words once more (same
    count as one expansion per word), so only their weight changes, no new words."""

    def extra_terms(self, q: str) -> list[str]:
        return self.corpus.content(q)


class RandomNative(VocabNative):
    """Control for VocabNative: append as many store words as VocabNative would, drawn
    at random (seed from the query text, so deterministic)."""

    def extra_terms(self, q: str) -> list[str]:
        n = len(vocab_terms(self.corpus, self.embedder, q, self.terms))
        seed = int.from_bytes(q.encode("utf-8")[:8].ljust(8, b"\0"), "little")
        rng = np.random.default_rng(seed)
        vocab = self.corpus.vocab
        return [vocab[i] for i in rng.choice(len(vocab), size=min(n, len(vocab)), replace=False)]


METHODS = {
    "control": (QueryCondition, {}),
    "vec_prf": (VectorPRF, {}),
    "vec_prf_b025": (VectorPRF, {"beta": 0.25}),
    "vec_prf_b1": (VectorPRF, {"beta": 1.0}),
    "rm3": (LexicalPRF, {}),
    "vocab": (VocabExpansion, {}),
    "vocab_t1": (VocabExpansion, {"terms": 1}),
    "vocab_t5": (VocabExpansion, {"terms": 5}),
    "thesaurus": (CorpusThesaurus, {}),
    "maxsim": (MaxSim, {}),
    "decompose": (Decompose, {}),
    "bm25": (BM25, {}),
    "two_round": (TwoRound, {}),
    "vocab_native": (VocabNative, {}),
    "vocab_native_t3": (VocabNative, {"terms": 3}),
    "repeat_native": (RepeatNative, {}),
    "random_native": (RandomNative, {}),
}


def _factory(cls, name: str, defaults: dict):
    def make(**kw):
        return cls(name, **{**defaults, **kw})

    return make


for _key, (_cls, _defaults) in METHODS.items():
    register(f"r_query_{_key}")(_factory(_cls, f"r_query_{_key}", _defaults))
