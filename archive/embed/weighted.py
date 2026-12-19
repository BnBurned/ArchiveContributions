"""Frequency-weighted static embeddings (T-121): SIF / IDF pooling for model2vec.

Wraps the same minishlab/potion-multilingual-128M model as Model2VecEmbedder,
but pools token vectors with frequency-derived weights instead of a plain mean.
The potion tokenizer's vocabulary is sorted by corpus frequency in its training
corpus, so a token's id *is* its frequency rank r (id 0/1 are special tokens
that never occur in text). Both weightings are functions of that rank:

  * ``sif``  — smooth inverse frequency (Arora et al. 2017). With the Zipf
    model p(w) = (1/(r+1)) / H, H = sum over the vocabulary, the weight is
    w(w) = a / (a + p(w)); frequent tokens are down-weighted, rare tokens
    keep full weight. Parameter a in {1e-3, 1e-4}.

  * ``idf``  — inverse document frequency, with document frequency proxied by
    the rank: df(w) proportional to 1/(r+1) (the Zipf rank-df relation), so
    w(w) = log(1 + V/(r+1)), V = vocabulary size (smoothed idf form). The
    reference corpus here is the model's own distillation corpus, accessed
    through the frequency-sorted vocabulary it produced.

Nothing is needed at ingest time in a real deployment: the weights are a fixed
property of the model file, like its embedding matrix. The optional
``reference_texts`` path instead estimates token counts and document
frequencies from a corpus given at construction; if a deployment ever uses it,
that corpus must be *fixed* (e.g. a multilingual Wikipedia sample), never the
memories themselves -- re-estimating per ingest would change every previously
stored vector (they share one embedder_id) and make kNN scores incomparable.

Common-component removal (``pc``): Arora et al. remove the first principal
component of the sentence vectors. Computing it per batch would make a text's
vector depend on the other texts in the call, breaking determinism. Instead
the component is fixed at construction: the first PC of the Zipf-probability-
weighted vocabulary vectors (sampled on a deterministic rank grid), i.e. the
dominant direction of the common discourse vector the paper describes.

Weights come from data only (vocabulary rank / reference corpus); there are no
hand-written word lists. Output rows are L2-normalised float32 (contract R1).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from archive.embed.model2vec import DEFAULT_MODEL
from archive.errors import ConfigError

_PC_SAMPLE = 4096  # vocab sample for the fixed common component


class WeightedModel2VecEmbedder:
    """model2vec with SIF or IDF token weighting; see module docstring."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        weighting: str = "sif",
        a: float = 1e-3,
        remove_pc: bool = False,
        reference_texts: Sequence[str] | None = None,
    ) -> None:
        if weighting not in ("sif", "idf"):
            raise ConfigError(f"weighting must be 'sif' or 'idf', got {weighting!r}")
        self._weighting = weighting
        self._a = float(a)
        self._remove_pc = bool(remove_pc)
        self._model_name = model
        self._reference = list(reference_texts) if reference_texts else None
        self._weights: np.ndarray | None = None  # per vocab id, float64
        self._pc: np.ndarray | None = None  # fixed common component
        self._load()

    # ------------------------------------------------------------------ setup
    def _load(self) -> None:
        from archive.embed.model2vec import Model2VecEmbedder

        self._base = Model2VecEmbedder(self._model_name, loader="library")  # needs the library model object
        model = self._base._model
        self.dim = self._base.dim
        vocab_size = model.embedding.shape[0]
        ranks = np.arange(1, vocab_size + 1, dtype=np.float64)  # id -> rank
        if self._reference is None:
            # Zipf from the model's own frequency-ranked vocabulary.
            inv = 1.0 / ranks
            p = inv / inv.sum()  # modelled token probability
            if self._weighting == "sif":
                self._weights = self._a / (self._a + p)
            else:
                self._weights = np.log1p(vocab_size * p)  # idf, df ~ p
        else:
            token_counts, doc_counts, n_docs = self._corpus_stats(model, self._reference)
            if self._weighting == "sif":
                total = token_counts.sum()
                if total == 0:
                    raise ConfigError("reference corpus has no tokens")
                self._weights = self._a / (self._a + token_counts / total)
            else:
                self._weights = np.log((1.0 + n_docs) / (1.0 + doc_counts)) + 1.0
        if self._remove_pc:
            self._pc = self._common_component(model.embedding, ranks, vocab_size)
        tag = f"{self._weighting}-a{self._a:g}" if self._weighting == "sif" else "idf"
        if self._reference is not None:
            digest = hashlib.sha1("\n".join(self._reference).encode("utf-8")).hexdigest()[:8]
            tag += f"-corpus{digest}"
        if self._remove_pc:
            tag += "-pc"
        self.embedder_id = f"{tag}@model2vec-{self._model_name}:{self.dim}"

    @staticmethod
    def _corpus_stats(model, reference: Sequence[str]) -> tuple[np.ndarray, np.ndarray, int]:
        """Token counts and document frequencies from a given reference corpus."""
        vocab_size = model.embedding.shape[0]
        token_counts = np.zeros(vocab_size, dtype=np.float64)
        doc_counts = np.zeros(vocab_size, dtype=np.float64)
        tok = model.tokenizer
        n_docs = 0
        for start in range(0, len(reference), 1024):
            chunk = list(reference[start : start + 1024])
            for enc in tok.encode_batch(chunk, add_special_tokens=False):
                ids = np.asarray(enc.ids, dtype=np.int64)
                ids = ids[ids > 1]  # skip PAD/UNK
                if ids.size == 0:
                    continue
                unique, counts = np.unique(ids, return_counts=True)
                token_counts[unique] += counts
                doc_counts[unique] += 1
            n_docs += len(chunk)
        if n_docs == 0:
            raise ConfigError("reference corpus is empty")
        return token_counts, doc_counts, n_docs

    @staticmethod
    def _common_component(embedding: np.ndarray, ranks: np.ndarray, vocab_size: int) -> np.ndarray:
        """First PC of the Zipf-probability-weighted vocabulary vectors.

        Sampled on a fixed arithmetic grid over vocab ids (no RNG), so the
        component is deterministic and independent of any embedded text.
        """
        ids = np.linspace(2, vocab_size - 1, _PC_SAMPLE).astype(np.int64)
        inv = 1.0 / ranks[ids]
        w = inv / inv.sum()  # Zipf p on the sample
        vecs = embedding[ids].astype(np.float64) * w[:, None]
        _, s, vt = np.linalg.svd(vecs, full_matrices=False)
        if s.size == 0 or s[0] == 0:
            return np.zeros(embedding.shape[1], dtype=np.float64)
        return vt[0]

    # ------------------------------------------------------------------ embed
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._base._model
        embedding = model.embedding  # (vocab, dim) float32, a view (no copy)
        max_length = model.max_length
        encodings = model.tokenizer.encode_batch(list(texts), add_special_tokens=False)
        vectors = np.zeros((len(texts), self.dim), dtype=np.float64)
        weights = self._weights
        for row, enc in enumerate(encodings):
            ids = np.asarray(enc.ids, dtype=np.int64)
            if max_length:
                ids = ids[:max_length]
            ids = ids[ids > 1]  # drop PAD/UNK
            if ids.size == 0:
                continue
            w = weights[ids]
            vectors[row] = (embedding[ids].astype(np.float64) * w[:, None]).sum(axis=0) / w.sum()
        if self._pc is not None:
            vectors -= np.outer(vectors @ self._pc, self._pc)
        out = vectors.astype(np.float32)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def embedder_from_name(name: str, **kwargs) -> WeightedModel2VecEmbedder:
    """Parse ``sif[:a=...][:pc]`` / ``idf[:pc]`` names from get_embedder."""
    parts = name.split(":")
    weighting = parts[0]
    a = 1e-3
    remove_pc = False
    for part in parts[1:]:
        if part == "pc":
            remove_pc = True
        elif part.startswith("a="):
            a = float(part[2:])
        else:
            raise ConfigError(f"unknown weighted-embedder option {part!r} in {name!r}")
    return WeightedModel2VecEmbedder(weighting=weighting, a=a, remove_pc=remove_pc, **kwargs)
