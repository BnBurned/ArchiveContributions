"""HashingEmbedder: deterministic, dependency-free lexical embedder.

Signed feature hashing of folded word tokens and character n-grams. It has
no semantic knowledge (synonyms and translations do not match), which makes
it the right embedder for unit tests and the "lexical" control condition in
evals. Real runs use the model2vec embedder (archive.embed.model2vec).
"""

from collections.abc import Sequence
from hashlib import blake2b

import numpy as np

from archive.casefold import fold, tokens


def _h(feature: str) -> int:
    return int.from_bytes(blake2b(feature.encode("utf-8"), digest_size=8).digest(), "little")


class HashingEmbedder:
    def __init__(self, dim: int = 256, ngram: tuple[int, int] = (3, 4)) -> None:
        self.dim = dim
        self.ngram = ngram
        self.embedder_id = f"hashing@v1:{dim}"

    def _features(self, text: str) -> list[str]:
        feats = [f"w:{t}" for t in tokens(text)]
        folded = f" {fold(text)} "
        lo, hi = self.ngram
        for n in range(lo, hi + 1):
            feats.extend(f"c{n}:{folded[i : i + n]}" for i in range(len(folded) - n + 1))
        return feats

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = _h(feat)
                out[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms
