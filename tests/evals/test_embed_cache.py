"""The eval embedding cache returns the same vectors and skips already-embedded texts."""

import numpy as np

from evals.embed_cache import CachedEmbedder


def test_cache_round_trip_and_reuse(tmp_path):
    path = str(tmp_path / "c.sqlite3")
    a = CachedEmbedder("hashing", path)
    v1 = a.embed(["one", "two"])
    calls = []
    b = CachedEmbedder("hashing", path)
    inner = b._inner.embed
    b._inner.embed = lambda texts: calls.append(list(texts)) or inner(texts)
    v2 = b.embed(["two", "one", "three"])
    assert np.allclose(v2[0], v1[1]) and np.allclose(v2[1], v1[0])
    assert calls == [["three"]]  # only the new text was embedded
    assert b.embedder_id == a.embedder_id and v2.dtype == np.float32
