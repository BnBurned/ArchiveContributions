"""Archive vB3.gemma: the frozen vB3 (v7 + BM25 + speaker prior, EmbeddingGemma) under its
final name. Behaviour is identical to archive.vb3 (which keeps working unchanged); only the
entry point is named.

    from archive.vb3_gemma import VB3GemmaMemory
    mem = VB3GemmaMemory.open("brain.sqlite3", window=8192)
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "Name?")])
    print(mem.recall("What pet did Ada adopt?"))

Settings: evals/configs/vb3.json (frozen 2026-12-18, before any test run).
"""

from __future__ import annotations

from archive.vb3 import BM25, CONFIG, EMBEDDER, TEXT_CAP, VB3Memory

VERSION = "vB3.gemma"
__all__ = ["BM25", "CONFIG", "EMBEDDER", "TEXT_CAP", "VERSION", "VB3GemmaMemory"]


class VB3GemmaMemory(VB3Memory):
    """vB3 with EmbeddingGemma: same open/add_session/load/recall/close as VB3Memory."""
