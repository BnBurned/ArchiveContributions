"""Archive vB3.potion: v7 + BM25 + speaker prior with the small potion model (model2vec,
potion-multilingual-128M). Same recipe as vB3.gemma, other embedder: no learned ranker, no
context-enriched index text, no cross-encoder (all measured on dev and dropped for potion, see
evals/configs/vb3_potion.json for the pre-registered selection).

    from archive.vb3_potion import VB3PotionMemory
    mem = VB3PotionMemory.open("brain.sqlite3", window=8192)   # path None: in memory
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "Name?")])
    print(mem.recall("What pet did Ada adopt?"))

Needs the optional extra `embed` (model2vec).
"""

from __future__ import annotations

from archive.vb3 import BM25, CONFIG, TEXT_CAP, VB3Memory

VERSION = "vB3.potion"
EMBEDDER = "model2vec"
__all__ = ["BM25", "CONFIG", "EMBEDDER", "TEXT_CAP", "VERSION", "VB3PotionMemory"]


class VB3PotionMemory(VB3Memory):
    """VB3Memory with the potion embedder as default (same settings as vB3.gemma)."""

    EMBEDDER = EMBEDDER
    CONFIG = CONFIG
