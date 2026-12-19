"""vB3.potion checks (plain asserts: `python tests/unit/test_vb3_potion.py` runs them too)."""
import json
import sys
import types
from dataclasses import asdict
from pathlib import Path

from archive.vb3 import CONFIG as VB3_CONFIG
from archive.vb3 import VB3Memory
from archive.vb3_potion import BM25, CONFIG, EMBEDDER, VB3PotionMemory
from evals.conditions import make

ROOT = Path(__file__).resolve().parents[2]


def _provider():
    if "memory_bench" not in sys.modules:
        mods = {n: types.ModuleType(n) for n in
                ("memory_bench", "memory_bench.memory", "memory_bench.memory.base", "memory_bench.models")}
        mods["memory_bench.memory.base"].MemoryProvider = type("MemoryProvider", (), {})
        mods["memory_bench.models"].Document = type("Document", (), {"__init__": lambda s, **k: s.__dict__.update(k)})
        sys.modules.update(mods)
    from evals.amb import provider
    return provider


def test_config_is_the_frozen_one():
    spec = json.loads((ROOT / "evals/configs/vb3_potion.json").read_text())
    assert spec["selected"] == "P1" and spec["embedder"] == EMBEDDER == "model2vec"
    assert asdict(make("limbo_vb3").config) == asdict(CONFIG) == asdict(VB3_CONFIG)
    assert spec["ctx_index"] == "" and spec["ltr"] is None and spec["reranker"] is False
    assert (spec["text_rank"], spec["bm25_k1"], spec["bm25_b"]) == tuple(BM25.values())
    assert CONFIG.ltr_pool == 0 and CONFIG.xr_pool == 0


def test_potion_is_vb3_with_another_embedder():
    assert issubclass(VB3PotionMemory, VB3Memory) and VB3PotionMemory.EMBEDDER == "model2vec"
    assert VB3Memory.EMBEDDER == "gemma"


def test_same_recall_as_vb3_for_the_same_embedder(tmp_path):
    turns = [("Ada", "I adopted a cat yesterday."), ("Can", "What did you name it?"),
             ("Ada", "Miso. " + "The harbour town has a lighthouse. " * 60)]
    out = []
    for cls in (VB3Memory, VB3PotionMemory):
        mem = cls.open(str(tmp_path / f"{cls.__name__}.sqlite3"), embedder="hashing")
        mem.add_session("2023-05-08", turns, sid="s0")
        out.append(mem.recall("What pet did Ada adopt?"))
        mem.close()
    assert out[0] == out[1] and "yesterday [2023-05-07]" in out[0]


def test_provider_config():
    p = _provider()
    assert asdict(p.limbo_config("vb3.potion")) == asdict(CONFIG)


def test_real_potion_round_trip(tmp_path):
    try:
        mem = VB3PotionMemory.open(str(tmp_path / "m.sqlite3"))
    except Exception as exc:  # model2vec extra or model missing
        print("skip (no potion model):", type(exc).__name__)
        return
    ids = mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "Nice weather.")])
    assert ids[0] in mem.load("What pet did Ada adopt?")
    mem.close()


if __name__ == "__main__":
    import tempfile
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(*([Path(tempfile.mkdtemp())] if f.__code__.co_argcount else []))
            print("ok", n)
