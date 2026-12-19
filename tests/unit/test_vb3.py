"""vB3 checks (plain asserts: `python tests/unit/test_vb3.py` also runs them without pytest)."""
import json
import sys
import types
from dataclasses import asdict
from pathlib import Path

from archive.vb3 import BM25, CONFIG, VB3Memory
from evals.conditions import make
from evals.conditions.vb3 import v6_config, v7_config

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests/evals/fixtures/amb_limbo_configs_v1_v7.json"


def _provider():
    """evals.amb.provider with a stubbed memory_bench (not installed here)."""
    if "memory_bench" not in sys.modules:
        mods = {n: types.ModuleType(n) for n in
                ("memory_bench", "memory_bench.memory", "memory_bench.memory.base", "memory_bench.models")}
        mods["memory_bench.memory.base"].MemoryProvider = type("MemoryProvider", (), {})
        mods["memory_bench.models"].Document = type("Document", (), {"__init__": lambda s, **k: s.__dict__.update(k)})
        sys.modules.update(mods)
    from evals.amb import provider
    return provider


def test_v1_to_v7_configs_unchanged():
    p = _provider()
    fixture = json.loads(FIX.read_text())
    for name in ("v1", "v2", "v3", "v4", "v5", "v6", "v7"):
        assert asdict(p.limbo_config(name)) == fixture[name], name


def test_conditions_are_the_providers_v6_v7():
    p = _provider()
    assert asdict(make("limbo_v6cfg").config) == asdict(p.limbo_config("v6"))
    assert asdict(make("limbo_v7").config) == asdict(p.limbo_config("v7"))


def test_vb3_config_is_the_measured_one():
    spec = json.loads((ROOT / "evals/configs/vb3.json").read_text())
    assert asdict(make("limbo_vb3").config) == asdict(CONFIG)
    assert {k: spec["limbo_config"][k] for k in spec["limbo_config"]}.items() <= asdict(CONFIG).items()
    assert (spec["text_rank"], spec["bm25_k1"], spec["bm25_b"]) == (BM25["text_rank"], BM25["bm25_k1"], BM25["bm25_b"])
    assert spec["embedder"] == "gemma" and spec["ctx_index"] == "" and spec["split_long_turns"] is True
    p = _provider()
    assert asdict(p.limbo_config("vb3")) == asdict(CONFIG)


def test_round_trip_split_and_dates(tmp_path):
    path = str(tmp_path / "m.sqlite3")
    mem = VB3Memory.open(path, embedder="hashing")
    long = ("The harbour town has a lighthouse. " * 60).strip()  # > TEXT_CAP characters
    ids = mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", long)])
    assert len(ids) >= 3 and ids[2].endswith("#p2")
    nodes = {n.id: n for n in mem.system.store.get_nodes(ids)}
    ats = [nodes[i].attrs["at"] for i in ids]
    assert ats == sorted(set(ats)), "every part has its own, increasing timestamp"
    assert ids[0] in mem.load("What pet did Ada adopt?")
    assert "yesterday [2023-05-07]" in mem.recall("What pet did Ada adopt?")
    mem.close()
    mem = VB3Memory.open(path, embedder="hashing")
    assert "I adopted a cat yesterday" in mem.recall("What pet did Ada adopt?")
    mem.close()


if __name__ == "__main__":
    import tempfile
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(*([Path(tempfile.mkdtemp())] if f.__code__.co_argcount else []))
            print("ok", n)
