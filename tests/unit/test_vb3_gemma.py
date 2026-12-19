"""vB3.gemma checks: same behaviour as archive.vb3, provider alias."""
import sys
import types
from dataclasses import asdict
from pathlib import Path

import archive.vb3 as old
from archive.vb3_gemma import CONFIG, VB3GemmaMemory


def _provider():
    if "memory_bench" not in sys.modules:
        mods = {n: types.ModuleType(n) for n in
                ("memory_bench", "memory_bench.memory", "memory_bench.memory.base", "memory_bench.models")}
        mods["memory_bench.memory.base"].MemoryProvider = type("MemoryProvider", (), {})
        mods["memory_bench.models"].Document = type("Document", (), {"__init__": lambda s, **k: s.__dict__.update(k)})
        sys.modules.update(mods)
    from evals.amb import provider
    return provider


def test_same_config_and_class_family():
    assert CONFIG is old.CONFIG and issubclass(VB3GemmaMemory, old.VB3Memory)


def test_same_recall_as_vb3(tmp_path):
    turns = [("Ada", "I adopted a cat yesterday."), ("Can", "What did you name it?"),
             ("Ada", "Miso. " + "The harbour town has a lighthouse. " * 60)]
    out = []
    for cls in (old.VB3Memory, VB3GemmaMemory):
        mem = cls.open(str(tmp_path / f"{cls.__name__}.sqlite3"), embedder="hashing")
        ids = mem.add_session("2023-05-08", turns)
        out.append((len(ids), mem.recall("What pet did Ada adopt?").replace(ids[0][:13], "S")))
        mem.close()
    assert out[0][0] == out[1][0] and out[0][1].count("cat") == out[1][1].count("cat")


def test_provider_alias():
    p = _provider()
    assert asdict(p.limbo_config("vb3.gemma")) == asdict(p.limbo_config("vb3"))


if __name__ == "__main__":
    import tempfile
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(*([Path(tempfile.mkdtemp())] if f.__code__.co_argcount else []))
            print("ok", n)
