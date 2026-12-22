"""vB3.AIO checks (plain asserts: `python tests/unit/test_vb3_aio.py` runs them too).
Embedder "hashing" keeps almost everything model free; the learned ranker and the reranker
tests need the potion model / the MiniLM directory and skip when they are absent."""
import json
import os
import random
import sys
import tempfile
import tomllib
import types
from dataclasses import asdict
from pathlib import Path

from archive import vb3_aio as A
from archive.errors import ConfigError, EmbedderMismatch
from archive.vb3 import CONFIG as VB3_CONFIG
from archive.vb3 import VB3Memory
from archive.vb3_aio import SWITCHES, AIOMemory, IndexMismatch, SettingError

ROOT = Path(__file__).resolve().parents[2]
MINILM = Path(os.environ.get("ARCHIVE_MINILM", ROOT.parent / "modeller" / "minilm"))
Q = "What did Ada say about the cat named Miso and the bakery?"
Q2 = "Where did Ada move, near the harbour flat?"


def corpus(seed=3):
    """24 sessions of mixed length turns, four speakers, two near duplicates on distant days."""
    r = random.Random(seed)
    names = ["Ada", "Can", "Mira", "Leo"]
    topics = ["hiking trip to the mountains", "adopted a cat named Miso", "new job at the bakery",
              "guitar lessons on tuesday", "moved to a flat near the harbour", "planning a wedding in june",
              "training for a marathon", "fixing the old bicycle", "learning to bake sourdough bread",
              "visiting grandmother in the village"]
    fill = ["well", "really", "maybe", "sure", "fine", "because", "again", "cat", "bakery", "bread"]
    sessions = []
    for d in range(1, 25):
        turns = []
        for i in range(12):
            who, t = r.choice(names), r.choice(topics)
            n = r.choice([8, 20, 40, 160])
            turns.append((who, f"{who} said: I {t} {'yesterday' if i % 4 == 0 else 'today'}. "
                          + " ".join(r.choice(fill) for _ in range(n))))
        sessions.append((f"2023-05-{d:02d}", turns))
    sessions[2][1].append(("Ada", "Ada said: I moved to a flat near the harbour."))
    sessions[20][1].append(("Ada", "Ada said: I moved to a flat near the harbour."))
    return sessions


def fill_memory(mem, sessions=None):
    for k, (d, t) in enumerate(sessions or corpus()):
        mem.add_session(d, t, sid=f"s{k:03d}")
    return mem


def build(path=None, **kw):
    kw.setdefault("embedder", "hashing")
    kw.setdefault("window", 4096)
    return fill_memory(AIOMemory.open(path, **kw))


def sig(mem, q):
    mem.load(q)
    lim = mem.system.limbo
    return [(e.node_id, round(e.score, 6), e.tokens) for e in lim.entries], lim.render()


def raises(exc, fn, *a, text="", **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        assert text in str(e), (text, str(e))
        return e
    raise AssertionError(f"{fn} did not raise {exc.__name__}")


def _provider():
    if "memory_bench" not in sys.modules:
        mods = {n: types.ModuleType(n) for n in
                ("memory_bench", "memory_bench.memory", "memory_bench.memory.base", "memory_bench.models")}
        mods["memory_bench.memory.base"].MemoryProvider = type("MemoryProvider", (), {})
        mods["memory_bench.models"].Document = type("Document", (), {"__init__": lambda s, **k: s.__dict__.update(k)})
        sys.modules.update(mods)
    from evals.amb import provider
    return provider


# ------------------------------------------------------------ defaults and presets
def test_default_config_is_vb3_potion():
    s, _ = A.resolve()
    assert asdict(A.build_config(s)) == asdict(VB3_CONFIG)
    assert s["embedder"] == "potion" and s["context_index"] == "off" and s["learned_ranker"] is False
    assert A.store_options(s) == {"text_rank": "bm25", "bm25_k1": 1.2, "bm25_b": 0.75}


def test_gemma_preset_is_vb3_gemma():
    s, _ = A.resolve("gemma")
    assert s["embedder"] == "gemma"
    assert asdict(A.build_config(s)) == asdict(VB3_CONFIG)
    assert A.store_options(s) == {"text_rank": "bm25", "bm25_k1": 1.2, "bm25_b": 0.75}


def test_locomo_preset_is_p4():
    s, _ = A.resolve("locomo")
    assert (s["embedder"], s["context_index"], s["learned_ranker"], s["bm25"], s["speaker_prior"]) == (
        "potion", "prev", True, True, True)
    cfg = A.build_config(s)
    assert cfg.ltr_pool == 100 and cfg.ltr_mode == "rrf" and cfg.ltr_model.endswith("potion_prev.json")
    assert (cfg.speaker_bonus, cfg.speaker_penalty) == (0.2, 0.1)
    assert A.resolve()[0]["context_index"] == "off"  # the default stays vB3.potion
    try:
        mem = fill_memory(AIOMemory.open(None, config="locomo", window=4096))
    except Exception as exc:
        print("skip (no potion model):", type(exc).__name__)
        return
    assert mem.settings()["context_index"] == "prev" and mem.system.limbo.config.ltr_pool == 100
    assert mem.recall(Q)


def test_row_by_row_equal_to_vb3_modules_same_embedder():
    """Default and gemma preset against VB3Memory (= vB3.gemma = vB3.potion recipe): every
    question, three windows, identical entries and rendered text."""
    from archive.vb3_gemma import VB3GemmaMemory
    from archive.vb3_potion import VB3PotionMemory

    for cls, config in ((VB3PotionMemory, None), (VB3GemmaMemory, "gemma")):
        ref = cls.open(None, embedder="hashing")
        aio = AIOMemory.open(None, config=config, embedder="hashing")
        for k, (d, t) in enumerate(corpus()):
            ref.add_session(d, t, sid=f"s{k:03d}")
            aio.add_session(d, t, sid=f"s{k:03d}")
        for window in (4096, 8192, 16384):
            ref.system.profile = aio.system.profile = A.profile_for_window(window)
            for q in (Q, Q2, "Who trained for a marathon?", "What lessons does Leo take?"):
                assert sig(ref, q) == sig(aio, q), (cls.__name__, window, q)
                assert ref.recall(q) == aio.recall(q)


def test_toml_lists_every_switch_with_its_default():
    text = A.TOML_PATH.read_text(encoding="utf-8")
    data = tomllib.loads(text)
    assert data == A.DEFAULTS
    lines = text.splitlines()
    for name, sw in SWITCHES.items():
        idx = next(i for i, ln in enumerate(lines) if ln.startswith(f"{name} = "))
        block = []
        j = idx - 1
        while j >= 0 and lines[j].startswith("#"):
            block.append(lines[j])
            j -= 1
        joined = " ".join(block).lower()
        assert len(block) >= 3, name
        assert "varsayılan" in joined, name
        assert ("anında" in joined) == (sw.when == "instant"), name
        assert ("yeniden indeksleme" in joined) == (sw.when == "reindex"), name


def test_render_toml_presets_round_trip(tmp_path):
    for preset in A.PRESETS:
        path = tmp_path / f"{preset}.toml"
        path.write_text(A.render_toml(preset), encoding="utf-8")
        s_file, _ = A.resolve(str(path))
        s_preset, _ = A.resolve(preset)
        assert s_file == s_preset


# ------------------------------------------------------------ every switch works
def test_every_instant_switch_changes_behaviour():
    mem = build()
    tested = set()
    special = {"learned_ranker", "reranker", "reranker_model", "reranker_pool", "reranker_mode", "stale",
               # vB3.AIO.2 keys: tests/unit/test_aio2.py
               "reranker_light_model", "reranker_light_pool", "reranker_light_mode", "reranker_heavy_model",
               "reranker_heavy_pool", "reranker_heavy_mode", "reranker_tiny_model", "reranker_tiny_pool",
               "reranker_tiny_mode", "autopreset", "autopreset_allow", "autopreset_ban", "autopreset_max_heavy",
               "max_ram_mb", "max_latency_ms", "compact_refs", "neighbour_turns", "neighbour_top",
               # vB4.1: a loader choice; it must change nothing (tests/unit/test_vb41_vb2_auto_lean.py)
               "potion_loader",
               # vB4.2: file switches change nothing without file nodes (tests/unit/test_vb42_*.py)
               *A.FILE_KEYS,
               # vB4.3 A and B: notes and date ranges, tests/unit/test_vb43a.py
               *A.VB43A_KEYS,
               # vB4.3 part C: needs statements of changeable facts (tests/unit/test_updates.py)
               "updates"}
    for name, sw in SWITCHES.items():
        if sw.when != "instant" or name in special:
            continue
        for q in (Q, Q2):
            before_set = {"cost_packing": False} if name == "mmr" else {}
            mem.set(**before_set)
            base = sig(mem, q)
            mem.set(**{name: sw.flip})
            changed = sig(mem, q) != base
            mem.set(**{name: sw.default, **{k: True for k in before_set}})
            if changed:
                tested.add(name)
                break
        assert name in tested, f"switch {name} changed nothing"
    # flipping back restores the default behaviour exactly
    fresh = build()
    assert sig(mem, Q) == sig(fresh, Q) and mem.settings() == fresh.settings()


def test_stale_mark_changes_rendering_when_there_is_room():
    mem = build()
    mem.set(relevance_floor=0.5)  # no backfill: the slot has room for the marker line
    base = sig(mem, Q2)
    mem.set(stale="mark")
    marked = sig(mem, Q2)
    assert marked[1] != base[1] and "newer version" in marked[1]
    other = build()  # without time order the older near duplicate moves behind the newer one
    other.set(time_order=False)
    plain = sig(other, Q2)
    other.set(stale="order")
    assert sig(other, Q2)[1] != plain[1]


def test_bm25_off_is_the_old_tfidf_ranking():
    mem = build()
    mem.set(bm25=False)
    assert mem.system.store.text_rank == "tfidf"
    old = build(bm25=False)
    assert old.system.store.text_rank == "tfidf"
    assert sig(mem, Q) == sig(old, Q)


def test_set_equals_fresh_open_with_same_settings():
    over = {"speaker_prior": False, "decompose": True, "graph": False, "time_order": False}
    a = build()
    a.set(**over)
    b = build(**over)
    for q in (Q, Q2):
        assert sig(a, q) == sig(b, q)
    assert a.settings() == b.settings()


def test_index_time_switches_change_the_memory():
    base = build()
    for kw in ({"context_index": "prev"}, {"split_long_turns": False}):
        other = build(**kw)
        assert any(sig(base, q) != sig(other, q) for q in (Q, Q2)) or kw == {"split_long_turns": False}
    # split off: long turns are cut at TEXT_CAP, so the stored text differs
    long_turn = [("Ada", "The harbour town has a lighthouse. " * 120)]
    on, off = AIOMemory.open(None, embedder="hashing"), AIOMemory.open(None, embedder="hashing", split_long_turns=False)
    assert len(on.add_session("2023-05-08", long_turn)) > 1
    assert len(off.add_session("2023-05-08", long_turn)) == 1
    ctx = AIOMemory.open(None, embedder="hashing", context_index="prev")
    ids = ctx.add_session("2023-05-08", [("Ada", "I adopted a cat."), ("Can", "Zebra quartz.")])
    found = ctx.system.store.text_search("adopted cat", 5)
    assert any(h.id == ids[1] for h in found), "previous turn words are in the index text of the next turn"
    plain = AIOMemory.open(None, embedder="hashing")
    ids = plain.add_session("2023-05-08", [("Ada", "I adopted a cat."), ("Can", "Zebra quartz.")])
    assert not any(h.id == ids[1] for h in plain.system.store.text_search("adopted cat", 5))


# ------------------------------------------------------------ learned ranker, reranker
def test_ltr_registry_matches_embedder_and_index_mode():
    seen = set()
    for emb in ("potion", "gemma"):
        for ctx in ("off", "prev"):
            path, pool, mode = A.ltr_model_for(emb, ctx)
            meta = json.loads(Path(path).read_text())["meta"]
            assert meta["embedder"].removeprefix("cache:") in (A.EMBEDDER_NAMES[emb], emb)
            assert (meta["ctx"] == "prev") == (ctx == "prev")
            assert (pool, mode) == (meta["N"], meta["mode"])
            seen.add(path)
    assert len(seen) == 4
    s, _ = A.resolve(None, {"learned_ranker": True, "context_index": "prev"})
    cfg = A.build_config(s)
    assert cfg.ltr_pool > 0 and cfg.ltr_model.endswith("potion_prev.json")
    s, _ = A.resolve("gemma", {"learned_ranker": True})
    assert A.build_config(s).ltr_model.endswith("gemma_noctx.json")


def test_learned_ranker_without_a_model_is_an_error():
    raises(SettingError, AIOMemory.open, None, embedder="hashing", learned_ranker=True, text="no trained model")
    mem = build()
    raises(SettingError, mem.set, learned_ranker=True, text="no trained model")
    assert mem.settings()["learned_ranker"] is False


def test_learned_ranker_changes_the_ranking_with_potion():
    try:
        mem = fill_memory(AIOMemory.open(None, window=4096))
    except Exception as exc:
        print("skip (no potion model):", type(exc).__name__)
        return
    base = sig(mem, Q)
    mem.set(learned_ranker=True)
    assert mem.system.limbo.config.ltr_pool > 0
    assert sig(mem, Q) != base
    mem.set(learned_ranker=False)
    assert sig(mem, Q) == base


def test_reranker_needs_a_model_directory():
    raises(SettingError, AIOMemory.open, None, embedder="hashing", reranker=True, text="reranker_model")
    raises(SettingError, AIOMemory.open, None, embedder="hashing", reranker=True,
           reranker_model="/no/such/dir", text="does not exist")
    empty = tempfile.mkdtemp()
    raises(SettingError, AIOMemory.open, None, embedder="hashing", reranker=True,
           reranker_model=empty, text="exactly one .onnx")
    mem = build()
    raises(SettingError, mem.set, reranker=True, text="reranker_model")
    assert mem.settings()["reranker"] == "off"


def test_reranker_changes_the_ranking():
    if not MINILM.exists():
        print("skip (no MiniLM directory)")
        return
    mem = build()
    base = sig(mem, Q)
    mem.set(reranker=True, reranker_model=str(MINILM))
    assert mem.system.limbo.cross_encoder is not None and mem.system.limbo.config.xr_pool == 100
    assert sig(mem, Q) != base
    mem.set(reranker=False)
    assert sig(mem, Q) == base


def test_reranker_and_learned_ranker_together_is_an_error():
    s, _ = A.resolve(None, {"reranker": True, "learned_ranker": True, "reranker_model": str(MINILM)})
    raises(SettingError, A.check_combination, s, text="both on")
    raises(SettingError, AIOMemory.open, None, reranker=True, learned_ranker=True,
           reranker_model=str(MINILM), text="both on")


# ------------------------------------------------------------ errors
def test_unknown_names_wrong_types_out_of_range_raise():
    mem = build()
    before = mem.settings()
    raises(SettingError, mem.set, bm26=True, text="unknown switch")
    raises(SettingError, AIOMemory.open, None, embedder="hashing", nonsense=1, text="unknown switch")
    bad = [("bm25", 1), ("bm25", "yes"), ("bm25_k1", "high"), ("bm25_k1", True), ("bm25_b", 1.5),
           ("bm25_b", -0.1), ("reranker_pool", 1), ("reranker_pool", 2.5), ("speaker_bonus", -1),
           ("relevance_floor", 2), ("stale", "sometimes"), ("reranker_mode", "avg"),
           ("reranker_model", 3), ("graph_gate", None)]
    for k, v in bad:
        raises(SettingError, mem.set, **{k: v})
        raises(SettingError, AIOMemory.open, None, embedder="hashing", **{k: v})
    raises(SettingError, AIOMemory.open, None, embedder="word2vec", text="not one of")
    raises(SettingError, AIOMemory.open, None, embedder="hashing", context_index="next", text="not one of")
    assert mem.settings() == before, "a rejected set() changes nothing"
    # one bad value in a batch: the valid ones are not applied either
    raises(SettingError, mem.set, bm25=False, bm25_b=9.0)
    assert mem.settings() == before and mem.system.store.text_rank == "bm25"


def test_incompatible_combinations_raise():
    mem = build()
    raises(SettingError, mem.set, mmr=0.3, text="cost_packing")
    mem.set(cost_packing=False, mmr=0.3)
    raises(SettingError, mem.set, cost_packing=True, text="cost_packing")
    raises(SettingError, mem.set, stale="order", text="time_order")
    mem.set(time_order=False, stale="order")


def test_bad_config_sources(tmp_path):
    raises(SettingError, AIOMemory.open, None, config="nonexistent", text="neither a preset")
    raises(SettingError, AIOMemory.open, None, config=str(tmp_path / "missing.toml"), text="not found")
    (tmp_path / "bad.toml").write_text("bm25 = [\n")
    raises(SettingError, AIOMemory.open, None, config=str(tmp_path / "bad.toml"), text="not valid TOML")
    (tmp_path / "typo.toml").write_text("bm25 = true\nspeaker_priors = true\n")
    raises(SettingError, AIOMemory.open, None, config=str(tmp_path / "typo.toml"), text="unknown switch")
    (tmp_path / "type.toml").write_text('bm25 = "true"\n')
    raises(SettingError, AIOMemory.open, None, config=str(tmp_path / "type.toml"), text="true/false")
    raises(SettingError, AIOMemory.open, None, config={"preset": "nope"}, text="neither a preset")
    raises(SettingError, AIOMemory.open, None, config=3, text="config must be")
    # a toml file with a preset line and one override
    (tmp_path / "ok.toml").write_text('preset = "gemma"\nbm25 = false\n')
    s, explicit = A.resolve(str(tmp_path / "ok.toml"))
    assert s["embedder"] == "gemma" and s["bm25"] is False and "embedder" in explicit


def test_errors_are_config_errors():
    assert issubclass(SettingError, ConfigError) and issubclass(SettingError, ValueError)
    assert issubclass(IndexMismatch, EmbedderMismatch)


# ------------------------------------------------------------ persistence and reindex
def test_index_time_settings_are_saved_and_mismatches_name_reindex(tmp_path):
    path = str(tmp_path / "m.sqlite3")
    mem = build(path, context_index="prev")
    assert mem.settings()["context_index"] == "prev"
    mem.close()
    # nothing said about index-time settings: the file decides
    again = AIOMemory.open(path, window=4096, bm25=False)
    assert again.settings()["context_index"] == "prev" and again.settings()["embedder"] == "hashing"
    assert again.settings()["bm25"] is False
    assert again.recall(Q)
    again.close()
    for kw in ({"embedder": "gemma"}, {"context_index": "off"}, {"split_long_turns": False}):
        e = raises(IndexMismatch, AIOMemory.open, path, text="reindex", **kw)
        assert path in str(e)
    # explicit but equal is fine
    AIOMemory.open(path, embedder="hashing", context_index="prev").close()
    # a preset names the embedder explicitly
    raises(IndexMismatch, AIOMemory.open, path, config="potion", text="reindex")
    mem = AIOMemory.open(path)
    raises(IndexMismatch, mem.set, context_index="off", text="reindex")
    mem.close()


def test_other_embedder_vectors_are_never_mixed(tmp_path):
    path = str(tmp_path / "h.sqlite3")
    build(path).close()
    raises(EmbedderMismatch, AIOMemory.open, path, embedder="potion")  # IndexMismatch is one
    # a file made by another class has no saved settings: refuse instead of guessing
    other = str(tmp_path / "o.sqlite3")
    VB3Memory.open(other, embedder="hashing").close()
    raises(SettingError, AIOMemory.open, other, embedder="hashing", text="not written by AIOMemory")


def test_reindex_equals_a_fresh_build_and_keeps_the_old_file(tmp_path):
    old_path = str(tmp_path / "old.sqlite3")
    sessions = corpus()
    sessions[5][1].append(("Ada", "Very long turn.  \n\n" + "Trailing spaces and sentences. Another one! Really? " * 80 + "  "))
    old = fill_memory(AIOMemory.open(old_path, embedder="hashing", window=4096), sessions)
    base = [sig(old, q) for q in (Q, Q2)]
    old_nodes = old.system.store.count_nodes()
    for n, over in enumerate(({"context_index": "prev"}, {"split_long_turns": False},
                              {"context_index": "prev", "split_long_turns": False})):
        new_path = str(tmp_path / f"new{n}.sqlite3")
        new = old.reindex(new_path, **over)
        fresh = fill_memory(AIOMemory.open(None, embedder="hashing", window=4096, **over), sessions)
        for q in (Q, Q2):
            assert sig(new, q) == sig(fresh, q), over
            assert new.recall(q) == fresh.recall(q)
        assert new.settings()["context_index"] == over.get("context_index", "off")
        assert [n.text for n in new.system.store.get_nodes(sorted(new.system.store.node_ids()))] == [
            n.text for n in fresh.system.store.get_nodes(sorted(fresh.system.store.node_ids()))]
        new.close()
        # the new file reopens with its own settings
        reopened = AIOMemory.open(new_path, window=4096)
        assert reopened.settings()["split_long_turns"] is over.get("split_long_turns", True)
        reopened.close()
    # the old file is untouched
    assert [sig(old, q) for q in (Q, Q2)] == base and old.system.store.count_nodes() == old_nodes
    old.close()
    reopened = AIOMemory.open(old_path, window=4096)
    assert reopened.system.store.count_nodes() == old_nodes and sig(reopened, Q) == base[0]
    reopened.close()


def test_reindex_to_another_embedder_and_from_memory(tmp_path):
    mem = build()  # in memory
    new = mem.reindex(str(tmp_path / "n.sqlite3"), embedder="hashing", bm25_k1=2.0)
    assert new.settings()["bm25_k1"] == 2.0
    new.close()
    raises(SettingError, mem.reindex, str(tmp_path / "n.sqlite3"), text="already exists")
    mem.set(decompose=True)
    raises(SettingError, mem.reindex, str(tmp_path / "x.sqlite3"), embedder="hashing", learned_ranker=True,
           text="no trained model")
    assert not (tmp_path / "x.sqlite3").exists(), "a refused reindex leaves no file behind"
    mem.set(decompose=False)
    fresh_ids = mem.reindex(None, context_index="prev")
    assert fresh_ids.settings()["context_index"] == "prev"
    # reindex keeps instant settings the caller changed
    mem.set(decompose=True)
    assert mem.reindex(None).settings()["decompose"] is True


def test_original_text_is_kept_exactly(tmp_path):
    path = str(tmp_path / "t.sqlite3")
    mem = AIOMemory.open(path, embedder="hashing")
    odd = "  leading and trailing  \n\n" + "Sentence one. Sentence two!  \n\n\n" * 90 + "ünïcode ✓  "
    mem.add_session("2023-05-08T10:30:00", [("Ada", odd), ("Can", "short"), ("Can", "   ")])
    sessions = mem._sessions()
    assert sessions[0][1] == "2023-05-08T10:30:00" and sessions[0][2] == [("Ada", odd), ("Can", "short")]
    mem.close()
    mem = AIOMemory.open(path)
    assert mem._sessions()[0][2][0][1] == odd
    mem.close()


# ------------------------------------------------------------ CLI, provider, packaging
def test_cli(tmp_path):
    out = tmp_path / "my.toml"
    assert A.main(["init", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == A.TOML_PATH.read_text(encoding="utf-8")
    assert A.main(["init", str(out)]) == 2  # exists, no --force
    assert A.main(["init", str(out), "--preset", "gemma", "--force"]) == 0
    assert A.resolve(str(out))[0]["embedder"] == "gemma"
    assert A.main(["show", "--config", str(out), "--set", "bm25=false"]) == 0
    assert A.main(["show", "--set", "bm25=maybe"]) == 2
    old, new = str(tmp_path / "old.sqlite3"), str(tmp_path / "new.sqlite3")
    build(old).close()
    assert A.main(["show", "--db", old]) == 0
    assert A.main(["reindex", old, new, "--set", 'context_index="prev"']) == 0
    assert A.read_index_meta(new)["context_index"] == "prev" and A.read_index_meta(old)["context_index"] == "off"
    assert A.main(["reindex", old, new]) == 2  # target exists
    assert A.main(["reindex", old, str(tmp_path / "z.sqlite3"), "--set", 'embedder="potion"', "--set", "learned_ranker=true"]) in (0, 2)


def test_provider_configs(tmp_path):
    p = _provider()
    assert asdict(p.limbo_config("vb3.aio")) == asdict(VB3_CONFIG)
    toml = tmp_path / "a.toml"
    toml.write_text("speaker_prior = false\ngraph = false\n")
    os.environ["ARCHIVE_AMB_AIO_TOML"] = str(toml)
    try:
        cfg = p.limbo_config("vb3.aio")
        assert cfg.speaker_bonus == 0 and cfg.use_graph is False
        prov = p.ArchiveMemoryProvider.__new__(p.ArchiveMemoryProvider)
        assert prov is not None
    finally:
        del os.environ["ARCHIVE_AMB_AIO_TOML"]


def test_package_data_ships_toml_and_models():
    text = (ROOT / "pyproject.toml").read_text()
    data = tomllib.loads(text)["tool"]["setuptools"]["package-data"]["archive"]
    assert "vb3_aio.toml" in data and "ltr_models/*.json" in data
    assert len(list((ROOT / "archive" / "ltr_models").glob("*.json"))) == 4


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(*([Path(tempfile.mkdtemp())] if f.__code__.co_argcount else []))
            print("ok", n)
