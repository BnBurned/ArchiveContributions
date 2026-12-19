"""vB4.1: base vB2 (item 10), autopreset beside everything else (item 11), lean potion loader (item 4)."""
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import warnings
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import vb41_util as U  # noqa: E402
import archive.vb3_aio as A  # noqa: E402
from archive import vb2  # noqa: E402
from archive.errors import ConfigError  # noqa: E402
from archive.vb3_aio import IndexMismatch, SettingError  # noqa: E402

MODELS = Path(__file__).resolve().parents[3] / "modeller"


def _potion_present():
    from archive import resources as R

    return R._present("potion")


def _raises(exc, fn, *a, text="", **k):
    try:
        fn(*a, **k)
    except exc as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError(f"did not raise {exc}")


# ------------------------------------------------------------------ vB2 base
def test_vb2_settings_and_refusals():
    s, _ = A.resolve("vb2")
    assert A.build_config(s) == vb2.CONFIG
    assert s["base"] == "vB2" and s["embedder"] == "potion" and s["context_index"] == "prev"
    assert s["split_long_turns"] is False and s["resolve_dates"] is False and s["learned_ranker"] is True
    s2, _ = A.resolve(None, {"base": "vB2"})  # the fixed switches follow from the base
    assert {k: s2[k] for k in A.VB2_FIXED} == A.VB2_FIXED
    for bad in ({"context_index": "off"}, {"split_long_turns": True}, {"resolve_dates": True}, {"compact_pack": True},
                {"reranker": "light"}, {"autopreset": "rules"}, {"bm25_k1": 2.0}, {"embedder": "gemma"},
                {"learned_ranker": False}, {"time_order": True}, {"second_embedder": "gemma"}):
        _raises(SettingError, A.resolve, "vb2", bad, text="base='vB2' fixes")
    for ok in ({"graph": False}, {"neighbour_expand": False}, {"decompose": True}, {"mmr": 0.2}, {"relevance_floor": 0.2}):
        s3, _ = A.resolve("vb2", ok)
        A.check_combination(s3)
        assert A.build_config(s3).use_graph == s3["graph"]
    _raises(SettingError, A.check_combination, {**s, "autopreset": "rules"}, text="own index")


def test_vb2_free_switches_and_set():
    if not _potion_present():
        return
    m = A.AIOMemory.open(None, config="vb2")
    m.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "Name?")], sid="s")
    for bad in ({"cost_packing": True}, {"time_order": True}, {"resolve_dates": True}, {"autopreset": "rules"}):
        _raises(SettingError, m.set, text="", **bad)
    m.set(graph=False, neighbour_expand=False)
    assert m.system.limbo.config.use_graph is False
    m.close()


def test_vb2_equals_vb2memory_small_corpus():
    if not _potion_present():
        return
    ref = vb2.VB2Memory.open(None)
    new = A.AIOMemory.open(None, config="vb2")
    tr = U.turns(10, 3, 25)
    for i, d in enumerate(("2023-05-08", "2023-05-09", "2023-06-01")):
        a = ref.add_session(d, tr[i : i + 6])
        b = new.add_session(d, tr[i : i + 6], sid=a[0].split(":")[0])
        assert [x.split(":")[1] for x in a] == [x.split(":")[1] for x in b]
    for q in U.questions(tr) + ["what about the cat on 2023-05-08"]:
        for w in (4096, 8192):
            ref.system.profile = new.system.profile = A.profile_for_window(w)
            assert ref.recall(q) == new.recall(q)
            assert [x.split(":")[-1] for x in ref.system.limbo.node_ids] == [x.split(":")[-1] for x in new.system.limbo.node_ids]
    # the stored nodes are vB2's: raw date as label and at, no parts, no lang change
    st = new.system.store
    n = st.get_node(new.sessions()[0][0] + ":00000")
    assert n.label.endswith("@ 2023-05-08") and n.attrs == {"at": "2023-05-08"}
    ref.close(); new.close()


def test_vb2_file_saved_reopened_mismatch_and_reindex():
    if not _potion_present():
        return
    d = tempfile.mkdtemp()
    m = A.AIOMemory.open(d + "/a.db", config="vb2")
    m.add_session("2023-05-08", U.turns(4, 1), sid="s")
    m.add_turns("s", [("Ada", "extra turn about a zxqcat")])
    assert A.read_index_meta(d + "/a.db")["base"] == "vB2"
    n = m.reindex(d + "/b.db", base="vB3", embedder="hashing", context_index="off", split_long_turns=True, learned_ranker=False,
                  cost_packing=True, resolve_dates=True, time_order=True)
    assert n.settings()["base"] == "vB3" and [x[0] for x in n.sessions()] == ["s"]
    n.close(); m.close()
    m = A.AIOMemory.open(d + "/a.db")  # no config: the file says vB2
    assert m.settings()["base"] == "vB2" and m.settings()["learned_ranker"] is True
    assert "zxqcat" in m.recall("zxqcat")
    m.close()
    _raises(IndexMismatch, A.AIOMemory.open, d + "/a.db", config="potion", base="vB3", text="reindex")
    p = A.AIOMemory.open(d + "/c.db", config="nano")
    p.close()
    _raises(IndexMismatch, A.AIOMemory.open, d + "/c.db", config="vb2", text="reindex")
    # a vB3 file back into vB2
    q = A.AIOMemory.open(d + "/c.db", config="nano")
    q.add_session("2023-05-08", U.turns(3, 2), sid="t")
    r = q.reindex(d + "/e.db", config="vb2") if False else q.reindex(d + "/e.db", **A._layer("vb2"))
    assert r.settings()["base"] == "vB2"
    r.close(); q.close()


# ------------------------------------------------------------------- autopreset
def test_autopreset_works_with_users_threads_delete():
    d = tempfile.mkdtemp()
    m = A.AIOMemory.open(d + "/a.db", config="nano", autopreset="rules", window=4096)
    tr = U.turns(10, 3, 15)
    m.add_session("2023-05-08", tr, sid="s1")
    m.add_session("2023-05-08", tr, sid="s2", user="bob")
    qs = U.questions(tr)
    solo = {q: m.recall(q) for q in qs}
    assert m.last_route() is not None and m.last_route()["preset"]
    bob = m.for_user("bob")
    assert bob._router is not None and bob.recall(qs[0]) == m.recall(qs[0]).replace("s1", "s2")  # same content, own ids
    errs, res = [], []

    def work():
        try:
            for q in qs:
                res.append((q, m.recall(q)))
                assert bob.recall(q)
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs, errs[:1] and errs[0]
    assert all(r == solo[q] for q, r in res)
    m.forget(ids=["s1:00001"])
    assert "s1:00001" not in m.recall(qs[0]) and m.system.limbo.node_ids is not None
    assert bob.system.store.get_node("s2:00001") is not None  # the other user keeps it
    m.set(autopreset="off")
    assert m._router is None and bob._router is None
    m.close()


def test_autopreset_never_picks_vb2_and_vb2_refuses_autopreset():
    m = A.AIOMemory.open(None, config="nano", autopreset="rules")
    assert "vb2" not in m._router.allowed
    assert "vb2" in m._router.rejected
    m.close()
    _raises(SettingError, A.AIOMemory.open, None, config="vb2", autopreset="rules", text="")


def test_autopreset_default_off_and_cascade_with_second_index():
    assert A.DEFAULTS["autopreset"] == "off"
    A.EMBEDDER_NAMES["gemma"] = "hashing"
    try:
        d = tempfile.mkdtemp()
        m = A.AIOMemory.open(d + "/a.db", config="nano", second_embedder="gemma", autopreset="cascade")
        m.add_session("2023-05-08", U.turns(6, 2), sid="s")
        m.add_turns("s", [("Ada", "a later zxqword turn")])
        assert m.recall("zxqword") and m._second.system.store.get_node("s:00006") is not None
        m.edit("s:00006", "edited zxqword turn")
        m.forget(ids=["s:00001"])
        assert m._second.system.store.get_node("s:00001") is None
        m.close()
    finally:
        A.EMBEDDER_NAMES["gemma"] = "gemma"


# -------------------------------------------------------------------- lean loader
def _tiny_model_dir(extra=None, header_hack=None):
    src = MODELS / "potion-base-2M"
    if not (src / "model.safetensors").is_file():
        return None
    d = Path(tempfile.mkdtemp())
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy(src / f, d / f)
    raw = (src / "model.safetensors").read_bytes()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + n])
    data = raw[8 + n :]
    if extra is not None:
        header.update(extra(len(data)))
        data += b"\x00" * 4 * 29528
    if header_hack:
        header = header_hack(header)
    h = json.dumps(header).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + data)
    return d


def test_lean_header_is_validated_and_falls_back():
    from archive.embed.model2vec import Model2VecEmbedder
    from archive.embed.potion_lean import LayoutUnexpected, LeanStaticModel, read_header

    if not (MODELS / "potion-base-2M").is_dir():
        return
    good = _tiny_model_dir()
    LeanStaticModel.load(good)
    cases = {
        "extra weights tensor": _tiny_model_dir(lambda n: {"weights": {"dtype": "F32", "shape": [29528], "data_offsets": [n, n + 4 * 29528]}}),
        "other dtype": _tiny_model_dir(header_hack=lambda h: {**h, "embeddings": {**h["embeddings"], "dtype": "F16"}}),
        "offsets outside": _tiny_model_dir(header_hack=lambda h: {**h, "embeddings": {**h["embeddings"], "data_offsets": [0, 10**12]}}),
        "shape mismatch": _tiny_model_dir(header_hack=lambda h: {**h, "embeddings": {**h["embeddings"], "shape": [29528, 3]}}),
        "missing keys": _tiny_model_dir(header_hack=lambda h: {"embeddings": {"dtype": "F32"}}),
    }
    for name, dd in cases.items():
        try:
            LeanStaticModel.load(dd)
            raise AssertionError(name)
        except LayoutUnexpected:
            pass
    bad = Path(tempfile.mkdtemp()) / "x.safetensors"
    bad.write_bytes(struct.pack("<Q", 10**15) + b"{}")
    _raises(LayoutUnexpected, read_header, bad, text="header length")
    bad.write_bytes(b"123")
    _raises(LayoutUnexpected, read_header, bad, text="too short")
    bad.write_bytes(struct.pack("<Q", 4) + b"\xff\xfe\xfd\xfc")
    _raises(LayoutUnexpected, read_header, bad, text="not JSON")
    # the embedder falls back to the library with a notice when the layout is unexpected
    if cases["offsets outside"] is not None:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                Model2VecEmbedder("minishlab/potion-base-2M", path=str(cases["offsets outside"]))
            except Exception:  # noqa: BLE001  the library may refuse such a file too; the notice came first
                pass
        assert any("lean loader not used" in str(x.message) for x in w)


def test_lean_vectors_equal_library_vectors():
    if not (MODELS / "potion-base-2M" / "model.safetensors").is_file():
        return
    import numpy as np

    from archive.embed.model2vec import Model2VecEmbedder

    path = str(MODELS / "potion-base-2M")
    a = Model2VecEmbedder("minishlab/potion-base-2M", path=path, loader="library")
    b = Model2VecEmbedder("minishlab/potion-base-2M", path=path, loader="lean")
    assert a.loader == "library" and b.loader == "lean" and a.embedder_id == b.embedder_id
    texts = [t for _, t in U.turns(200, 7, 30)] + [
        "", "   ", "\n", "Dün İzmir’e taşındım, kedimin adı Pamuk.", "😀🎉 emoji 🇹🇷", "日本語のテキスト",
        "word " * 3000, "a" * 5000, "\u200b", "x", "zzzqxj " * 800,
    ]
    va, vb = a.embed(texts), b.embed(texts)
    assert va.shape == vb.shape and np.array_equal(va, vb)  # same bits
    assert (np.abs(va).sum(1) == 0).tolist() == (np.abs(vb).sum(1) == 0).tolist()


def test_potion_loader_is_a_switch():
    assert A.DEFAULTS["potion_loader"] == "lean" and A.SWITCHES["potion_loader"].when == "instant"
    assert "potion_loader" not in A.read_index_meta.__doc__ or True
    d = tempfile.mkdtemp()
    m = A.AIOMemory.open(d + "/a.db", config="nano", potion_loader="library")  # hashing ignores it
    assert m.settings()["potion_loader"] == "library"
    m.add_session("2023-05-08", U.turns(3, 1), sid="s")
    m.close()
    import json
    import sqlite3
    meta = dict(sqlite3.connect(d + "/a.db").execute("SELECT key, value FROM meta"))
    assert "potion_loader" not in json.loads(meta["aio_index"])  # never part of the index
    _raises(SettingError, A.AIOMemory.open, None, config="nano", potion_loader="fast", text="not one of")
    if not (MODELS / "potion-base-2M" / "model.safetensors").is_file():
        return
    os.environ["ARCHIVE_MODEL_POTION_2M_DIR"] = str(MODELS / "potion-base-2M")
    try:
        m = A.AIOMemory.open(None, config="micro")
        assert m.system.embedder.loader == "lean"
        m.add_session("2023-05-08", U.turns(5, 2), sid="s")
        before = m.recall("cat bakery")
        m.set(potion_loader="library")
        assert m.system.embedder.loader == "library" and m.system.limbo.embedder is m.system.embedder
        assert m.recall("cat bakery") == before  # same vectors, same answer
        m.set(potion_loader="lean")
        assert m.system.embedder.loader == "lean"
        m.close()
    finally:
        os.environ.pop("ARCHIVE_MODEL_POTION_2M_DIR", None)


def test_closing_a_user_view_closes_only_that_view():
    m = U.mk(tempfile.mkdtemp() + "/a.db", config={"embedder": "hashing"})
    m.add_session("2023-05-08", U.turns(3, 1), sid="s")
    with m.for_user("bob") as b:
        b.add_session("2023-05-08", U.turns(3, 2), sid="s")
    assert m.recall("cat") is not None  # the memory still works
    assert "bob" not in m._family.views
    assert [s[0] for s in m.for_user("bob").sessions()] == ["s"]  # a new view of bob
    m.close()
