"""vB3.AIO.2 checks: compact pack, neighbour turns, reranker levels light/heavy, preset "precise".
Run as `python tests/unit/test_aio2.py` too. Model-dependent tests skip when the MiniLM / the
bge-reranker-base directory or the potion model is absent. The heavy model is exercised for
real when its directory exists, and with a stand-in session always."""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from test_vb3_aio import MINILM, Q, Q2, SWITCHES, A, AIOMemory, SettingError, build, raises, sig  # noqa: E402

from archive import aio2  # noqa: E402
from archive.contracts import Node, NodeKind  # noqa: E402
from archive.rerank import CrossEncoder, _logits, pad_of  # noqa: E402

DATA = Path(__file__).parent / "data"
HEAVY = Path(os.environ.get("ARCHIVE_RERANKER_HEAVY_DIR") or aio2.DEFAULT_DIR["heavy"])
HAVE_LIGHT = (MINILM / "onnx" / "model_qint8_arm64.onnx").is_file()
HAVE_HEAVY = (HEAVY / "onnx" / "model_int8.onnx").is_file()


def potion_ok():
    try:
        AIOMemory.open(None).close()
        return True
    except Exception:  # model absent / offline
        return False


# ------------------------------------------------ everything off = the AIO snapshot
def test_features_off_reproduce_the_aio_snapshot_on_the_hashing_corpus():
    gold = json.loads((DATA / "aio2_golden.json").read_text())["hash"]
    for key, (entries, text) in gold.items():
        w, q = key.split("|", 1)
        mem = build(window=int(w))
        got, rendered = sig(mem, q)
        assert [list(e) for e in got] == entries and rendered == text, key


def test_features_off_reproduce_the_aio_snapshot_on_locomo_dev():
    if not (Path(__file__).resolve().parents[2] / "evals/data/locomo10.json").is_file():
        print("skip (no LoCoMo data)")
        return
    if not potion_ok():
        print("skip (no potion model)")
        return
    from evals.aio2_dev import dev_worlds, feed

    gold = json.loads((DATA / "aio2_golden.json").read_text())["locomo"]
    n = 0
    for wid, sessions, tasks in dev_worlds():
        mem = AIOMemory.open(None)
        feed(mem, sessions)
        for w in (4096, 8192, 16384):
            mem.set_window(w)
            for bt in tasks[::40]:
                ids, text, _ = gold[f"{wid}|{w}|{bt.task.id}"]
                assert list(mem.load(bt.task.title)) == ids
                assert mem.system.limbo.render() == text
                n += 1
        mem.close()
    assert n == len(gold)


def test_minilm_scores_are_unchanged():
    if not HAVE_LIGHT:
        print("skip (no MiniLM)")
        return
    g = json.loads((DATA / "aio2_minilm_scores.json").read_text())
    ce = CrossEncoder(str(MINILM / "onnx/model_qint8_arm64.onnx"), str(MINILM / "tokenizer.json"))
    assert ce.pad == (0, "[PAD]") and "token_type_ids" in ce.inputs
    assert ce.scores(g["q"], g["ps"]) == g["scores"]


# ------------------------------------------------ compact pack
def test_compact_pack_format():
    mem = build()
    base = sig(mem, Q)[1]
    mem.set(compact_pack=True)
    ids, text = sig(mem, Q)
    lines = text.split("\n")
    assert "relations:" not in text and "(#" not in text and " @ " not in text and text != base
    heads = [ln for ln in lines if ln.startswith("# ")]
    assert heads and all(re.fullmatch(r"# (\d{4}-\d{2}-\d{2}|other|undated)", h) for h in heads)
    dated = [h for h in heads if h[2:3].isdigit()]
    assert dated == sorted(dated), "sessions are listed in time order"
    body = [ln for ln in lines if not ln.startswith("# ")]
    assert all(re.match(r"\w+: ", ln) or ln.startswith("[") for ln in body)
    assert any("[2023-" in ln for ln in body), "resolved relative dates still show"
    assert len(dated) <= len({i[0].split(":")[0] for i in ids if ":" in i[0]})


def test_compact_budget_and_accounting():
    for w in (4096, 8192, 16384):
        mem = build(window=w)
        mem.set(compact_pack=True)
        for q in (Q, Q2):
            mem.load(q)
            lim = mem.system.limbo
            assert lim.counter.count(lim.render()) <= lim._last_budget
            assert lim.used_tokens <= lim._last_budget
            assert [e.node_id for e in lim.entries] == list(lim.node_ids)


def test_budget_is_never_exceeded_on_locomo_dev():
    if not (Path(__file__).resolve().parents[2] / "evals/data/locomo10.json").is_file():
        print("skip (no LoCoMo data)")
        return
    if not potion_ok():
        print("skip (no potion model)")
        return
    from evals.aio2_dev import dev_worlds, feed

    arms = [dict(compact_pack=True), dict(compact_pack=True, neighbour_turns=1),
            dict(compact_pack=True, neighbour_turns=2, neighbour_top=10, compact_refs=True)]
    if HAVE_LIGHT:
        arms.append(dict(compact_pack=True, reranker="light"))
    checked = 0
    for wid, sessions, tasks in dev_worlds():
        mem = AIOMemory.open(None)
        feed(mem, sessions)
        for arm in arms:
            mem.set(**arm)
            for w in (4096, 8192, 16384):
                mem.set_window(w)
                for bt in tasks[::12]:
                    mem.load(bt.task.title)
                    lim = mem.system.limbo
                    assert lim.counter.count(lim.render()) <= lim._last_budget, (arm, w, bt.task.id)
                    assert lim.used_tokens <= lim._last_budget
                    assert len(set(lim.node_ids)) == len(lim.node_ids)
                    checked += 1
        mem.close()
    assert checked > 100


def test_compact_refs_and_tool_resolution():
    mem = build()
    mem.set(compact_pack=True)
    mem.load(Q)
    lim = mem.system.limbo
    assert lim.resolve("#1") in lim.node_ids  # aliases exist although they are not printed
    assert "#1" not in lim.render()
    mem.set(compact_refs=True)
    mem.load(Q)
    lim = mem.system.limbo
    text = lim.render()
    body = [ln for ln in text.split("\n") if not ln.startswith("# ")]
    assert all(re.match(r"#\d+ ", ln) for ln in body)
    ref = re.match(r"(#\d+) ", body[0]).group(1)
    assert lim.resolve(ref) in lim.node_ids
    assert lim.counter.count(text) <= lim._last_budget


def test_compact_undated_other_and_split_parts():
    mem = build()
    mem.set(compact_pack=True)
    emb = mem.system.embedder
    extra = [
        Node("u1", NodeKind.MEMORY, "Zed", "Zed keeps a zebra named Quagga undated", "en", {}),
        Node("f1", NodeKind.FACT, "Zebra fact", "Quagga the zebra lives in the harbour flat", "en", {}),
    ]
    for n, v in zip(extra, emb.embed([n.embed_text() for n in extra]), strict=True):
        mem.system.store.add_node(n, v)
    long_text = " ".join(f"zorb{i}" for i in range(900))  # > TEXT_CAP: split in parts
    ids = mem.add_session("2024-01-01", [("Zed", long_text), ("Ada", "ok")], sid="slong")
    assert len(ids) > 2
    mem.load("Quagga zebra harbour zorb1 zorb450 zorb800")
    lines = mem.system.limbo.render().split("\n")
    first_dated = min(i for i, ln in enumerate(lines) if re.fullmatch(r"# \d{4}.*", ln))
    assert lines.index("# undated") < first_dated < lines.index("# other")
    assert any(ln.startswith("Zed: Zed keeps a zebra") for ln in lines)
    assert any(ln.startswith("[fact] Zebra fact: ") for ln in lines)
    loaded_parts = [i for i in mem.system.limbo.node_ids if i.startswith("slong:00000")]
    zed = [ln for ln in lines if ln.startswith("Zed: zorb")]
    assert len(loaded_parts) >= 2 and len(zed) == 1, (loaded_parts, zed)  # consecutive parts: one line
    assert "(part" not in zed[0]


def test_compact_pack_is_chronological():
    mem = build()
    mem.set(compact_pack=True)
    mem.load(Q)
    st = mem.system.store
    ats = [st.get_node(i).attrs["at"] for i in mem.system.limbo.node_ids if st.get_node(i).kind == NodeKind.MEMORY]
    assert ats == sorted(ats)


# ------------------------------------------------ neighbour turns
def test_neighbour_turns_order_and_effect():
    mem = build()
    mem.set(compact_pack=True)
    mem.load(Q)
    base_ids = list(mem.system.limbo.node_ids)
    ranked = list(mem.system.limbo.entries)
    mem.set(neighbour_turns=1, neighbour_top=3)
    mem.load(Q)
    lim = mem.system.limbo
    nb = [e.node_id for e in lim.entries if "neighbour" in e.reasons]
    assert nb and set(lim.node_ids) != set(base_ids)
    top3 = [e.node_id for e in sorted(ranked, key=lambda e: -e.score)][:3]
    assert all(t in lim.node_ids for t in top3), "neighbours never displace the anchors"
    store = mem.system.store
    for n in nb:  # each neighbour sits directly next to a loaded turn of its own session
        near = {e.src if e.dst == n else e.dst for e in store.edges_of(n, "both") if e.relation == "next"}
        assert near & set(lim.node_ids)
        assert any(o.split(":")[0] == n.split(":")[0] for o in near & set(lim.node_ids))
    assert lim.counter.count(lim.render()) <= lim._last_budget
    mem.set(neighbour_turns=2)
    mem.load(Q)
    assert len([e for e in mem.system.limbo.entries if "neighbour" in e.reasons]) >= len(nb)


# ------------------------------------------------ settings and errors
def test_settings_defaults_and_validation():
    s, _ = A.resolve(None)
    assert s["reranker"] == "off" and not s["compact_pack"] and s["neighbour_turns"] == 0
    assert (s["reranker_light_pool"], s["reranker_light_mode"]) == (30, "rrf")
    assert A.resolve(None, {"reranker": False})[0]["reranker"] == "off"
    assert A.resolve(None, {"reranker": True})[0]["reranker"] is True
    for bad in ({"reranker": "medium"}, {"reranker": 1}, {"reranker_light_pool": 1},
                {"reranker_heavy_mode": "avg"}, {"neighbour_turns": -1}, {"neighbour_turns": 1.5},
                {"compact_pack": "yes"}, {"neighbour_top": 0}):
        raises(SettingError, A.resolve, None, bad)


def test_combination_errors():
    for over, text in (({"neighbour_turns": 1}, "compact_pack"), ({"compact_refs": True}, "compact_pack"),
                       ({"compact_pack": True, "stale": "mark"}, "stale"),
                       ({"compact_pack": True, "time_order": False}, "time_order")):
        s, _ = A.resolve(None, over)
        raises(SettingError, A.check_combination, s, text=text)
    for level in ("light", "heavy"):
        s, _ = A.resolve(None, {"reranker": level, "learned_ranker": True})
        raises(SettingError, A.check_combination, s, probe_reranker=False, text="both on")
    mem = build()
    raises(SettingError, mem.set, neighbour_turns=1, text="compact_pack")
    assert mem.settings()["neighbour_turns"] == 0


def test_missing_models_raise_clear_errors_and_never_fall_back():
    empty = tempfile.mkdtemp()
    for level, onnx in (("light", "model_qint8_arm64.onnx"), ("heavy", "model_int8.onnx")):
        raises(SettingError, AIOMemory.open, None, embedder="hashing", reranker=level,
               **{f"reranker_{level}_model": empty}, text=onnx)
        e = raises(SettingError, AIOMemory.open, None, embedder="hashing", reranker=level,
                   **{f"reranker_{level}_model": "/no/such/dir"}, text=f"reranker_{level}_model")
        assert "tokenizer.json" in str(e) and "does not exist" in str(e)
    e = raises(SettingError, AIOMemory.open, None, embedder="hashing", reranker="heavy",
               reranker_heavy_model=empty, text="never downloaded")
    assert "bge-reranker-base" in str(e)
    os.makedirs(os.path.join(empty, "onnx"))
    Path(empty, "onnx", "model_int8.onnx").write_bytes(b"x")  # onnx present, tokenizer missing
    raises(SettingError, AIOMemory.open, None, embedder="hashing", reranker="heavy",
           reranker_heavy_model=empty, text="tokenizer.json")
    mem = build()
    raises(SettingError, mem.set, reranker="heavy", reranker_heavy_model=empty)
    assert mem.settings()["reranker"] == "off" and mem.system.limbo.cross_encoder is None
    raises(SettingError, mem.set, reranker="light", reranker_light_model=empty)


def test_env_var_sets_the_default_model_directory():
    d = tempfile.mkdtemp()
    os.environ["ARCHIVE_RERANKER_HEAVY_DIR"] = d
    try:
        raises(SettingError, aio2.model_files, aio2.plan(A.resolve(None, {"reranker": "heavy"})[0]), text=d)
    finally:
        del os.environ["ARCHIVE_RERANKER_HEAVY_DIR"]


def test_precise_preset():
    s, _ = A.resolve("precise")
    d = dict(A.DEFAULTS)
    d.update(compact_pack=True, reranker="light")
    assert s == d
    for name in ("potion", "gemma", "locomo"):  # existing presets: no new feature
        t, _ = A.resolve(name)
        assert not t["compact_pack"] and t["reranker"] == "off" and t["neighbour_turns"] == 0
    if HAVE_LIGHT:
        mem = AIOMemory.open(None, config="precise", embedder="hashing", window=4096)
        assert mem.system.limbo.cross_encoder is not None and mem.system.limbo.compact_cfg is not None
        mem.close()


EXPECTED = {  # the documented settings of the purpose presets (differences from the AIO defaults)
    "max_recall": {"embedder": "gemma"},
    "max_recall_16k": {"embedder": "gemma", "bm25": False, "speaker_prior": False},
    "longmemeval": {},
    "fast": {"resolve_dates": False},
    "group_chat": {"embedder": "gemma"},
    "assistant_chat": {"speaker_prior": False},
    "temporal": {"embedder": "gemma", "bm25": False, "speaker_prior": False},
    "multi_evidence": {"embedder": "gemma"},
    "inference": {"embedder": "gemma"},
    "nano": {"embedder": "hashing", "resolve_dates": False},  # vB3.AIO.autopreset small presets
    "micro": {"embedder": "potion-2m", "resolve_dates": False},
    "small": {"embedder": "potion-8m", "resolve_dates": False},
    "medium": {"embedder": "potion-32m", "resolve_dates": False},
}


def test_purpose_presets_are_valid_and_as_documented():
    from archive import aio_presets

    assert set(EXPECTED) == set(aio_presets.PRESET_SETTINGS) == set(aio_presets.PRESET_INFO)
    for name, diff in EXPECTED.items():
        s, _ = A.resolve(name)
        assert s == {**A.DEFAULTS, **diff}, name
        A.check_combination(s, probe_reranker=False)
        info = aio_presets.PRESET_INFO[name]
        assert info["amac"] and info["pencere"], name
        mem = AIOMemory.open(None, config=name, embedder="hashing", window=4096)  # everything but the model
        assert mem.settings()["bm25"] == s["bm25"] and mem.settings()["speaker_prior"] == s["speaker_prior"]
        mem.close()
    # equal settings on purpose
    for a, b in (("max_recall", "group_chat"), ("max_recall", "multi_evidence"), ("max_recall", "inference"),
                 ("max_recall", "gemma"), ("longmemeval", "potion")):
        assert A.resolve(a)[0] == A.resolve(b)[0], (a, b)
    assert A.resolve("temporal")[0]["resolve_dates"] and A.resolve("temporal")[0]["time_order"]
    # earlier presets unchanged
    assert A.PRESETS["potion"] == {"embedder": "potion", "context_index": "off", "split_long_turns": True,
                                   "learned_ranker": False}
    assert A.PRESETS["gemma"] == {"embedder": "gemma", "context_index": "off", "learned_ranker": False}
    assert A.PRESETS["locomo"]["learned_ranker"] is True
    if potion_ok():
        for name in ("longmemeval", "fast", "assistant_chat"):
            AIOMemory.open(None, config=name, window=4096).close()


def test_presets_command_lists_every_preset():
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert A.main(["presets"]) == 0
    out = buf.getvalue()
    for name in A.PRESETS:
        assert f"\n{name}\n" in "\n" + out or out.startswith(name), name
    assert "amaç:" in out and "pencere:" in out and "reindex" in out


def test_toml_and_cli_know_the_new_switches():
    import tomllib

    data = tomllib.loads(A.TOML_PATH.read_text(encoding="utf-8"))
    for k in ("reranker", "reranker_light_pool", "reranker_heavy_model", "compact_pack", "neighbour_turns"):
        assert data[k] == SWITCHES[k].default
    text = A.render_toml("precise")
    assert "compact_pack = true" in text and 'reranker = "light"' in text
    assert A.main(["show", "--config", "precise"]) == 0
    assert A.main(["show", "--set", "reranker=heavy", "--set", "compact_pack=true"]) == 0


# ------------------------------------------------ every new switch changes something
def test_each_new_switch_has_an_effect():
    mem = build()
    base = sig(mem, Q)
    mem.set(compact_pack=True)
    comp = sig(mem, Q)
    assert comp != base
    mem.set(compact_refs=True)
    assert sig(mem, Q)[1] != comp[1]
    mem.set(compact_refs=False, neighbour_turns=1)
    nb5 = sig(mem, Q)
    assert nb5[0] != comp[0]
    mem.set(neighbour_top=1)
    assert sig(mem, Q)[0] != nb5[0]
    mem.set(neighbour_turns=0, compact_pack=False, neighbour_top=5)
    assert sig(mem, Q) == base, "switching back restores the default exactly"


def test_rerankers_change_the_ranking_and_levels_have_own_settings():
    if not HAVE_LIGHT:
        print("skip (no MiniLM)")
        return
    mem = build()
    base = sig(mem, Q)
    mem.set(reranker="light", reranker_light_model=str(MINILM))
    assert mem.system.limbo.config.xr_pool == 30 and mem.system.limbo.config.xr_mode == "rrf"
    light = sig(mem, Q)
    assert light != base
    mem.set(reranker_light_pool=10)
    assert mem.system.limbo.config.xr_pool == 10 and sig(mem, Q) != light
    mem.set(reranker_light_pool=30, reranker_light_mode="pure")
    assert mem.system.limbo.config.xr_mode == "pure" and sig(mem, Q) != light
    mem.set(reranker="off", reranker_light_mode="rrf")
    assert sig(mem, Q) == base and mem.system.limbo.cross_encoder is None
    mem.set(reranker=True, reranker_model=str(MINILM))  # legacy form: pool 100 as before
    assert mem.system.limbo.config.xr_pool == 100
    mem.set(reranker=False)
    assert sig(mem, Q) == base


def test_heavy_reranker_real_model():
    if not HAVE_HEAVY:
        print("skip (no bge-reranker-base directory)")
        return
    ce = CrossEncoder(str(HEAVY / "onnx/model_int8.onnx"), str(HEAVY / "tokenizer.json"))
    assert ce.pad == (1, "<pad>") and ce.inputs == ("input_ids", "attention_mask")
    good, bad = ce.scores("What pet did Ada adopt?", ["Ada adopted a cat named Miso yesterday.",
                                                       "I like hiking in the mountains."])
    assert good > bad + 3
    mem = build()
    base = sig(mem, Q)
    mem.set(reranker="heavy", reranker_heavy_model=str(HEAVY), reranker_heavy_pool=20)
    assert mem.system.limbo.config.xr_pool == 20
    assert sig(mem, Q) != base
    mem.set(reranker="off")
    assert sig(mem, Q) == base


# ------------------------------------------------ cross-encoder with stand-ins
class FakeIn:
    def __init__(self, name):
        self.name = name


class FakeSession:
    def __init__(self, names, out):
        self.names, self.out, self.feeds = names, out, []

    def get_inputs(self):
        return [FakeIn(n) for n in self.names]

    def run(self, _, feed):
        self.feeds.append(feed)
        return [self.out(next(iter(feed.values())).shape[0])]


class Enc:
    def __init__(self, n):
        self.ids, self.attention_mask, self.type_ids = [5, 6, 7][:n], [1] * n, [0] * n


class FakeTok:
    def __init__(self, padding=None, vocab=None):
        self.padding = padding
        self.vocab = {"[PAD]": 0, "<pad>": 1} if vocab is None else vocab
        self.pad_set = None

    def enable_truncation(self, **k):
        pass

    def enable_padding(self, pad_id, pad_token):
        self.pad_set = (pad_id, pad_token)

    def encode_batch(self, pairs):
        return [Enc(3) for _ in pairs]

    def id_to_token(self, i):
        return next((t for t, v in self.vocab.items() if v == i), None)

    def token_to_id(self, t):
        return self.vocab.get(t)


def test_cross_encoder_feeds_only_declared_inputs():
    xlmr = FakeSession(["input_ids", "attention_mask"], lambda b: np.arange(b, dtype=np.float32).reshape(b, 1))
    ce = CrossEncoder("m.onnx", "tok.json", session=xlmr, tokenizer=FakeTok())
    assert ce.scores("q", ["a", "b", "c"]) == [0.0, 1.0, 2.0]
    assert set(xlmr.feeds[0]) == {"input_ids", "attention_mask"}
    bert = FakeSession(["input_ids", "attention_mask", "token_type_ids"], lambda b: np.ones((b, 1), np.float32))
    CrossEncoder("m2.onnx", "tok.json", session=bert, tokenizer=FakeTok()).scores("q", ["a"])
    assert set(bert.feeds[0]) == {"input_ids", "attention_mask", "token_type_ids"}
    odd = FakeSession(["input_ids", "position_ids"], lambda b: np.ones((b, 1)))
    raises(ValueError, CrossEncoder, "m3.onnx", "t.json", session=odd, tokenizer=FakeTok(), text="position_ids")
    none = FakeSession(["attention_mask"], lambda b: np.ones((b, 1)))
    raises(ValueError, CrossEncoder, "m4.onnx", "t.json", session=none, tokenizer=FakeTok(), text="input_ids")


def test_output_shapes():
    assert _logits(np.array([1.0, 2.0])) == [1.0, 2.0]
    assert _logits(np.array([[1.0], [2.0]])) == [1.0, 2.0]
    assert _logits(np.array([[1.0, 3.0], [2.0, 0.0]])) == [2.0, -2.0]
    raises(ValueError, _logits, np.zeros((2, 3)), text="shape")


def test_pad_comes_from_tokenizer_config_or_vocab():
    assert pad_of(FakeTok(padding={"pad_id": 7, "pad_token": "<p>"}), None) == (7, "<p>")
    d = tempfile.mkdtemp()
    Path(d, "tokenizer.json").write_text("{}")
    Path(d, "config.json").write_text(json.dumps({"pad_token_id": 1}))
    assert pad_of(FakeTok(), str(Path(d, "tokenizer.json"))) == (1, "<pad>")
    assert pad_of(FakeTok(vocab={"[PAD]": 3}), None) == (3, "[PAD]")
    assert pad_of(FakeTok(vocab={}), None) == (0, "[PAD]")
    t = FakeTok()
    ce = CrossEncoder("m.onnx", str(Path(d, "tokenizer.json")), session=FakeSession(["input_ids"], lambda b: np.ones(b)),
                      tokenizer=t)
    assert t.pad_set == (1, "<pad>") and ce.pad == (1, "<pad>")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
