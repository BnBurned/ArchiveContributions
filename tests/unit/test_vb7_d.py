"""vector_size: shorter gemma vectors. A fake embedder stands for Gemma (768 numbers, cut like
the real one); the tests with the real model are skipped without it."""

import json
import sqlite3

import numpy as np
import pytest

from archive import nomatch as NM
from archive import vb3_aio as A
from archive.embed.gemma import SIZES, GemmaEmbedder
from archive.embed.hashing import HashingEmbedder
from archive.errors import ConfigError
from archive.shorten import parse_steps, shorten, size_at
from archive.vb7 import Archive, reindex

TURNS = [
    ("Ada", "I adopted a cat named Miso yesterday."),
    ("Can", "Toplantı salıya alındı, raporu cuma gönderiyorum."),
    ("Ada", "The harbour flat has a small balcony. " * 60),
]


class Fake:
    """Stands for GemmaEmbedder. `calls`: texts that would have gone through the model."""

    calls: list = []

    def __init__(self, bits, size):
        self.dim = size
        self._full = HashingEmbedder(dim=768)
        self.embedder_id = f"embeddinggemma-300m@fake000-q{bits}:{size}"

    def embed(self, texts):
        Fake.calls += list(texts)
        return shorten(self._full.embed(list(texts)), self.dim) if texts else np.zeros((0, self.dim), np.float32)

    def embed_query(self, texts):
        return shorten(self._full.embed(list(texts)), self.dim)


@pytest.fixture
def fake(monkeypatch):
    real = A.get_embedder

    def get(name, **kw):
        return Fake(kw["bits"], kw.get("size", 768)) if name == "gemma" else real(name, **kw)

    monkeypatch.setattr(A, "get_embedder", get)
    Fake.calls = []
    return Fake


def make(path, size=768, **config):
    mem = Archive.open(str(path), config={"vector_size": size, "warm_start": "off", **config})
    mem.add_session("2026-09-16", TURNS, sid="s1")
    mem.add_turns("s1", [("Can", "Which room is it?")])
    mem.add_session("2026-09-18", TURNS[:2], sid="s2")
    mem.for_user("bob").add_session("2026-09-17", TURNS[1:], sid="s1")
    mem.forget(ids=["s2:00000"])
    mem.edit("s1:00000", "I adopted a dog named Pamuk.")
    return mem


def vectors(path):
    db = sqlite3.connect(str(path))
    out = {k: np.frombuffer(v, np.float32) for k, v in db.execute("SELECT node_id, vec FROM vectors")}
    db.close()
    return out


def meta(path, key="aio_index"):
    db = sqlite3.connect(str(path))
    row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    db.close()
    return row[0]


def same(a, b):
    assert a.keys() == b.keys() and a
    for k in a:
        assert a[k].shape == b[k].shape
        np.testing.assert_allclose(a[k], b[k], atol=1e-6, err_msg=k)


def test_cut_and_normalise():
    v = np.random.default_rng(0).normal(size=(3, 768)).astype(np.float32)
    v[2] = 0
    for size in SIZES:
        out = shorten(v, size)
        assert out.shape == (3, size) and out.dtype == np.float32
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1, 1, 0], atol=1e-6)
        np.testing.assert_allclose(out[0], v[0, :size] / np.linalg.norm(v[0, :size]), atol=1e-6)


def test_setting_is_saved_and_sizes_never_mix(fake, tmp_path):
    path = tmp_path / "a.db"
    make(path, 256).close()
    assert json.loads(meta(path))["vector_size"] == 256
    assert meta(path, "embedder_id").endswith(":256")
    assert {len(v) for v in vectors(path).values()} == {256}
    mem = Archive.open(str(path))  # no setting given: the file's
    assert mem.settings()["vector_size"] == 256 and mem.system.embedder.dim == 256
    assert mem.for_user("bob").system.embedder.dim == 256
    with pytest.raises(A.IndexMismatch):
        mem.set(vector_size=768)
    mem.close()
    with pytest.raises(A.IndexMismatch) as err:
        Archive.open(str(path), vector_size=768)
    assert "reindex(new_path, vector_size=768)" in str(err.value)


def test_a_file_without_the_key_is_768(fake, tmp_path):
    path = tmp_path / "a.db"
    make(path).close()
    db = sqlite3.connect(str(path))
    saved = json.loads(db.execute("SELECT value FROM meta WHERE key = 'aio_index'").fetchone()[0])
    del saved["vector_size"]
    db.execute("UPDATE meta SET value = ? WHERE key = 'aio_index'", (json.dumps(saved),))
    db.commit()
    db.close()
    mem = Archive.open(str(path))
    assert mem.settings()["vector_size"] == 768
    mem.close()
    with pytest.raises(A.IndexMismatch):
        Archive.open(str(path), vector_size=512)


def test_only_for_gemma(fake, tmp_path):
    for size in (512, 256, 128):
        with pytest.raises(A.SettingError) as err:
            Archive.open(None, embedder="hashing", vector_size=size)
        assert "gemma" in str(err.value)
    with pytest.raises(A.SettingError):
        Archive.open(None, vector_size=300)
    path = tmp_path / "a.db"
    make(path, 256).close()
    new = reindex(str(path), str(tmp_path / "b.db"), embedder="hashing")  # the size is not carried over
    assert new.settings()["vector_size"] == 768
    new.close()
    with pytest.raises(A.SettingError):
        reindex(str(path), str(tmp_path / "c.db"), embedder="hashing", vector_size=256)


@pytest.mark.parametrize("how", ["file", "method"])
@pytest.mark.parametrize("context_index", ["off", "prev"])
def test_reindex_to_a_shorter_size_runs_no_model(fake, tmp_path, how, context_index):
    old = tmp_path / "old.db"
    make(old, context_index=context_index).close()
    before = vectors(old)
    fake.calls = []
    if how == "file":
        new = reindex(str(old), str(tmp_path / "512.db"), vector_size=512)
    else:
        mem = Archive.open(str(old))
        new = mem.reindex(str(tmp_path / "512.db"), vector_size=512)
        mem.close()
    assert fake.calls == [] and new.users() == ["", "bob"]
    new.close()
    again = reindex(str(tmp_path / "512.db"), str(tmp_path / "128.db"), vector_size=128)
    assert fake.calls == []
    again.close()
    make(tmp_path / "f512.db", 512, context_index=context_index).close()
    make(tmp_path / "f128.db", 128, context_index=context_index).close()
    same(vectors(tmp_path / "512.db"), vectors(tmp_path / "f512.db"))
    same(vectors(tmp_path / "128.db"), vectors(tmp_path / "f128.db"))
    same(vectors(old), before)  # the old file is not changed
    mem = Archive.open(str(tmp_path / "128.db"))
    assert [t for _, _, turns in mem.sessions() for t in turns if t[1].startswith("I adopted a cat")] == []
    mem.close()


def test_reindex_that_needs_the_model(fake, tmp_path):
    old = tmp_path / "old.db"
    make(old, 256).close()
    for name, over in (("up", {"vector_size": 512}), ("bits", {"vector_size": 128, "gemma_bits": 32}),
                       ("split", {"vector_size": 128, "split_long_turns": False}),
                       ("ctx", {"vector_size": 128, "context_index": "prev"})):
        fake.calls = []
        reindex(str(old), str(tmp_path / f"{name}.db"), **over).close()
        assert len(fake.calls) >= 5, name
    make(tmp_path / "f.db", 512).close()
    same(vectors(tmp_path / "up.db"), vectors(tmp_path / "f.db"))


def test_a_vb2_file_is_embedded_again(fake, tmp_path):
    """vB2 embedded other text: its vectors are never cut."""
    old = tmp_path / "old.db"
    make(old).close()
    db = sqlite3.connect(str(old))
    saved = json.loads(db.execute("SELECT value FROM meta WHERE key = 'aio_index'").fetchone()[0])
    db.execute("UPDATE meta SET value = ? WHERE key = 'aio_index'", (json.dumps({**saved, "base": "vB2"}),))
    db.commit()
    db.close()
    fake.calls = []
    reindex(str(old), str(tmp_path / "new.db"), vector_size=256).close()
    assert len(fake.calls) >= 5


def test_attached_file_chunks_are_cut(fake, tmp_path):
    doc = tmp_path / "homework.txt"
    doc.write_text("\n\n".join(f"Paragraph {i}: photosynthesis turns light into sugar. " * 6 for i in range(30)),
                   encoding="utf-8")

    def build(name, size):
        mem = Archive.open(str(tmp_path / name), config={"vector_size": size, "files": True, "files_text": True, "warm_start": "off"})
        mem.add_session("2026-09-16", TURNS[:2], sid="s1")
        mem.add_file(str(doc), sid="s1")
        mem.process_pending()
        mem.close()

    def chunks(name):
        db = sqlite3.connect(str(tmp_path / name))
        out = {(f, o): np.frombuffer(v, np.float32) for f, o, v in db.execute("SELECT fid, ord, vec FROM file_chunks")}
        db.close()
        return out

    build("old.db", 768)
    build("fresh.db", 256)
    fake.calls = []
    reindex(str(tmp_path / "old.db"), str(tmp_path / "new.db"), vector_size=256).close()
    assert fake.calls == []
    a, b = chunks("new.db"), chunks("fresh.db")
    assert sorted(len(v) for v in a.values()) == sorted(len(v) for v in b.values()) and len(a) >= 2
    for x, y in zip(sorted(a), sorted(b), strict=True):  # file ids are random
        np.testing.assert_allclose(a[x], b[y], atol=1e-6)


def test_model_output_is_cut():
    """GemmaEmbedder._encode without the model: the first numbers of each output, normalised."""
    full = np.random.default_rng(1).normal(size=(3, 768)).astype(np.float32)
    emb = GemmaEmbedder.__new__(GemmaEmbedder)
    emb.dim, emb.batch_size = 128, 16
    emb._run = lambda texts: full[[int(t.rsplit(" ", 1)[1]) for t in texts]]
    texts = ["m 0", "mm 1", "mmm 2"]
    np.testing.assert_allclose(emb.embed(texts), shorten(full, 128), atol=1e-6)
    np.testing.assert_allclose(emb.embed_query(texts), shorten(full, 128), atol=1e-6)
    with pytest.raises(ConfigError):
        GemmaEmbedder(size=100)


_real: dict = {}


def test_real_model_vectors_are_cut():
    if not _real:
        try:
            _real.update({s: GemmaEmbedder(size=s) for s in (768, 256)})
        except ConfigError as exc:
            pytest.skip(str(exc))
    texts = ["The cat sleeps.", "Toplantı salıya alındı."]
    for fn in ("embed", "embed_query"):
        full, short = getattr(_real[768], fn)(texts), getattr(_real[256], fn)(texts)
        np.testing.assert_allclose(short, shorten(full, 256), atol=1e-6)
    assert _real[256].embedder_id == _real[768].embedder_id.replace(":768", ":256")


# ------------------------------------------------------------------ vector_by_window
STEPS = {"0": 768, "6k": 256}


@pytest.mark.parametrize("given,canonical", [
    ({"0": 768, "6k": 256}, STEPS),
    ({0: 768, 6144: 256}, STEPS),
    ({"6144": 256, "0": 768}, STEPS),
    ("0:768, 6k:256", STEPS),
    (" 0 : 768,6K:256, ", STEPS),
    (256, {"0": 256}),
    ("256", {"0": 256}),
    ({"0": 512, "16k": 256}, {"0": 512, "16k": 256}),
    ({"0": 700, "5000": 384, "32k": 128, "4k": 640}, {"0": 700, "4k": 640, "5000": 384, "32k": 128}),
])
def test_steps_in_every_form(given, canonical):
    out = parse_steps(given)
    assert out == canonical and list(out) == list(canonical)
    assert parse_steps(out) == out
    assert A.resolve(None, {"vector_by_window": given})[0]["vector_by_window"] == canonical


def test_steps_from_toml_and_the_command_line(tmp_path):
    cfg = tmp_path / "x.toml"
    cfg.write_text('vector_by_window = {"0" = 512, "16k" = 256}\n', encoding="utf-8")
    assert A.resolve(str(cfg))[0]["vector_by_window"] == {"0": 512, "16k": 256}
    for text in ('vector_by_window={"0"=768,"6k"=256}', "vector_by_window=0:768, 6k:256",
                 'vector_by_window="0:768,6144:256"'):
        key, value = A._parse_assign(text)
        assert parse_steps(value) == STEPS, text
    assert parse_steps(A._parse_assign("vector_by_window=384")[1]) == {"0": 384}
    assert A.DEFAULTS["vector_by_window"] == {"0": 768}


@pytest.mark.parametrize("bad,words", [
    ({}, "no steps"), ("", "no steps"),
    ({"6k": 256, 6144: 768, "0": 768}, "two steps"), ("0:768, 0:256", "two steps"),
    ({"0": 768, -1: 256}, "border"), ({"0": 768, "six": 256}, "border"), ({"0": 768, 1.5: 256}, "border"),
    ({"0": 768, True: 256}, "border"), ({"0": 768, "-4k": 256}, "border"),
    (127, "128 to 768"), (769, "128 to 768"), ({"0": 1000}, "128 to 768"), ({"0": True}, "128 to 768"),
    ({"0": 256.0}, "128 to 768"), ({"0": "256"}, "128 to 768"), (True, "expected"), (256.0, "expected"),
    (None, "expected"), ([768, 256], "expected"), ("0=768", "expected"), ("0:768, 6k:", "expected"),
    ({"16k": 256}, "no step from window 0"),
])
def test_bad_steps_are_refused(bad, words):
    with pytest.raises(A.SettingError) as err:
        A.resolve(None, {"vector_by_window": bad})
    assert "vector_by_window" in str(err.value) and words in str(err.value)


def test_the_step_of_a_window():
    steps = parse_steps({"0": 768, "6k": 256, "16k": 512})
    assert [size_at(steps, w) for w in (0, 4096, 6143, 6144, 16383, 16384, 10**6)] == [768, 768, 768, 256, 256, 512, 512]


def test_score_levels_follow_the_length():
    for ci in ("off", "prev"):
        levels = [NM.threshold_for("gemma", ci, n) for n in (768, 640, 512, 384, 256, 192, 128)]
        assert levels == sorted(levels)
        assert levels[0] == NM.THRESHOLDS["gemma", ci] and levels[4] == NM.THRESHOLDS["gemma-256", ci]
        assert levels[-1] == NM.THRESHOLDS["gemma-128", ci]
    assert NM.threshold_for("hashing", "off", 200) == NM.THRESHOLDS["hashing", "off"]


def searched(mem):
    """(length of a get_vector, width of the matrix in RAM)"""
    store = mem.system.store
    nid = store.node_ids()[0]
    mem.recall("What is the cat called?")
    raw = getattr(store, "_r", store)
    mat = raw._matrix[1]
    return len(store.get_vector(nid)), mat.shape[1]


@pytest.mark.parametrize("where", ["memory", "file"])
def test_the_window_picks_the_length(fake, tmp_path, where):
    path = None if where == "memory" else str(tmp_path / "a.db")
    mem = Archive.open(path, window=4096, config={"warm_start": "off"})
    mem.add_session("2026-09-16", TURNS, sid="s1")
    assert mem.vector_length == 768 and searched(mem) == (768, 768)
    mem.set_window(8192)
    assert mem.vector_length == 768 and searched(mem) == (768, 768)  # the default: full in every window
    mem.set(vector_by_window=STEPS)
    assert mem.vector_length == 256 and searched(mem) == (256, 256)
    mem.add_turns("s1", [("Can", "The dog is called Pamuk.")])  # a write is followed at this length
    assert searched(mem) == (256, 256)
    mem.set(vector_by_window={"0": 384})
    assert searched(mem) == (384, 384)
    mem.system.store.drop_caches()
    assert searched(mem) == (384, 384)
    mem.forget(ids=["s1:00000"])
    assert searched(mem) == (384, 384)
    mem.set(vector_by_window=768)
    assert searched(mem) == (768, 768)
    bob = mem.for_user("bob")
    bob.add_session("2026-09-17", TURNS[:2], sid="s1")
    mem.set(vector_by_window=STEPS)
    assert searched(mem) == (256, 256) and searched(bob) == (256, 256)
    mem.settings()["vector_by_window"]["0"] = 128  # a copy
    assert mem.settings()["vector_by_window"] == STEPS
    mem.close()


def test_two_tables_on_one_file(fake, tmp_path):
    path = str(tmp_path / "a.db")
    a = Archive.open(path, vector_by_window=512, warm_start="off")
    a.add_session("2026-09-16", TURNS, sid="s1")
    b = Archive.open(path, vector_by_window={"0": 128}, warm_start="off")
    assert searched(a) == (512, 512) and searched(b) == (128, 128)
    b.add_turns("s1", [("Can", "Which room?")])
    assert searched(a) == (512, 512) and searched(b) == (128, 128)
    assert {len(v) for v in vectors(path).values()} == {768}
    a.close()
    b.close()


def test_a_shorter_file_is_the_longest_searched(fake, tmp_path):
    path = str(tmp_path / "a.db")
    make(path, 256).close()
    mem = Archive.open(path, window=4096)
    assert mem.vector_length == 256 and searched(mem) == (256, 256)
    mem.close()


def test_other_embedders_ignore_it():
    mem = Archive.open(None, embedder="hashing", vector_by_window=128)
    mem.add_session("2026-09-16", TURNS, sid="s1")
    assert mem.vector_length is None
    before = mem.system.store.get_vector(mem.system.store.node_ids()[0])
    assert len(before) == HashingEmbedder().dim


@pytest.mark.parametrize("window", [4096, 8192, 32768])
def test_recall_as_a_file_stored_at_that_length(fake, tmp_path, window):
    make(tmp_path / "full.db").close()
    reindex(str(tmp_path / "full.db"), str(tmp_path / "short.db"), vector_size=256).close()
    out = []
    for name in ("full.db", "short.db"):
        mem = Archive.open(str(tmp_path / name), window=window, vector_by_window=256, no_match="flag")
        out.append([(mem.recall(q), mem.load(q), mem.last_match()) for q in
                    ("What is the dog called?", "When is the report due?", "Where is the flat?")])
        mem.close()
    assert out[0] == out[1]


def test_show_tells_the_length_used(fake, tmp_path):
    import contextlib
    import io

    path = str(tmp_path / "a.db")
    make(path).close()
    for window, size in (("4k", 768), ("8192", 256)):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert A.main(["show", "--db", path, "--window", window, "--set", "vector_by_window=0:768, 6k:256"]) == 0
        assert f"use {size} of the 768 stored numbers" in buf.getvalue()
        assert "vector_by_window" in buf.getvalue()
