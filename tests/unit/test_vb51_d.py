"""gemma_bits: the converter, the lookup of converted folders and the setting, on a tiny fake
EmbeddingGemma (same node names and file layout as the real export)."""

import io
import json
import shutil
import sqlite3
import sys
import warnings
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pytest

from archive import modelhome as mh
from archive import models as M
from archive import quantize as Q
from archive import resources as R
from archive import vb3_aio as A
from archive.embed import gemma as G
from archive.errors import ConfigError, EmbedderMismatch
from archive.vb7 import reindex

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
tokenizers = pytest.importorskip("tokenizers")

DIM, VOCAB = 128, 200
Q_ID = "embeddinggemma-300m@5090578"


def _fake_source(root):
    from onnx import TensorProto as T
    from onnx import helper as h
    from onnx import numpy_helper as nh
    from tokenizers import models, pre_tokenizers

    (root / "onnx").mkdir(parents=True)
    words = ["<pad>", "<unk>", *(f"w{i}" for i in range(VOCAB - 2))]
    tok = tokenizers.Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 64}))
    (root / "special_tokens_map.json").write_text(json.dumps({"pad_token": "<pad>"}))
    (root / "config.json").write_text("{}")
    rng = np.random.default_rng(1)
    table = rng.standard_normal((VOCAB, DIM)).astype(np.float32)
    weight = (rng.standard_normal((DIM, DIM)) / 8 + np.eye(DIM)).astype(np.float32)
    nodes = [
        h.make_node("Gather", ["model.embed_tokens.weight", "input_ids"], ["x"]),
        h.make_node("MatMul", ["x", "w"], ["hidden"], name="dense"),
        h.make_node("ReduceMean", ["hidden"], ["pooled"], axes=[1], keepdims=0),
    ]
    graph = h.make_graph(
        nodes, "fake",
        [h.make_tensor_value_info(n, T.INT64, ["b", "s"]) for n in ("input_ids", "attention_mask")],
        [h.make_tensor_value_info("hidden", T.FLOAT, ["b", "s", DIM]),
         h.make_tensor_value_info("pooled", T.FLOAT, ["b", DIM])],
        [nh.from_array(table, "model.embed_tokens.weight"), nh.from_array(weight, "w")])
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)])
    model.ir_version = 9
    onnx.save_model(model, str(root / "onnx" / "model.onnx"), save_as_external_data=True,
                    location="model.onnx_data", size_threshold=1024)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A models directory with the fake 32-bit model as "gemma"; nothing else is found."""
    root = tmp_path / "models"
    for name in ("gemma", *mh.CONVERTED):
        monkeypatch.delenv(mh.env_name(name), raising=False)
    monkeypatch.setenv(mh.ENV_MODELS_DIR, str(root))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-hf"))
    monkeypatch.setattr(mh, "SHIPPED_DIR", tmp_path / "shipped")
    _fake_source(root / "gemma")
    return root


def build(**kw):
    return Q.quantize(out=lambda *_: None, **kw)


def raises(exc, fn, *a, text="", **kw):
    with pytest.raises(exc) as e:
        fn(*a, **kw)
    assert text in str(e.value), e.value
    return e.value


def content(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


TURNS = [("Ada", "w1 w2 w3 meeting"), ("Can", "w4 w5 w6 marathon")]


# ------------------------------------------------------------ converter
def test_builds_a_self_contained_folder_that_works_without_the_source_or_onnx(home, monkeypatch):
    p = build()
    assert p == home / "gemma-8"
    assert set(content(p)) == {*G.FILES, "NOTICE.txt", mh.MARKER, *mh.LICENSE_FILES}
    assert not any(f.is_symlink() for f in p.rglob("*"))
    notice = (p / "NOTICE.txt").read_text()
    assert G.REVISION in notice and G.REPO in notice
    assert ("Gemma is provided under and subject to the Gemma Terms of Use found at "
            "gemma.ai/resources/terms") in notice
    assert notice.startswith("MODIFIED MODEL") and "converted to 8 bit by the Archive project" in notice
    assert "Section 3.2" in notice and "gemma.ai/resources/prohibited-use/" in notice
    shutil.rmtree(home / "gemma")
    monkeypatch.setitem(sys.modules, "onnx", None)
    e = G.GemmaEmbedder(bits=8)
    assert e.embedder_id == f"{Q_ID}-q8:{DIM}"
    assert np.isfinite(e.embed(["w1 w2"])).all() and e.embed_query(["w3"]).shape == (1, DIM)


def test_reads_a_source_of_symlinks_and_gives_the_same_bytes_again(home, tmp_path):
    first = content(build())
    blobs, source = tmp_path / "blobs", home / "gemma"
    blobs.mkdir()
    for i, f in enumerate(G.FILES):
        (source / f).rename(blobs / str(i))
        (source / f).symlink_to(blobs / str(i))
    assert content(build(force=True)) == first
    assert sorted(p.name for p in home.iterdir()) == ["gemma", "gemma-8"]  # no temporary folder left


def test_refuses_to_overwrite_and_leaves_nothing_half_done(home, monkeypatch):
    target = build()
    before = content(target)
    raises(ConfigError, build, text="--force")

    def stop(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(Q, "check", stop)
    with pytest.raises(KeyboardInterrupt):
        build(force=True)
    target.rename(home / "kept")
    with pytest.raises(KeyboardInterrupt):
        build()
    assert not target.exists()
    (home / "kept").rename(target)
    assert sorted(p.name for p in home.iterdir()) == ["gemma", "gemma-8"]
    assert content(target) == before


def test_a_failed_overwrite_keeps_the_old_folder(home, monkeypatch):
    target = build()
    before = content(target)
    rename = Q.os.rename

    def fail(src, dst):
        if ".tmp-" in str(src) and not str(src).endswith(".old"):
            raise OSError("disk says no")
        rename(src, dst)

    monkeypatch.setattr(Q.os, "rename", fail)
    raises(ConfigError, build, force=True, text="disk says no")
    assert sorted(p.name for p in home.iterdir()) == ["gemma", "gemma-8"]
    assert content(target) == before


def test_a_model_that_differs_too_much_is_not_written(home, monkeypatch):
    monkeypatch.setattr(Q, "MIN_COSINE", 1.01)
    raises(ConfigError, build, text="differs too much")
    assert [p.name for p in home.iterdir()] == ["gemma"]


def test_missing_onnx_is_said_clearly(home, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx", None)
    raises(ConfigError, build, text="pip install onnx")


# ------------------------------------------------------------ lookup and commands
def test_lookup_models_directory_then_shipped_folder(home, tmp_path):
    e = raises(ConfigError, G.GemmaEmbedder, bits=8, text="python -m archive.models quantize gemma 8")
    assert "python -m archive.models download gemma" in str(e)  # the source of the 8 bit model
    assert M.locate("gemma-8") == ("absent", None) and not R._present("gemma-8")
    build()
    assert M.locate("gemma-8") == ("models-dir", home / "gemma-8")
    mh.SHIPPED_DIR.mkdir()
    (home / "gemma-8").rename(mh.SHIPPED_DIR / "gemma-8")
    shutil.rmtree(home / "gemma")
    assert M.locate("gemma-8") == ("package", mh.SHIPPED_DIR / "gemma-8")
    assert G.GemmaEmbedder(bits=8).dim == DIM and R._present("gemma-8")


def test_a_folder_of_another_precision_is_refused(home):
    eight = build()
    raises(ConfigError, G.GemmaEmbedder, eight, bits=32, text="holds the 8 bit model")
    raises(ConfigError, G.GemmaEmbedder, eight, bits=4, text="must be 32 or 8")
    raises(ConfigError, G.GemmaEmbedder, home / "gemma", text="holds the 32 bit model")


def cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = M.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def test_models_commands(home):
    assert cli("quantize", "gemma")[0] == 0
    code, _, err = cli("quantize", "gemma", "8")
    assert code == 2 and "--force" in err
    code, out, _ = cli("list")
    lines = {ln.split()[0]: ln for ln in out.splitlines()[1:]}
    assert code == 0 and "present (models" in lines["gemma-8"] and "gemma-4" not in lines and "gemma-16" not in lines
    assert cli("status", "--verify")[0] == 0 and cli("path", "gemma-8")[0] == 0
    code, _, err = cli("download", "gemma-8")
    assert code == 2 and "quantize" in err
    assert cli("remove", "gemma-8", "--yes")[0] == 0
    assert not (home / "gemma-8").exists() and (home / "gemma").exists()
    code, _, err = cli("path", "gemma-8")
    assert code == 1 and "quantize gemma 8" in err


# ------------------------------------------------------------ the setting
def test_values():
    for bits in (32, 8):
        assert A.resolve(None, {"gemma_bits": bits})[0]["gemma_bits"] == bits
    for bad in (16, 4, "8", True, 8.5):
        raises(ConfigError, A.resolve, None, {"gemma_bits": bad}, text="gemma_bits")
    assert A._parse_assign("gemma_bits=8") == ("gemma_bits", 8)


def meta(path):
    return A.read_index_meta(str(path))


def test_a_file_keeps_its_precision_and_never_mixes(home, tmp_path):
    build()
    old, new = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    mem = A.AIOMemory.open(old, config="gemma", gemma_bits=32)
    mem.add_session("2026-01-01", TURNS)
    assert mem.system.embedder.embedder_id == f"{Q_ID}:{DIM}" and meta(old)["gemma_bits"] == 32
    q8 = mem.reindex(new, gemma_bits=8)
    mem.close()
    assert q8.system.embedder.embedder_id == f"{Q_ID}-q8:{DIM}" and meta(new)["gemma_bits"] == 8
    q8.close()
    again = A.AIOMemory.open(new)  # the file says which precision
    assert again.settings()["gemma_bits"] == 8 and "meeting" in again.recall("w1 meeting")
    raises(EmbedderMismatch, again.set, gemma_bits=32, text="reindex")
    back = again.reindex(str(tmp_path / "c.db"), gemma_bits=32)
    assert back.system.embedder.embedder_id == f"{Q_ID}:{DIM}"
    back.close()
    again.close()
    for path, bits, have in ((new, 32, 8), (old, 8, 32)):
        e = raises(EmbedderMismatch, A.AIOMemory.open, path, gemma_bits=bits, text="reindex")
        assert f"gemma_bits={have}, not {bits}" in str(e)
    A.AIOMemory.open(old, gemma_bits=32).close()


@pytest.mark.parametrize("saved", [True, False])  # False: a 32-bit file without a saved precision
def test_a_32_bit_file_converts_to_8_bit_without_the_32_bit_model(home, tmp_path, saved):
    build()
    old, new = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    mem = A.AIOMemory.open(old, config="gemma", gemma_bits=32)
    mem.add_session("2026-01-01", TURNS)
    mem.close()
    if not saved:
        index = meta(old)
        del index["gemma_bits"]
        db = sqlite3.connect(old)
        db.execute("UPDATE meta SET value=? WHERE key='aio_index'", (json.dumps(index),))
        db.commit()
        db.close()
    shutil.rmtree(home / "gemma")
    before = (tmp_path / "a.db").read_bytes()
    e = raises(A.SettingError, A.AIOMemory.open, old, text="32 bit gemma")
    assert "python -m archive.models download gemma" in str(e) and "gemma_bits=8" in str(e)
    mem = reindex(old, new, gemma_bits=8)
    assert mem.system.embedder.embedder_id == f"{Q_ID}-q8:{DIM}" and meta(new)["gemma_bits"] == 8
    assert "meeting" in mem.recall("w1 meeting")
    mem.close()
    assert (tmp_path / "a.db").read_bytes() == before


def test_the_store_itself_refuses_another_precision(home, tmp_path):
    from archive.ltm.sqlite_store import SQLiteLTM

    build()
    path = str(tmp_path / "a.db")
    SQLiteLTM(path, G.GemmaEmbedder(bits=32).embedder_id).close()
    e = raises(EmbedderMismatch, SQLiteLTM, path, G.GemmaEmbedder().embedder_id)
    assert f"{Q_ID}:" in str(e) and f"{Q_ID}-q8:" in str(e)


def test_other_embedders_ignore_it(tmp_path):
    path = str(tmp_path / "h.db")
    A.AIOMemory.open(path, embedder="hashing", gemma_bits=8).close()
    assert "gemma_bits" not in meta(path)
    A.AIOMemory.open(path, gemma_bits=32).close()


def test_preset_identity_and_autopreset_with_only_a_converted_model(home):
    build()
    shutil.rmtree(home / "gemma")
    mem = A.AIOMemory.open(None, config="gemma", gemma_bits=8, autopreset="rules", max_ram_mb=100_000)
    assert mem._base_name == A.AIOMemory.open(None, config="gemma", gemma_bits=8)._base_name is not None
    assert "gemma" in mem._router.allowed
    assert mem._router.allowed["gemma"].settings["gemma_bits"] == 8
    mem.add_session("2026-01-01", TURNS)
    assert "meeting" in mem.recall("w1 meeting")
    auto = A.AIOMemory.open(None, config="auto", gemma_bits=8, max_ram_mb=100_000,
                            autopreset_allow="gemma")
    assert auto.system.embedder.embedder_id == f"{Q_ID}-q8:{DIM}"


def test_eval_cache_keys_by_precision(home, tmp_path, monkeypatch):
    from evals import embed_cache

    build()
    keys = []
    for bits in (32, 8):
        monkeypatch.setattr(embed_cache, "get_embedder", lambda name, b=bits: G.GemmaEmbedder(bits=b))
        keys.append(embed_cache.CachedEmbedder("gemma", str(tmp_path / "c.db"))._key("w1"))
    assert keys[0] != keys[1]
