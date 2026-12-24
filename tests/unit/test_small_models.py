"""Reranker level "tiny"; a hashing memory loads no model library.
Model-dependent checks skip when the model files are not on the machine."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_vb3_aio import A, AIOMemory, SettingError, raises  # noqa: E402

from archive import aio2  # noqa: E402

TURNS = [("Ada", "I adopted a cat named Miso yesterday."), ("Can", "What a lovely name for a cat.")]


class env:
    """Set environment variables for a block."""

    def __init__(self, **kv):
        self.kv, self.old = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = os.environ.get(k)
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_hashing_import_and_open_load_no_model_libraries():
    code = (
        "import sys\nfrom archive.vb3_aio import AIOMemory\n"
        "m = AIOMemory.open(None, embedder='hashing')\nm.add_session('2023-05-08', [('Ada', 'I adopted a cat.')])\n"
        "m.recall('cat?')\n"
        "bad = [x for x in ('onnxruntime', 'tokenizers', 'model2vec', 'huggingface_hub') if x in sys.modules]\n"
        "assert not bad, bad\nprint('ok')\n"
    )
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(root), "HF_HUB_OFFLINE": "1"})
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-400:]


def test_tiny_reranker_level_and_platform_file():
    assert aio2.onnx_file("tiny", "arm64") == "onnx/model_qint8_arm64.onnx"
    assert aio2.onnx_file("light", "aarch64") == "onnx/model_qint8_arm64.onnx"
    assert aio2.onnx_file("tiny", "x86_64") == aio2.onnx_file("light", "AMD64") == "onnx/model_quint8_avx2.onnx"
    assert aio2.onnx_file("heavy", "x86_64") == "onnx/model_int8.onnx"
    s, _ = A.resolve(None, {"reranker": "tiny"})
    p = aio2.plan(s)
    assert (p.level, p.pool, p.mode, p.setting) == ("tiny", 30, "rrf", "reranker_tiny_model")
    raises(SettingError, A.resolve, None, {"reranker": "tiniest"}, text="not one of")


def test_tiny_model_lookup_order_and_missing_error():
    with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as other:
        want = aio2.onnx_file("tiny")
        for d in (Path(home) / "tinybert-l2", Path(other)):
            (d / "onnx").mkdir(parents=True)
            (d / want).write_bytes(b"x")
            (d / "tokenizer.json").write_text("{}")
        with env(ARCHIVE_MODELS_DIR=home, ARCHIVE_RERANKER_TINY_DIR=None):
            s, _ = A.resolve(None, {"reranker": "tiny"})
            assert aio2.model_files(aio2.plan(s))[0] == str(Path(home) / "tinybert-l2" / want)  # models directory
            with env(ARCHIVE_RERANKER_TINY_DIR=other):  # environment variable wins
                assert aio2.model_files(aio2.plan(s))[0] == str(Path(other) / want)
            s, _ = A.resolve(None, {"reranker": "tiny", "reranker_tiny_model": other})  # setting wins
            assert aio2.model_files(aio2.plan(s))[0] == str(Path(other) / want)
        with env(ARCHIVE_MODELS_DIR=tempfile.mkdtemp(), ARCHIVE_RERANKER_TINY_DIR=None):
            s, _ = A.resolve(None, {"reranker": "tiny", "reranker_tiny_model": str(Path(home) / "nothing")})
            raises(SettingError, aio2.model_files, aio2.plan(s), text="python -m archive.models download tinybert-l2")


def test_tiny_reranker_real_model_runs():
    d = Path(os.environ.get("ARCHIVE_RERANKER_TINY_DIR") or aio2.DEFAULT_DIR["tiny"])
    if not (d / aio2.onnx_file("tiny")).is_file():
        print("skip (no TinyBERT)")
        return
    mem = AIOMemory.open(None, embedder="hashing", reranker="tiny", reranker_tiny_model=str(d))
    mem.add_session("2023-05-08", TURNS)
    assert "Miso" in mem.recall("What is the cat called?")
