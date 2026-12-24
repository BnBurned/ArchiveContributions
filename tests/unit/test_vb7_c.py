"""device="mlx": EmbeddingGemma on the Apple GPU. Model tests are skipped without mlx, Apple
silicon or the gemma-8 folder; the rest runs everywhere."""

import threading
import types
import warnings

import numpy as np
import pytest

from archive.embed import device as dev
from archive.embed import mlx_gemma
from archive.errors import ConfigError

NO_GPU = types.SimpleNamespace(get_available_providers=lambda: [dev.CPU_EP])
TEXTS = [
    "ok",
    "When did we move the review meeting?",
    "Toplantı salıya alındı, raporu cuma gününe kadar göndermem gerekiyor.",
    "The night train was late, so we walked from the harbour to the hostel. " * 45,  # over 512 tokens
]
_loaded: list = []


def _machine(monkeypatch, *, apple=True, mlx=True):
    """Fake what "auto" looks at."""
    monkeypatch.setattr(dev.sys, "platform", "darwin" if apple else "linux")
    monkeypatch.setattr(dev.platform, "machine", lambda: "arm64" if apple else "x86_64")
    monkeypatch.setattr(dev.importlib.util, "find_spec", lambda name: object() if mlx else None)


@pytest.mark.parametrize("apple, mlx, bits, used", [
    (True, True, 32, "mlx"), (True, True, 8, "cpu"), (True, False, 32, "cpu"),
    (True, False, 8, "cpu"), (False, True, 32, "cpu"), (False, True, 8, "cpu"),
])
def test_auto_without_cuda(monkeypatch, apple, mlx, bits, used):
    _machine(monkeypatch, apple=apple, mlx=mlx)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no mlx is no news
        assert dev.kind_for(NO_GPU, "auto", bits) == used
        assert dev.kind_for(NO_GPU, "cpu", bits) == "cpu"


@pytest.mark.parametrize("bits", [8, 32])
def test_auto_tries_cuda_as_before(monkeypatch, bits):
    _machine(monkeypatch, apple=False)
    cuda = types.SimpleNamespace(get_available_providers=lambda: [dev.CUDA_EP, dev.CPU_EP])
    assert dev.kind_for(cuda, "auto", bits) == "cuda"


@pytest.mark.parametrize("bits", [8, 32])
def test_mlx_and_gpu_mean_what_they_say(monkeypatch, bits):
    monkeypatch.setattr(mlx_gemma, "unavailable", lambda: None)
    assert dev.kind_for(NO_GPU, "mlx", bits) == "mlx"
    _machine(monkeypatch)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert dev.kind_for(NO_GPU, "gpu", bits) == "cpu"  # "gpu" is NVIDIA
    assert len(seen) == 1


def test_without_mlx_the_cpu_is_used_with_a_warning(monkeypatch):
    monkeypatch.setattr(mlx_gemma, "unavailable", lambda: "No module named 'mlx'")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert dev.kind_for(NO_GPU, "mlx") == "cpu"
    assert "mlx" in str(seen[0].message)


def test_unknown_device_is_refused():
    with pytest.raises(ConfigError):
        dev.check_wish("metal")


def _model():
    """(CPU embedder, MLX embedder), loaded once; skips when that cannot work here."""
    why = mlx_gemma.unavailable()
    if why:
        pytest.skip(why)
    if not _loaded:
        from archive.embed.gemma import GemmaEmbedder

        try:
            cpu = GemmaEmbedder(device="cpu")
        except ConfigError as exc:
            pytest.skip(str(exc))
        gpu = GemmaEmbedder(device="mlx")
        _loaded.extend((cpu, gpu))
    assert _loaded[1].device == "mlx"
    return _loaded


def test_vectors_match_the_cpu():
    cpu, gpu = _model()
    assert gpu.embedder_id == cpu.embedder_id
    for method in ("embed", "embed_query"):
        a, b = getattr(cpu, method)(TEXTS), getattr(gpu, method)(TEXTS)
        assert b.dtype == np.float32 and b.shape == a.shape
        assert (a * b).sum(1).min() > 0.998  # very short texts differ most (CPU int8 activations)


def test_a_vector_does_not_depend_on_its_batch():
    _, gpu = _model()
    texts = TEXTS * 9  # more than one GPU batch, mixed lengths
    together = gpu.embed(texts)
    for i, text in enumerate(TEXTS):
        alone = gpu.embed([text])[0]
        assert alone @ together[i] > 0.9999 and alone @ together[-len(TEXTS) + i] > 0.9999


def test_threads_and_gpu_memory():
    _, gpu = _model()
    import mlx.core as mx

    want = gpu.embed(TEXTS[:3])
    held = mx.get_active_memory()
    errors = []

    def work(seed):
        try:
            for i in range(8):
                gpu.embed(["word " * (seed * 7 + i * 13 + 1)])
                assert (gpu.embed(TEXTS[:3]) * want).sum(1).min() > 0.9999
        except Exception as exc:  # shown by the assert below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and gpu.device == "mlx"
    # weights and buffers still in flight, not one batch kept per call
    assert mx.get_active_memory() - held < 256 * 2**20
    assert mx.get_cache_memory() <= 1.1 * mlx_gemma.CACHE_LIMIT  # MLX trims lazily


def test_failed_probe_and_failed_run_fall_back_to_the_cpu(monkeypatch):
    cpu, gpu = _model()
    want = cpu.embed_query(TEXTS[:2])

    def broken(*_):
        raise RuntimeError("boom")

    monkeypatch.setattr(dev, "mlx_session", broken)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        assert cpu.prepare_device("mlx") is None
    assert cpu.device == "cpu" and "boom" in str(seen[0].message)

    monkeypatch.setattr(gpu, "_backend", (types.SimpleNamespace(run=broken), "mlx"))
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert (gpu.embed_query(TEXTS[:2]) * want).sum(1).min() > 0.9999
    assert gpu.device == "cpu"


def test_a_memory_opens_and_answers_with_mlx(tmp_path):
    _model()
    from archive.vb7 import Archive

    mem = Archive.open(tmp_path / "m.db", window=4096, config={"device": "mlx"})
    try:
        assert mem.system.embedder.device == "mlx"
        ids = mem.add_session("2026-03-02", [("user", "The dentist appointment is on Friday at ten.")])
        assert set(ids) <= set(mem.load("When is the dentist?"))
    finally:
        mem.close()


def test_a_32_bit_embedder_takes_mlx_under_auto():
    _model()
    from archive.embed.gemma import GemmaEmbedder

    try:
        emb = GemmaEmbedder(device="cpu", bits=32)
    except ConfigError as exc:
        pytest.skip(str(exc))
    want = emb.embed_query(TEXTS[:2])
    emb.set_device("auto")
    assert emb.device == "mlx"
    assert (emb.embed_query(TEXTS[:2]) * want).sum(1).min() > 0.9999
