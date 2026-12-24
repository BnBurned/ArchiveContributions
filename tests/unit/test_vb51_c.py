"""The `device` setting of the gemma embedder, with a faked onnxruntime (no model is loaded)."""

import threading
import time
import types
import warnings

import numpy as np
import pytest

from archive import vb3_aio as A
from archive.embed import device as dev
from archive.embed import gemma as G
from archive.embed.hashing import HashingEmbedder

CUDA, CPU = dev.CUDA_EP, dev.CPU_EP


class Ort:
    """onnxruntime stand-in. `fault` of the GPU session: None, "silent", "create", "nan",
    "differs" or "later" (fails after the probe)."""

    __version__ = "0"

    def __init__(self, have=(CPU,), fault=None, slow=CPU):
        self.have, self.fault, self.opened, self.slow = list(have), fault, [], slow

    def get_available_providers(self):
        return self.have

    def SessionOptions(self):
        return types.SimpleNamespace()

    def InferenceSession(self, path, opts, providers):
        first = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        gpu = first != CPU
        if gpu and self.fault == "create":
            raise RuntimeError("provider error")
        if gpu and self.fault == "silent":
            first = CPU
        self.opened.append(first)
        return Session(self, first, gpu)


class Session:
    def __init__(self, ort, provider, gpu):
        self.ort, self.provider, self.gpu, self.runs = ort, provider, gpu, 0

    def get_providers(self):
        return [self.provider]

    def get_inputs(self):
        return [types.SimpleNamespace(name=n) for n in ("input_ids", "attention_mask")]

    def run(self, _, feed):
        ids, mask = feed["input_ids"], feed["attention_mask"]
        self.runs += 1
        if self.provider == self.ort.slow:
            time.sleep(0.002)
        x = ids * mask
        out = np.stack([x.sum(1), (x * x).sum(1), mask.sum(1), np.ones(len(ids))], 1).astype(np.float32)
        if self.gpu and self.ort.fault == "nan":
            out[:] = np.nan
        if self.gpu and self.ort.fault == "differs":
            out = out[:, ::-1]
        if self.gpu and self.ort.fault == "later" and self.runs > 1:
            raise RuntimeError("out of memory")
        return [None, out]


class Tok:
    def encode_batch(self, texts):
        ids = [[1 + ord(c) % 7 for c in t] for t in texts]
        width = max(map(len, ids))
        return [types.SimpleNamespace(ids=i + [0] * (width - len(i)),
                                      attention_mask=[1] * len(i) + [0] * (width - len(i))) for i in ids]


def make(ort, device="cpu"):
    e = G.GemmaEmbedder.__new__(G.GemmaEmbedder)
    e._tok, e._ort, e._file, e._threads = Tok(), ort, G._onnx_file(G.Path("m")), None
    sess = dev.cpu_session(ort, e._file, None)
    e._inputs = {i.name for i in sess.get_inputs()}
    e._backend, e.batch_size, e.dim = (sess, "cpu"), 16, 4
    e.embedder_id = "embeddinggemma-300m@fake:4"
    e.set_device(device)
    return e


def warned(fn, *a):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = fn(*a)
    return out, [str(w.message) for w in seen]


def quiet(fn, *a):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn(*a)


TEXTS = ["a", "bb cat", "a longer text about the dog"]


@pytest.mark.parametrize("wish, used", [("auto", "cuda"), ("gpu", "cuda"), ("cpu", "cpu")])
def test_cuda_offered_and_working(wish, used):
    ort = Ort([CUDA, CPU])
    e = quiet(make, ort, wish)
    assert e.device == used
    np.testing.assert_allclose(e.embed(TEXTS), make(Ort()).embed(TEXTS), rtol=1e-6)


def test_auto_takes_the_faster_device_and_gpu_is_an_order():
    assert quiet(make, Ort([CUDA, CPU], slow=CUDA), "auto").device == "cpu"
    assert quiet(make, Ort([CUDA, CPU], slow=CUDA), "gpu").device == "cuda"


@pytest.mark.parametrize("fault", ["silent", "create", "nan", "differs"])
def test_bad_gpu_session_falls_back_with_a_warning(fault):
    e, said = warned(make, Ort([CUDA, CPU], fault), "auto")
    assert len(said) == 1 and "using the CPU" in said[0]
    assert e.device == "cpu" and np.isfinite(e.embed(TEXTS)).all()


def test_gpu_error_after_the_probe_redoes_the_batch_on_the_cpu():
    e = make(Ort([CUDA, CPU], "later"), "gpu")
    got, said = warned(e.embed, TEXTS)
    assert len(said) == 1 and "out of memory" in said[0]
    assert e.device == "cpu"
    np.testing.assert_array_equal(got, make(Ort()).embed(TEXTS))


@pytest.mark.parametrize("have", [[CPU], ["CoreMLExecutionProvider", CPU]])
def test_no_cuda_means_the_cpu_and_gpu_says_so(have):
    ort = Ort(have)
    assert quiet(make, ort, "auto").device == "cpu" and len(ort.opened) == 1
    e, said = warned(make, Ort(have), "gpu")
    assert e.device == "cpu" and len(said) == 1


def test_unknown_value():
    with pytest.raises(A.SettingError):
        A.resolve(None, {"device": "cuda"})
    with pytest.raises(G.ConfigError):
        make(Ort(), "tpu")


def test_device_is_no_index_setting_and_no_preset_difference():
    for wish in dev.DEVICES:
        s = A.resolve("gemma", {"device": wish})[0]
        assert A._pinned_and_base("gemma", {"device": wish}, s)[1] == "gemma"
    assert A.SWITCHES["device"].when == "instant" and "device" not in A.INDEX_KEYS


def fake_gemma(monkeypatch, ort):
    made = []

    def get(name, **kw):
        if name != "gemma":
            return HashingEmbedder(dim=32)
        made.append(make(ort, kw.get("device", "cpu")))
        return made[-1]

    monkeypatch.setattr(A, "get_embedder", get)
    return made


def test_open_and_set_reload_all_views(monkeypatch):
    made = fake_gemma(monkeypatch, Ort([CUDA, CPU]))
    mem = A.AIOMemory.open(None, config="gemma")
    other = mem.for_user("can")
    assert mem.system.embedder.device == "cuda"
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday.")])
    before = mem.recall("cat?")
    mem.set(device="cpu")
    assert mem.settings()["device"] == other.settings()["device"] == "cpu"
    assert other.system.embedder.device == mem.system.tools.embedder.device == "cpu"
    assert mem.recall("cat?") == before
    mem.set(device="gpu")
    assert other.system.limbo.embedder.device == "cuda" and len(made) == 1
    mem.close()


def test_a_failing_reload_changes_nothing(monkeypatch):
    made = fake_gemma(monkeypatch, Ort())
    mem = A.AIOMemory.open(None, config="gemma")

    def broken(wish):
        raise RuntimeError("file gone")

    made[0].prepare_device = broken
    with pytest.raises(RuntimeError):
        mem.set(device="cpu", speaker_prior=False)
    assert mem.settings()["device"] == "auto" and mem.settings()["speaker_prior"]
    assert not mem._family.warming
    mem.close()


def test_a_slow_reload_does_not_time_out_other_threads(monkeypatch, tmp_path):
    made = fake_gemma(monkeypatch, Ort([CUDA, CPU]))
    mem = A.AIOMemory.open(str(tmp_path / "m.sqlite3"), embedder="gemma", device="cpu", lock_timeout=0.05)
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday.")])
    loading, real, got = threading.Event(), made[0].prepare_device, []

    def slow(wish):
        loading.set()
        time.sleep(0.3)
        return real(wish)

    def ask():
        loading.wait(5)
        try:
            got.append(mem.recall("cat?"))
        except Exception as exc:
            got.append(exc)

    made[0].prepare_device = slow
    t = threading.Thread(target=ask)
    t.start()
    mem.set(device="auto")
    t.join(5)
    assert got and isinstance(got[0], str), got
    mem.close()


def test_other_embedders_ignore_it():
    mem = A.AIOMemory.open(None, embedder="hashing", device="gpu")
    mem.set(device="cpu")
    assert mem.settings()["device"] == "cpu"
    mem.close()
