"""autopreset: off = fixed settings, rules, bans, limits with faked resources, missing models,
no network on open, no settings left behind. A hashing embedder stands in for gemma."""
import json
import os
import random
import socket
import sys
import tempfile
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_small_models import env  # noqa: E402
from test_vb3_aio import Q, Q2, A, AIOMemory, SettingError, build, corpus, raises, sig  # noqa: E402

from archive import autopreset as AP, modelhome as mh, resources as R  # noqa: E402
from archive.embed.hashing import HashingEmbedder  # noqa: E402
from archive.errors import ConfigError  # noqa: E402

TEMPORAL_Q = "When did Ada move to the flat near the harbour?"


def fill(mem):
    for k, (d, t) in enumerate(corpus()):
        mem.add_session(d, t, sid=f"s{k:03d}")
    return mem


@pytest.fixture
def gemma(monkeypatch):
    """gemma = a hashing embedder (no model needed); its files count as present."""
    real, present = A.get_embedder, R._present
    monkeypatch.setattr(A, "get_embedder", lambda n, **k: HashingEmbedder(dim=128) if n == "gemma" else real(n, **k))
    monkeypatch.setattr(R, "_present", lambda m: True if m.startswith("gemma") else present(m))


def gm(**kw):
    """A memory opened with the preset "gemma" (under the `gemma` fixture)."""
    kw.setdefault("window", 4096)
    return fill(AIOMemory.open(None, config="gemma", **kw))


def res(total=16000.0, avail=8000.0):
    return R.Resources(total, avail, None, 8, 50000.0, "test", [])


GEMMA_INDEX = {"embedder": "gemma", "context_index": "off", "split_long_turns": True, "gemma_bits": 8}
CAL = {"machine": R.machine_name(), "cores": os.cpu_count(), "entries": {
    "gemma|off": {"ram_mb": 2400, "latency_ms": 3}, "gemma|light": {"ram_mb": 2600, "latency_ms": 75},
    "hashing|off": {"ram_mb": 44, "latency_ms": 2.5}, "hashing|off|dates": {"ram_mb": 50, "latency_ms": 20}}}


# ------------------------------------------------------------------- off
def test_off_is_the_fixed_memory_and_attaches_nothing():
    a, b = build(), fill(AIOMemory.open(None, embedder="hashing", window=4096, autopreset="off"))
    assert b._router is None
    for q in (Q, Q2, TEMPORAL_Q):
        assert sig(a, q) == sig(b, q) and a.recall(q) == b.recall(q)
    assert b.last_route() is None
    assert A.DEFAULTS["autopreset"] == "off"


def test_switching_on_and_off_again_restores_the_exact_results(gemma):
    mem = gm()
    base = [(sig(mem, q), mem.recall(q)) for q in (Q, TEMPORAL_Q)]
    mem.set(autopreset="rules")
    assert mem._router is not None and mem.last_route() is None
    mem.load(Q)
    assert mem.last_route()["preset"] in ("gemma", "group_chat")
    mem.set(autopreset="off")
    assert mem._router is None and mem.last_route() is None
    assert [(sig(mem, q), mem.recall(q)) for q in (Q, TEMPORAL_Q)] == base


def test_routing_leaves_no_altered_settings_behind(gemma):
    mem = gm(autopreset="rules")
    lim = mem.system.limbo
    keep = (lim.config, lim.compact_cfg, lim.cross_encoder, mem.settings())
    for q in (Q, TEMPORAL_Q, Q2):
        mem.load(q)
    assert (lim.config, lim.compact_cfg, lim.cross_encoder, mem.settings()) == keep
    orig = mem.system.start_task
    mem.system.start_task = lambda q: (_ for _ in ()).throw(RuntimeError("boom"))  # even when the search fails
    raises(RuntimeError, mem.load, Q, text="boom")
    mem.system.start_task = orig
    assert (lim.config, lim.compact_cfg, lim.cross_encoder) == keep[:3]


# ------------------------------------------------------------------- the rules
def allowed_for(index=GEMMA_INDEX, ban=(), allow=(), r=None, cal=CAL, **lim):
    ok, rej = AP.evaluate(index, {}, AP.Limits(lim.get("ram", 0), lim.get("ms", 0), tuple(allow), tuple(ban)),
                          r or res(), calibration=cal, probe_models=False)
    return ok, rej


def pick(question, window, ok, own="gemma", speakers=None):
    return AP.choose(AP.features(question, window, speakers), ok, own)


def test_rules_by_temporal_wording_window_inference_and_speakers():
    ok, _ = allowed_for()
    assert pick(TEMPORAL_Q, 4096, ok)[0] == "gemma"  # it resolves dates already
    assert pick(TEMPORAL_Q, 4096, ok, own="compact")[0] == "compact"
    assert pick(Q, 16384, ok)[0] == "max_recall_16k"
    assert pick(TEMPORAL_Q, 16384, ok)[0] == "temporal"
    assert pick("Would Ada like hiking?", 4096, ok)[0] == "inference"
    assert pick(Q, 4096, ok, speakers={"a", "b", "c"})[0] == "group_chat"
    assert pick(Q, 4096, ok, speakers={"a", "b"})[0] == "gemma"  # no rule: the memory's own
    f = AP.features(TEMPORAL_Q, 8192, {"Ada", "Can"})
    assert f.temporal and not f.inference and f.speakers == 2


def test_every_rule_has_a_reason_and_only_known_presets():
    for r in AP.RULES:
        assert r.text and all(p in A.PRESETS for p in r.prefer), r.name


def test_bans_are_absolute_in_rules_fallback_and_choice():
    rnd = random.Random(1)
    ban = ("compact", "gemma", "temporal")
    ok, rej = allowed_for(ban=ban)
    assert not set(ban) & set(ok) and all("banned" in rej[b] for b in ban)
    qs = [Q, Q2, TEMPORAL_Q, "Would Ada like hiking?", "Who moved?"]
    for _ in range(300):
        name, _ = pick(rnd.choice(qs), rnd.choice([4096, 8192, 16384]), ok, own="compact",
                       speakers=rnd.choice([None, {"user", "assistant"}, {"a", "b", "c"}]))
        assert name not in ban
    only = allowed_for(allow=("max_recall",))[0]  # allow list
    assert list(only) == ["max_recall"]
    assert raises(AP.AutopresetError, AP.choose, AP.features(Q, 4096, None), {}, "gemma", text="is usable")


def test_ban_of_everything_is_an_explicit_error_at_open_and_on_set(gemma):
    raises(AP.AutopresetError, AIOMemory.open, None, config="gemma", autopreset="rules", autopreset_allow="gemma",
           autopreset_ban="gemma", text="banned")
    mem = gm(autopreset="rules", autopreset_allow="gemma")
    raises(AP.AutopresetError, mem.set, autopreset_ban="gemma", text="banned")
    assert mem.settings()["autopreset_ban"] == "" and mem.load(Q)  # nothing changed
    raises(SettingError, mem.set, autopreset_ban="no_such_preset", text="unknown preset")
    raises(SettingError, AIOMemory.open, None, config="gemma", autopreset_allow="x,gemma", text="unknown preset")


# ------------------------------------------------------------------- limits
def test_limits_with_faked_resources():
    ok, rej = allowed_for(r=res(avail=500))  # 500 MB free: the 2.4 GB profile does not fit
    assert "not enough free RAM" in rej["compact"] and "[measured]" in rej["compact"]
    ok, rej = allowed_for(ram=1000)  # hard limit, free RAM large
    assert "max_ram_mb" in rej["compact"] and "compact" not in ok
    ok, rej = allowed_for(ms=50)  # precise (light reranker) is slower than 50 ms
    assert "max_latency_ms" in rej["precise"] and "compact" in ok
    ok, rej = allowed_for(ms=10)  # date resolution costs more than 10 ms
    assert "compact" not in ok and "max_latency_ms" in rej["compact"]
    ok, rej = allowed_for()
    assert "precise" in ok


def test_unknown_ram_is_not_unlimited_and_is_reported():
    unknown = R.Resources(None, None, None, 4, None, "x", ["RAM unknown: not treated as unlimited"])
    assert not unknown.ram_known and unknown.ram_budget_mb() is None
    ok, rej = allowed_for(r=unknown)
    assert "RAM unknown" in rej["compact"] and "max_ram_mb" in rej["compact"]
    small = {**CAL, "entries": {**CAL["entries"], "gemma|off": {"ram_mb": 60, "latency_ms": 3}}}
    ok, _ = allowed_for(r=unknown, cal=small)
    assert "compact" in ok  # small enough to be safe
    ok, _ = allowed_for(r=unknown, ram=4000)  # the user states a limit: it is checked
    assert "compact" in ok


def test_loaded_embedder_is_not_counted_twice():
    ok, rej = AP.evaluate(GEMMA_INDEX, {}, AP.Limits(), res(avail=900), loaded_embedder="gemma",
                          calibration=CAL, probe_models=False)
    assert "compact" in ok and "precise" in ok  # only the reranker's increment (~200 MB) has to fit
    ok, rej = AP.evaluate(GEMMA_INDEX, {}, AP.Limits(), res(avail=900), calibration=CAL, probe_models=False)
    assert "compact" not in ok


def test_resource_detection_linux_macos_unknown_and_cgroup():
    import platform

    files = {"/proc/meminfo": "MemTotal:       8000000 kB\nMemAvailable:   4000000 kB\n",
             "/sys/fs/cgroup/memory.max": "1073741824\n", "/sys/fs/cgroup/memory.current": "268435456\n"}
    real_read, real_sys = R._read, platform.system
    try:
        R._read = lambda p: files.get(p)
        platform.system = lambda: "Linux"
        r = R.detect()
        assert abs(r.total_mb - 7812.5) < 1 and abs(r.available_mb - 768) < 1 and abs(r.limit_mb - 1024) < 1  # cgroup wins
        files["/sys/fs/cgroup/memory.max"] = "max\n"
        r = R.detect()
        assert abs(r.available_mb - 3906.25) < 1 and r.limit_mb is None
        platform.system = lambda: "Plan9"
        r = R.detect()
        assert not r.ram_known and any("bilinmiyor" in n for n in r.notes)
    finally:
        R._read, platform.system = real_read, real_sys
    r = R.detect()  # this machine
    assert r.cores and r.machine


def test_measured_values_come_first_and_other_machines_are_not_trusted():
    n = R.need_for("gemma", "off", calibration=CAL)
    assert (n.ram_mb, n.source) == (2400, "measured") and not n.estimated
    other = {**CAL, "machine": "Baska Cip (Linux x86_64, 2 cores)"}
    n = R.need_for("gemma", "off", calibration=other)
    assert n.source.startswith("measured (reference")  # the reference file, not the foreign calibration
    n = R.need_for("gemma-32", "tiny", calibration={})
    assert n.source in ("composed", "estimated")


def test_calibrate_measures_and_saves_for_this_machine():
    with tempfile.TemporaryDirectory() as d, env(ARCHIVE_CALIBRATION=str(Path(d) / "c.json"), ARCHIVE_MODELS_DIR=d):
        out = R.calibrate(progress=lambda *a: None, only=["hashing|off"])
        saved = json.loads((Path(d) / "c.json").read_text())
        e = saved["entries"]["hashing|off"]
        assert e["ram_mb"] > 10 and e["latency_ms"] > 0 and saved["machine"] == R.machine_name() == out["machine"]
        n = R.need_for("hashing", "off")
        assert n.source == "measured" and n.ram_mb == e["ram_mb"]


# ------------------------------------------------------------- missing models
def test_missing_models_are_rejected_with_the_download_command(monkeypatch):
    monkeypatch.setattr(R, "_present", lambda m: False)
    ok, rej = AP.evaluate(GEMMA_INDEX, {}, AP.Limits(), res(), calibration=CAL)
    assert not ok and "python -m archive.models quantize gemma 8" in rej["gemma"]
    ok, rej = AP.evaluate({**GEMMA_INDEX, "gemma_bits": 32}, {}, AP.Limits(), res(), calibration=CAL)
    assert not ok and "python -m archive.models download gemma" in rej["gemma"]


def test_explain_cli_and_status_cli(gemma):
    import contextlib
    import io

    for argv in (["status"], ["explain", TEMPORAL_Q, "--config", "gemma"]):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert AP.main(argv) == 0
        text = buf.getvalue()
        assert ("Chosen:" in text) if argv[0] == "explain" else "preset" in text
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert AP.main(["explain", Q, "--allow", "gemma", "--ban", "gemma"]) == 2
    assert "error" in err.getvalue()


# --------------------------------------------------------------- no network
class no_network:
    def __enter__(self):
        self.c, self.cc = socket.socket.connect, socket.create_connection
        self.hits = []

        def boom(*a, **k):
            self.hits.append(a)
            raise OSError("network is off in this test")

        socket.socket.connect, socket.create_connection = boom, boom
        return self

    def __exit__(self, *a):
        socket.socket.connect, socket.create_connection = self.c, self.cc


def test_open_never_uses_the_network_and_never_downloads():
    empty = tempfile.mkdtemp()
    with no_network() as n, env(ARCHIVE_MODELS_DIR=empty, HF_HUB_OFFLINE=None, HF_HUB_CACHE=tempfile.mkdtemp(),
                                ARCHIVE_MODEL_GEMMA_DIR=None):
        fill(AIOMemory.open(None, embedder="hashing", autopreset="rules")).load(Q)
        raises(ConfigError, AIOMemory.open, None, config="gemma", gemma_bits=32,
               text="python -m archive.models download gemma")
        real, mh.SHIPPED_DIR = mh.SHIPPED_DIR, Path(empty) / "no-shipped"
        try:
            with env(ARCHIVE_MODEL_GEMMA_8_DIR=None):
                raises(ConfigError, AIOMemory.open, None, config="gemma",
                       text="python -m archive.models quantize gemma 8")
        finally:
            mh.SHIPPED_DIR = real
        assert not n.hits
        assert not list(Path(empty).iterdir())  # nothing written


# ------------------------------------------------------------------ overhead
def test_routing_costs_well_under_a_millisecond(gemma):
    mem = gm(autopreset="rules")
    qs = [Q, Q2, TEMPORAL_Q, "Would Ada like hiking?"] * 50
    ts = []
    for q in qs:
        t = time.perf_counter()
        mem._router.route(q)
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    assert ts[len(ts) // 2] < 0.5 and ts[int(len(ts) * 0.95)] < 1.0, (ts[len(ts) // 2], ts[int(len(ts) * 0.95)])
    mem.load(Q)
    assert mem.last_route()["route_ms"] < 1.0


def test_last_route_has_preset_reason_and_rejected(gemma):
    mem = fill(AIOMemory.open(None, context_index="prev", window=4096, autopreset="rules"))
    assert mem.last_route() is None
    mem.load(TEMPORAL_Q)
    r = mem.last_route()
    assert r["preset"] == AP.OWN and r["reason"] and isinstance(r["rejected"], dict)
    assert "index mismatch" in r["rejected"]["compact"] and "window 4096" in r["features"]


def test_routing_on_a_gemma_memory_equals_the_fixed_one(gemma):
    a, b = gm(), gm(autopreset="rules")
    for q in (Q, Q2, TEMPORAL_Q):
        assert sig(a, q) == sig(b, q) and a.recall(q) == b.recall(q)


# ------------------------------------------- memories that were not opened with a preset name
def test_reopened_file_without_a_preset_keeps_its_own_settings_when_no_rule_fires():
    d = Path(tempfile.mkdtemp())
    path = str(d / "m.sqlite3")
    fill(AIOMemory.open(path, embedder="hashing", window=4096)).close()  # no preset: defaults + hashing
    fixed = AIOMemory.open(path, window=4096)
    routed = AIOMemory.open(path, window=4096, autopreset="rules")
    assert routed._base_name is None
    for q in (Q, Q2):  # no temporal wording, no rule
        assert sig(fixed, q) == sig(routed, q) and fixed.recall(q) == routed.recall(q)
        r = routed.last_route()
        assert r["preset"] == AP.OWN and "own settings" in r["reason"] and "not usable" not in r["reason"]
    fixed.close()
    routed.close()


def test_reopened_default_file_is_the_gemma_preset_and_stays_so(gemma):
    path = str(Path(tempfile.mkdtemp()) / "p.sqlite3")
    fill(AIOMemory.open(path, window=4096)).close()
    fixed = AIOMemory.open(path, window=4096)
    routed = AIOMemory.open(path, window=4096, autopreset="rules")
    assert routed._base_name == "gemma"
    for q in (Q, TEMPORAL_Q):  # it resolves dates already: the temporal rule keeps it
        assert sig(fixed, q) == sig(routed, q) and fixed.recall(q) == routed.recall(q)
    assert routed.last_route()["preset"] == "gemma"
    fixed.close()
    routed.close()


def test_toml_values_survive_routing_and_the_own_settings_are_a_candidate():
    cfg = Path(tempfile.mkdtemp()) / "my.toml"
    cfg.write_text('embedder = "hashing"\nspeaker_bonus = 0.3\ncompact_pack = true\n', encoding="utf-8")
    mem = fill(AIOMemory.open(None, config=str(cfg), window=4096, autopreset="rules"))
    assert mem._pinned["speaker_bonus"] == 0.3 and mem._base_name is None
    assert AP.OWN in mem._router.allowed and mem._router.allowed[AP.OWN].settings["speaker_bonus"] == 0.3
    mem.load(TEMPORAL_Q)
    assert mem.last_route()["preset"] == AP.OWN  # own settings resolve dates (compact_pack): kept
    mem.load(Q)
    assert mem.system.limbo.config.speaker_bonus == 0.3 and mem.last_route()["preset"] == AP.OWN


def test_banned_own_preset_is_not_used_as_the_fallback():
    ok, _ = allowed_for(ban=("compact",))
    for q in (Q, Q2, TEMPORAL_Q):
        assert pick(q, 4096, ok, own="compact")[0] != "compact"


def test_new_memory_is_picked_by_limits_before_any_model_loads(gemma, monkeypatch):
    def pick_new(**k):
        s = {**AP.DEFAULTS, **k}
        return AP.pick_for_machine(s, k, None, res())[0]

    monkeypatch.setattr(AP, "_present", lambda m: True)  # every model "present": only the limits decide
    assert pick_new(max_ram_mb=2000) == "gemma"
    assert pick_new(max_ram_mb=2000, autopreset_ban="gemma") == "compact"
    for bad in ({"max_ram_mb": 10}, {"autopreset_allow": "gemma", "autopreset_ban": "gemma"}):
        raises(AP.AutopresetError, pick_new, **bad)
    for kw in ({"config": "auto"}, {"autopreset": "rules"}):
        mem = AIOMemory.open(None, max_ram_mb=2000, **kw)
        assert mem.settings()["embedder"] == "gemma" and mem.picked[0] == "gemma"
        mem.add_session("2023-05-08", [("Ada", "I adopted a cat.")])
        assert "cat" in mem.recall("cat")
        mem.close()
    mem = AIOMemory.open(None, config="gemma", autopreset="rules", autopreset_ban=["compact", "precise"])
    assert mem.picked is None and mem.settings()["autopreset_ban"] == "compact, precise"
    mem.close()
    raises(SettingError, AIOMemory.open, None, config="gemma", autopreset_ban=["yok"])


def test_auto_keeps_the_index_of_an_existing_file(tmp_path):
    p = str(tmp_path / "m.sqlite3")
    a = AIOMemory.open(p, embedder="hashing")
    a.add_session("2023-05-08", [("Ada", "I adopted a cat.")])
    a.close()
    b = AIOMemory.open(p, config="auto", autopreset="rules", max_ram_mb=100)
    assert b.settings()["embedder"] == "hashing" and b.picked is None and "cat" in b.recall("cat")
    b.close()
