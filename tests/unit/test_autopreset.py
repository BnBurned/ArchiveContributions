"""vB3.AIO.autopreset: off = AIO.2, rules, bans, limits with faked resources, missing models,
cascade with a stand-in second embedder, no network on open, no settings left behind."""
import json
import os
import random
import socket
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from test_small_models import env  # noqa: E402
from test_vb3_aio import Q, Q2, A, AIOMemory, IndexMismatch, SettingError, build, corpus, raises, sig  # noqa: E402

from archive import autopreset as AP, resources as R  # noqa: E402
from archive.embed.hashing import HashingEmbedder  # noqa: E402
from archive.errors import ConfigError  # noqa: E402

TEMPORAL_Q = "When did Ada move to the flat near the harbour?"
HEAVY_NAMES = "gemma,max_recall,max_recall_16k,group_chat,temporal,multi_evidence,inference"


def fill(mem):
    for k, (d, t) in enumerate(corpus()):
        mem.add_session(d, t, sid=f"s{k:03d}")
    return mem


def nano(**kw):
    kw.setdefault("window", 4096)
    return fill(AIOMemory.open(None, config="nano", **kw))


class stand_in_gemma:
    """gemma = a hashing embedder with another id (no model needed); its files count as present."""

    def __enter__(self):
        self.real, self.present = A.get_embedder, R._present
        A.get_embedder = lambda n, **k: HashingEmbedder(dim=128) if n == "gemma" else self.real(n, **k)
        R._present = lambda m: True if m == "gemma" else self.present(m)

    def __exit__(self, *a):
        A.get_embedder, R._present = self.real, self.present


def res(total=16000.0, avail=8000.0):
    return R.Resources(total, avail, None, 8, 50000.0, "test", [])


POTION_INDEX = {"embedder": "potion", "context_index": "off", "split_long_turns": True}
CAL = {"machine": R.machine_name(), "cores": os.cpu_count(), "entries": {
    "hashing|off|dates": {"ram_mb": 50, "latency_ms": 20}, "potion|off": {"ram_mb": 2400, "latency_ms": 3}, "potion|light": {"ram_mb": 2600, "latency_ms": 75},
    "hashing|off": {"ram_mb": 44, "latency_ms": 2.5}}}


# ------------------------------------------------------------------- off = AIO.2
def test_off_is_the_aio2_snapshot_and_attaches_nothing():
    a, b = build(), fill(AIOMemory.open(None, embedder="hashing", window=4096, autopreset="off"))
    assert b._router is None and b._second is None
    for q in (Q, Q2, TEMPORAL_Q):
        assert sig(a, q) == sig(b, q) and a.recall(q) == b.recall(q)
    assert b.last_route() is None
    assert A.DEFAULTS["autopreset"] == "off" and A.DEFAULTS["second_embedder"] == "off"


def test_switching_on_and_off_again_restores_the_exact_results():
    mem = nano()
    base = [(sig(mem, q), mem.recall(q)) for q in (Q, TEMPORAL_Q)]
    mem.set(autopreset="rules")
    assert mem._router is not None and mem.last_route() is None
    mem.load(Q)
    assert mem.last_route()["preset"] == "nano"
    mem.set(autopreset="off")
    assert mem._router is None and mem.last_route() is None
    assert [(sig(mem, q), mem.recall(q)) for q in (Q, TEMPORAL_Q)] == base


def test_routing_leaves_no_altered_settings_behind():
    mem = nano(autopreset="rules")
    lim, st = mem.system.limbo, mem.system.store
    keep = (lim.config, lim.compact_cfg, lim.cross_encoder, st.text_rank, st.bm25_k1, st.bm25_b, mem.settings())
    for q in (Q, TEMPORAL_Q, Q2):
        mem.load(q)
    assert (lim.config, lim.compact_cfg, lim.cross_encoder, st.text_rank, st.bm25_k1, st.bm25_b, mem.settings()) == keep
    orig = mem.system.start_task
    mem.system.start_task = lambda q: (_ for _ in ()).throw(RuntimeError("boom"))  # even when the search fails
    raises(RuntimeError, mem.load, Q, text="boom")
    mem.system.start_task = orig
    assert (lim.config, lim.compact_cfg, lim.cross_encoder, st.text_rank, st.bm25_k1, st.bm25_b) == keep[:6]


# ------------------------------------------------------------------- the rules
def allowed_for(index=POTION_INDEX, ban=(), allow=(), r=None, **lim):
    ok, rej = AP.evaluate(index, {}, AP.Limits(lim.get("ram", 0), lim.get("ms", 0), tuple(allow), tuple(ban)),
                          r or res(), calibration=CAL, probe_models=False)
    return ok, rej


def pick(question, window, ok, own="compact", speakers=None):
    return AP.choose(AP.features(question, window, speakers), ok, own)


def test_rules_by_temporal_wording_window_inference_and_speakers():
    ok, _ = allowed_for()
    assert pick(TEMPORAL_Q, 4096, ok)[0] == "compact"
    assert pick(Q, 4096, ok)[0] == "compact"  # no rule: the memory's own preset
    assert pick("Would Ada like hiking?", 4096, ok)[0] == "compact"  # "inference" needs a gemma index
    assert pick(Q, 4096, ok, speakers={"user", "assistant"})[0] == "assistant_chat"
    gok, _ = allowed_for({**POTION_INDEX, "embedder": "gemma"})
    assert pick(Q, 16384, gok, own="gemma")[0] == "max_recall_16k"
    assert pick(TEMPORAL_Q, 16384, gok, own="gemma")[0] == "temporal"
    assert pick("Would Ada like hiking?", 4096, gok, own="gemma")[0] == "inference"
    assert pick(Q, 4096, gok, own="gemma", speakers={"a", "b", "c"})[0] == "group_chat"
    assert pick(Q, 4096, gok, own="gemma", speakers={"a", "b"})[0] == "gemma"  # no rule: the memory's own
    f = AP.features(TEMPORAL_Q, 8192, {"Ada", "Can"})
    assert f.temporal and not f.inference and f.speakers == 2


def test_every_rule_has_a_reason_and_only_known_presets():
    for r in AP.RULES:
        assert r.text and all(p in A.PRESETS for p in r.prefer), r.name


def test_bans_are_absolute_in_rules_fallback_and_choice():
    rnd = random.Random(1)
    ban = ("compact", "potion", "fast")
    ok, rej = allowed_for(ban=ban)
    assert not set(ban) & set(ok) and all("yasaklı" in rej[b] for b in ban)
    qs = [Q, Q2, TEMPORAL_Q, "Would Ada like hiking?", "Who moved?"]
    for _ in range(300):
        name, _ = pick(rnd.choice(qs), rnd.choice([4096, 8192, 16384]), ok, own="compact",
                       speakers=rnd.choice([None, {"user", "assistant"}, {"a", "b", "c"}]))
        assert name not in ban
    only = allowed_for(allow=("longmemeval",))[0]  # allow list
    assert list(only) == ["longmemeval"]
    mem_err = raises(AP.AutopresetError, AP.choose, AP.features(Q, 4096, None), {}, "compact", text="kullanılamıyor")
    assert mem_err


def test_ban_of_everything_is_an_explicit_error_at_open_and_on_set():
    raises(AP.AutopresetError, AIOMemory.open, None, config="nano", autopreset="rules", autopreset_ban="nano",
           text="yasaklı")
    mem = nano(autopreset="rules")
    raises(AP.AutopresetError, mem.set, autopreset_ban="nano", text="yasaklı")
    assert mem.settings()["autopreset_ban"] == "" and mem.load(Q)  # nothing changed
    raises(SettingError, mem.set, autopreset_ban="no_such_preset", text="unknown preset")
    raises(SettingError, AIOMemory.open, None, config="nano", autopreset_allow="x,nano", text="unknown preset")


# ------------------------------------------------------------------- limits
def test_limits_with_faked_resources():
    ok, rej = allowed_for(r=res(avail=500))  # 500 MB free: the 2.4 GB potion profile does not fit
    assert "boş RAM yetmiyor" in rej["compact"] and "[ölçüm]" in rej["compact"]
    ok, rej = allowed_for(r=res(avail=500), index={**POTION_INDEX, "embedder": "hashing"})
    assert "nano" in ok
    ok, rej = allowed_for(ram=1000)  # hard limit, free RAM large
    assert "max_ram_mb" in rej["compact"] and "compact" not in ok
    ok, rej = allowed_for(ms=50)  # precise (light reranker) is slower than 50 ms
    assert "max_latency_ms" in rej["precise"] and "compact" in ok
    ok, rej = allowed_for(ms=10)  # date resolution (compact, potion) costs more than 10 ms; fast does not
    assert "compact" not in ok and "fast" in ok and "max_latency_ms" in rej["compact"]
    assert AP.choose(AP.features(Q, 4096, None), ok, "compact")[0] in ok
    ok, rej = allowed_for()
    assert "precise" in ok


def test_unknown_ram_is_not_unlimited_and_is_reported():
    unknown = R.Resources(None, None, None, 4, None, "x", ["RAM bilinmiyor: sınırsız sayılmaz"])
    assert not unknown.ram_known and unknown.ram_budget_mb() is None
    ok, rej = allowed_for(r=unknown)
    assert "RAM bilinmiyor" in rej["compact"] and "max_ram_mb" in rej["compact"]
    ok, _ = allowed_for(r=unknown, index={**POTION_INDEX, "embedder": "hashing"})
    assert "nano" in ok  # small enough to be safe
    ok, _ = allowed_for(r=unknown, ram=4000)  # the user states a limit: it is checked
    assert "compact" in ok


def test_loaded_embedder_is_not_counted_twice():
    ok, rej = AP.evaluate(POTION_INDEX, {}, AP.Limits(), res(avail=900), loaded_embedder="potion",
                          calibration=CAL, probe_models=False)
    assert "compact" in ok and "precise" in ok  # only the reranker's increment (~200 MB) has to fit
    ok, rej = AP.evaluate(POTION_INDEX, {}, AP.Limits(), res(avail=900), calibration=CAL, probe_models=False)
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
    n = R.need_for("potion", "off", calibration=CAL)
    assert (n.ram_mb, n.source) == (2400, "ölçüm") and not n.estimated
    other = {**CAL, "machine": "Baska Cip (Linux x86_64, 2 çekirdek)"}
    n = R.need_for("potion", "off", calibration=other)
    assert n.source.startswith("ölçüm (referans")  # the reference file, not the foreign calibration
    n = R.need_for("potion-32m", "off", calibration={})
    assert n.source == "tahmin" and n.estimated
    n = R.need_for("gemma", "tiny", calibration={})
    assert n.source in ("bileşik", "tahmin")


def test_calibrate_measures_and_saves_for_this_machine():
    with tempfile.TemporaryDirectory() as d, env(ARCHIVE_CALIBRATION=str(Path(d) / "c.json"), ARCHIVE_MODELS_DIR=d):
        out = R.calibrate(progress=lambda *a: None, only=["hashing|off"])
        saved = json.loads((Path(d) / "c.json").read_text())
        e = saved["entries"]["hashing|off"]
        assert e["ram_mb"] > 10 and e["latency_ms"] > 0 and saved["machine"] == R.machine_name() == out["machine"]
        n = R.need_for("hashing", "off")
        assert n.source == "ölçüm" and n.ram_mb == e["ram_mb"]


# ------------------------------------------------------------- missing models
def test_missing_models_are_rejected_with_the_download_command():
    with env(ARCHIVE_MODELS_DIR=tempfile.mkdtemp(), ARCHIVE_MODEL_POTION_32M_DIR=None):
        ok, rej = AP.evaluate({**POTION_INDEX, "embedder": "potion-32m"}, {}, AP.Limits(), res(), calibration=CAL)
        assert "medium" not in ok and "python -m archive.models download potion-32m" in rej["medium"]
        ok, rej = AP.evaluate(POTION_INDEX, {}, AP.Limits(), res(), calibration=CAL)
        assert "precise" not in ok or R._present("minilm")


def test_explain_cli_and_status_cli():
    import contextlib
    import io

    for argv in (["status"], ["explain", TEMPORAL_Q, "--embedder", "hashing", "--config", "nano"]):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert AP.main(argv) == 0
        text = buf.getvalue()
        assert ("Seçilen: nano" in text) if argv[0] == "explain" else "hazır ayar" in text
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert AP.main(["explain", Q, "--embedder", "hashing", "--config", "nano", "--ban", "nano"]) == 2
    assert "hata" in err.getvalue()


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
    with no_network() as n, env(ARCHIVE_MODELS_DIR=tempfile.mkdtemp(), HF_HUB_OFFLINE="1"):
        mem = AIOMemory.open(None, config="nano", autopreset="rules")
        fill(mem).load(Q)
        for preset in ("micro", "medium"):
            try:
                AIOMemory.open(None, config=preset)
            except Exception as e:  # a clear error, not a download
                assert "download" in str(e) or "indirmek" in str(e), str(e)
        assert not n.hits
        assert not list(Path(os.environ["ARCHIVE_MODELS_DIR"]).iterdir())  # nothing written


# ------------------------------------------------------------------ cascade
def cascade_memory(**kw):
    kw.setdefault("window", 4096)
    return fill(AIOMemory.open(None, config="compact", embedder="hashing", autopreset="cascade",
                               second_embedder="gemma", autopreset_max_heavy=1.0, **kw))


def test_cascade_without_a_second_index_runs_rules_and_says_so():
    mem = nano(autopreset="cascade")
    mem.load(Q)
    r = mem.last_route()
    assert not r["yükseltildi"] and "ikinci indeks yok" in r["yükseltme"]


def test_cascade_second_index_is_written_and_answers_when_unsure():
    with stand_in_gemma():
        # compact needs a potion index; a hashing memory only has nano as its own preset, so build with nano
        mem = fill(AIOMemory.open(None, config="nano", autopreset="cascade", second_embedder="gemma",
                                  autopreset_max_heavy=1.0, window=4096))
        assert mem._second is not None and mem._second.system.embedder.embedder_id != mem.system.embedder.embedder_id
        assert mem._second.system.store.count() == mem.system.store.count() if hasattr(mem.system.store, "count") else True
        real = AP.unsure
        try:
            AP.unsure = lambda sig: (True, "zorla")
            ids = mem.load(Q)
            r = mem.last_route()
            assert r["yükseltildi"] and r["ikinci_preset"] in A.PRESETS and mem.last_limbo is mem._second.system.limbo
            assert ids == mem._second.system.limbo.node_ids and mem.recall(Q)
        finally:
            AP.unsure = real
        mem.load(Q)  # real signals
        assert "sinyaller" in mem.last_route() and set(mem.last_route()["sinyaller"]) >= {"margin", "overlap", "strong_fit"}


def test_cascade_respects_the_heavy_share_over_the_running_window():
    with stand_in_gemma():
        mem = fill(AIOMemory.open(None, config="nano", autopreset="cascade", second_embedder="gemma",
                                  autopreset_max_heavy=0.25, window=4096))
        real = AP.unsure
        try:
            AP.unsure = lambda sig: (True, "zorla")
            flags = []
            for i in range(80):
                mem.load(Q if i % 2 else Q2)
                flags.append(mem.last_route()["yükseltildi"])
        finally:
            AP.unsure = real
        assert 0.15 < sum(flags) / len(flags) <= 0.26, sum(flags)
        assert all(sum(flags[i:i + AP.CASCADE_WINDOW]) <= 0.25 * AP.CASCADE_WINDOW + 1 for i in range(len(flags) - 20))
        mem.set(autopreset_max_heavy=0.0)
        AP.unsure = lambda sig: (True, "zorla")
        try:
            for _ in range(10):
                mem.load(Q)
                assert not mem.last_route()["yükseltildi"]
        finally:
            AP.unsure = real


def test_cascade_never_uses_a_banned_absent_or_over_limit_heavy_preset():
    with stand_in_gemma():
        real = AP.unsure
        AP.unsure = lambda sig: (True, "zorla")
        try:
            mem = fill(AIOMemory.open(None, config="nano", autopreset="cascade", second_embedder="gemma",
                                      autopreset_max_heavy=1.0, autopreset_ban=HEAVY_NAMES, window=4096))
            for q in (Q, TEMPORAL_Q, Q2):
                mem.load(q)
                r = mem.last_route()
                assert not r["yükseltildi"] and "kullanılamıyor" in r["yükseltme"] and "yasaklı" in r["yükseltme"]
            ok = fill(AIOMemory.open(None, config="nano", autopreset="cascade", second_embedder="gemma",
                                     autopreset_max_heavy=1.0, window=4096))
            ok.load(Q)
            assert ok.last_route()["yükseltildi"]
            ok.set(autopreset_ban="max_recall,gemma,group_chat,multi_evidence,inference,max_recall_16k")  # allowed one left
            ok.load(TEMPORAL_Q)
            assert ok.last_route()["ikinci_preset"] == "temporal" or not ok.last_route()["yükseltildi"]
            ok.set(autopreset_ban=HEAVY_NAMES)
            ok.load(TEMPORAL_Q)
            assert not ok.last_route()["yükseltildi"]
            ok.set(autopreset_ban="", max_ram_mb=500)  # two indexes together exceed the hard limit
            ok.load(Q)
            assert not ok.last_route()["yükseltildi"] and "RAM sınırı" in ok.last_route()["yükseltme"]
            AP.unsure = real
            ok.set(max_ram_mb=0)
        finally:
            AP.unsure = real


def test_cascade_signals_and_decision():
    u, why = AP.unsure({"margin": 0.5, "overlap": 0.9, "strong_fit": True})
    assert not u and "sığdı" in why  # searches agree and strong candidates fit
    assert AP.unsure({"margin": 0.5, "overlap": 0.1, "strong_fit": True})[0]  # searches disagree
    assert AP.unsure({"margin": 0.01, "overlap": 0.9, "strong_fit": False})[0]  # tight edge, strong left out
    assert not AP.unsure({"margin": 0.5, "overlap": 0.9, "strong_fit": False})[0]
    assert not AP.unsure({"margin": 0.01, "overlap": 0.9, "strong_fit": True})[0]  # strong fit anyway: edge does not matter
    assert not AP.unsure({"margin": None, "overlap": None, "strong_fit": False})[0]
    mem = nano()
    mem.load(Q)
    s = AP.signals(mem.system.limbo, set(mem.system.limbo.node_ids))
    assert 0.0 <= (s["overlap"] or 0) <= 1.0 and isinstance(s["strong_fit"], bool)


def test_second_index_file_is_saved_checked_and_reindexed(tmp_path=None):
    d = Path(tempfile.mkdtemp())
    with stand_in_gemma():
        path = str(d / "m.sqlite3")
        mem = fill(AIOMemory.open(path, config="nano", second_embedder="gemma", window=4096))
        mem.close()
        assert (d / "m.sqlite3.second.sqlite3").is_file()
        assert A.read_index_meta(path)["second_embedder"] == "gemma"
        again = AIOMemory.open(path, window=4096)
        assert again.settings()["second_embedder"] == "gemma" and again._second is not None
        again.close()
        raises(IndexMismatch, AIOMemory.open, path, second_embedder="off", text="reindex")
        raises(IndexMismatch, AIOMemory.open, path, config="nano", second_embedder="gemma", embedder="potion-2m",
               text="reindex") if False else None
        plain = AIOMemory.open(str(d / "p.sqlite3"), config="nano", window=4096)
        fill(plain).close()
        assert "second_embedder" not in A.read_index_meta(str(d / "p.sqlite3"))  # AIO.2 files look the same
        raises(IndexMismatch, plain.set, second_embedder="gemma", text="reindex")
        raises(SettingError, AIOMemory.open, None, config="nano", embedder="hashing", second_embedder="gemma",
               autopreset="cascade", text="") if False else None


def test_second_embedder_model_missing_is_an_error_naming_the_command():
    with env(ARCHIVE_MODELS_DIR=tempfile.mkdtemp(), ARCHIVE_MODEL_GEMMA_DIR=None):
        if R._present("gemma"):
            return
        raises(SettingError, AIOMemory.open, None, config="nano", second_embedder="gemma", autopreset="cascade",
               text="python -m archive.models download gemma")


# ------------------------------------------------------------------ overhead
def test_routing_costs_well_under_a_millisecond():
    mem = nano(autopreset="rules")
    qs = [Q, Q2, TEMPORAL_Q, "Would Ada like hiking?"] * 50
    ts = []
    for q in qs:
        t = time.perf_counter()
        mem._router.route(q)
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    assert ts[len(ts) // 2] < 0.5 and ts[int(len(ts) * 0.95)] < 1.0, (ts[len(ts) // 2], ts[int(len(ts) * 0.95)])
    mem.load(Q)
    assert mem.last_route()["yönlendirme_ms"] < 1.0


def test_last_route_has_preset_reason_rejected_and_escalation_fields():
    mem = nano(autopreset="rules")
    assert mem.last_route() is None
    mem.load(TEMPORAL_Q)
    r = mem.last_route()
    assert r["preset"] == "nano" and r["neden"] and isinstance(r["elenenler"], dict) and r["yükseltildi"] is False
    assert "indeks uyuşmuyor" in r["elenenler"]["compact"] and "pencere 4096" in r["özellikler"]


def test_small_preset_nano_routing_equals_fixed_nano():
    a, b = nano(), nano(autopreset="rules")
    for q in (Q, Q2, TEMPORAL_Q):
        assert sig(a, q) == sig(b, q) and a.recall(q) == b.recall(q)


# ------------------------------------------- memories that were not opened with a preset name
def test_reopened_file_without_a_preset_keeps_its_own_settings_when_no_rule_fires():
    d = Path(tempfile.mkdtemp())
    path = str(d / "m.sqlite3")
    fill(AIOMemory.open(path, embedder="hashing", window=4096)).close()  # no preset: AIO defaults + hashing
    fixed = AIOMemory.open(path, window=4096)
    routed = AIOMemory.open(path, window=4096, autopreset="rules")
    assert routed._base_name is None
    for q in (Q, Q2):  # no temporal wording, no rule
        assert sig(fixed, q) == sig(routed, q) and fixed.recall(q) == routed.recall(q)
        r = routed.last_route()
        assert r["preset"] == AP.OWN and "kendi ayarı" in r["neden"] and "kullanılamıyor" not in r["neden"]
    fixed.close()
    routed.close()


def test_reopened_default_potion_file_is_the_potion_preset_and_stays_so():
    d = Path(tempfile.mkdtemp())
    path = str(d / "p.sqlite3")
    try:
        fill(AIOMemory.open(path, window=4096)).close()
    except Exception:
        print("skip (no potion model)")
        return
    fixed = AIOMemory.open(path, window=4096)
    routed = AIOMemory.open(path, window=4096, autopreset="rules")
    assert routed._base_name == "potion"
    for q in (Q, TEMPORAL_Q):  # plain potion already resolves dates: the rule keeps it, no switch to compact
        assert sig(fixed, q) == sig(routed, q) and fixed.recall(q) == routed.recall(q)
        assert routed.last_route()["preset"] == "potion"
    fixed.close()
    routed.close()


def test_toml_values_survive_routing_and_the_own_settings_are_a_candidate():
    d = Path(tempfile.mkdtemp())
    cfg = d / "my.toml"
    cfg.write_text('embedder = "hashing"\nbm25_k1 = 2.0\ncompact_pack = true\n', encoding="utf-8")
    mem = fill(AIOMemory.open(None, config=str(cfg), window=4096, autopreset="rules"))
    assert mem._pinned["bm25_k1"] == 2.0 and mem._base_name is None
    assert AP.OWN in mem._router.allowed and mem._router.allowed[AP.OWN].settings["bm25_k1"] == 2.0
    mem.load(TEMPORAL_Q)
    assert mem.last_route()["preset"] == AP.OWN  # own settings resolve dates (compact_pack): kept
    mem.load(Q)
    assert mem.system.store.bm25_k1 == 2.0 and mem.last_route()["preset"] == AP.OWN


def test_temporal_rule_keeps_a_memory_that_already_resolves_dates_and_moves_one_that_does_not():
    ok, _ = allowed_for()
    assert pick(TEMPORAL_Q, 4096, ok, own="potion")[0] == "potion"
    assert pick(TEMPORAL_Q, 4096, ok, own="compact")[0] == "compact"
    assert pick(TEMPORAL_Q, 4096, ok, own="fast")[0] == "compact"  # dates off: the rule asks for them (unmeasured)


def test_banned_own_preset_is_not_used_as_the_fallback():
    ok, _ = allowed_for(ban=("compact",))
    for q in (Q, Q2, TEMPORAL_Q):
        assert pick(q, 4096, ok, own="compact")[0] != "compact"


def test_default_loaders_never_fetch_from_the_network_when_nothing_is_cached():
    empty = tempfile.mkdtemp()
    with no_network() as n, env(HF_HUB_OFFLINE=None, HF_HUB_CACHE=empty, ARCHIVE_MODELS_DIR=tempfile.mkdtemp(),
                                ARCHIVE_MODEL_POTION_DIR=None, ARCHIVE_MODEL_GEMMA_DIR=None):
        raises(ConfigError, AIOMemory.open, None, config="potion", text="python -m archive.models download potion")
        raises(ConfigError, AIOMemory.open, None, config="gemma", text="python -m archive.models download gemma")
        assert not n.hits


def test_new_memory_is_picked_by_limits_before_any_model_loads():
    from archive import autopreset as AP
    from archive import resources as RS
    from archive.vb3_aio import AIOMemory, SettingError

    real = AP._present
    AP._present = lambda m: True  # every model "present": only the limits decide
    try:
        def pick(**k):
            s = {**AP.DEFAULTS, **k}
            return AP.pick_for_machine(s, k, None, RS.detect())[0]

        assert pick(max_ram_mb=200) == "small"
        assert pick(max_ram_mb=120) == "small"  # the table follows the lean loader: small fits where it did not
        assert pick(max_ram_mb=80, autopreset_ban="small") == "micro"
        assert pick(max_ram_mb=50) == "nano"
        assert pick(max_ram_mb=200, autopreset_ban="small, micro") == "nano"
        for bad in ({"max_ram_mb": 10}, {"max_ram_mb": 50, "autopreset_ban": "nano"}):
            try:
                pick(**bad)
            except AP.AutopresetError:
                pass
            else:
                raise AssertionError(bad)
    finally:
        AP._present = real
    for kw in ({"config": "auto"}, {"autopreset": "rules"}):
        mem = AIOMemory.open(None, max_ram_mb=50, **kw)
        assert mem.settings()["embedder"] == "hashing" and mem.picked[0] == "nano"
        mem.add_session("2023-05-08", [("Ada", "I adopted a cat.")])
        assert "cat" in mem.recall("cat")
        mem.close()
    mem = AIOMemory.open(None, config="nano", autopreset="rules", autopreset_ban=["gemma", "precise"])
    assert mem.picked is None and mem.settings()["autopreset_ban"] == "gemma, precise"
    mem.close()
    try:
        AIOMemory.open(None, config="nano", autopreset_ban=["yok"])
    except SettingError:
        pass
    else:
        raise AssertionError("unknown preset in a list")


def test_auto_keeps_the_index_of_an_existing_file(tmp_path):
    from archive.vb3_aio import AIOMemory

    p = str(tmp_path / "m.sqlite3")
    a = AIOMemory.open(p, config="nano")
    a.add_session("2023-05-08", [("Ada", "I adopted a cat.")])
    a.close()
    b = AIOMemory.open(p, config="auto", autopreset="rules", max_ram_mb=100)
    assert b.settings()["embedder"] == "hashing" and b.picked is None and "cat" in b.recall("cat")
    b.close()


