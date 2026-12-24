"""vB5.1: the speed switches ram_index, keep_cache, cache_idle_minutes, warm_start."""

from __future__ import annotations

import gc
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import pytest

from archive import vb3_aio as A
from archive.embed.hashing import HashingEmbedder
from archive.errors import LockTimeout
from archive.ltm.memory_store import InMemoryLTM
from archive.ltm.sqlite_store import SQLiteLTM
from archive.vb7 import Archive

NANO = {"embedder": "hashing", "resolve_dates": False}

NANO = {"embedder": "hashing", "resolve_dates": False}
NAMES = ("ram_index", "keep_cache", "cache_idle_minutes", "warm_start")
TURNS = [("Ada", "I adopted a cat named Pamuk yesterday."), ("Can", "What a nice name!"),
         ("Ada", "She likes to sleep on the piano."), ("Can", "I am learning the violin.")]
QUESTIONS = ("What is the name of Ada's cat?", "What instrument is Can learning?", "Where does she sleep?")
SHORT = 0.2 / 60  # minutes: 0.2 s


def opened(path, **kw):
    return Archive.open(None if path is None else str(path), config=NANO, window=4096, **kw)


def filled(path, **kw):
    mem = opened(path, **kw)
    mem.add_session("2023-05-08", TURNS, sid="s1")
    return mem


def until(cond, limit=5.0):
    end = time.monotonic() + limit
    while not cond():
        if time.monotonic() > end:
            return False
        time.sleep(0.01)
    return True


def idle_threads():
    return [t for t in threading.enumerate() if t.name in ("archive-idle", "archive-warm")]


def record(monkeypatch):
    """Every cache call on either store class: (name, user, detail)."""
    log: list[tuple] = []
    for cls in (SQLiteLTM, InMemoryLTM):
        for name in ("set_cache", "warm", "drop_caches"):
            def make(orig, name):
                def call(self, **kw):
                    log.append((name, getattr(self, "user", ""), getattr(self, "embedder_id", ""), kw, self))
                    return orig(self, **kw)
                return call
            monkeypatch.setattr(cls, name, make(getattr(cls, name), name))
    return log


def fill_warm(monkeypatch, delay=0.0):
    """A `warm` that really reads (A's part may be a no-op in this tree)."""
    orig = SQLiteLTM.warm

    def warm(self):
        with self._fast():
            self._vectors()
            self._kinds()
            time.sleep(delay)
        orig(self)

    monkeypatch.setattr(SQLiteLTM, "warm", warm)


def count(path, table):
    db = sqlite3.connect(str(path))
    try:
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        db.close()


# ------------------------------------------------------------------ settings
def test_defaults_validation_and_config_file(tmp_path):
    mem = opened(None)
    s = mem.settings()
    assert [s[n] for n in NAMES] == [True, True, 0.0, "background"]
    assert all(A.SWITCHES[n].when == "instant" for n in NAMES)
    assert not any(n in p for p in A.PRESETS.values() for n in NAMES)
    for bad in ({"cache_idle_minutes": -1}, {"cache_idle_minutes": 100_001}, {"warm_start": True},
                {"ram_index": "yes"}, {"keep_cache": 1}):
        with pytest.raises(A.SettingError):
            mem.set(**bad)
    mem.close()
    cfg = tmp_path / "c.toml"
    cfg.write_text('embedder = "hashing"\nram_index = false\nkeep_cache = false\n'
                   'cache_idle_minutes = 15\nwarm_start = "background"\n', encoding="utf-8")
    mem = Archive.open(None, config=str(cfg))
    assert [mem.settings()[n] for n in NAMES] == [False, False, 15.0, "background"]
    assert mem._family.timer is None and mem._family.warmer is None  # in memory: nothing to do
    mem.close()


def test_switches_do_not_change_which_preset_the_memory_is(monkeypatch):
    real = A.get_embedder
    monkeypatch.setattr(A, "get_embedder", lambda name, **kw: HashingEmbedder() if name == "gemma" else real(name, **kw))
    a = Archive.open(None, config="gemma")
    b = Archive.open(None, config="gemma", ram_index=False, keep_cache=False, cache_idle_minutes=5, warm_start="on")
    assert a._base_name == b._base_name is not None
    a.close()
    b.close()


def test_switches_reach_every_store(tmp_path, monkeypatch):
    real = A.get_embedder
    monkeypatch.setattr(A, "get_embedder", lambda name, **kw: HashingEmbedder() if name == "gemma" else real(name, **kw))
    log = record(monkeypatch)

    def last():
        got = {}
        for name, user, emb, kw, store in log:
            if name == "set_cache":
                got[id(store)] = (kw["ram_index"], kw["keep"])
        return got

    mem = opened(tmp_path / "m.db", ram_index=False)
    mem.add_session("2023-05-08", TURNS, sid="s1")
    other = mem.for_user("bob")
    assert len(last()) >= 2 and set(last().values()) == {(False, True)}  # two users
    mem.set(keep_cache=False)
    assert set(last().values()) == {(False, False)}
    assert mem.settings()["keep_cache"] is False and other.settings()["keep_cache"] is False
    carol = mem.for_user("carol")
    assert carol.settings()["ram_index"] is False and set(last().values()) == {(False, False)}

    log.clear()
    new = mem.reindex(str(tmp_path / "n.db"))
    assert new.settings()["ram_index"] is False and set(last().values()) == {(False, False)}
    new.close()
    mem.close()

    log.clear()
    mem = opened(tmp_path / "m.db", user="bob", keep_cache=False)
    assert (True, False) in last().values()
    mem.close()


def test_file_is_unchanged_by_the_switches(tmp_path):
    a = filled(tmp_path / "a.db")
    a.close()
    b = filled(tmp_path / "b.db", ram_index=False, keep_cache=False, cache_idle_minutes=5, warm_start="on")
    b.close()

    def meta(p):
        db = sqlite3.connect(str(p))
        try:
            return db.execute("SELECT value FROM meta WHERE key = 'aio_index'").fetchone()[0]
        finally:
            db.close()

    assert meta(tmp_path / "a.db") == meta(tmp_path / "b.db")
    assert not set(json.loads(meta(tmp_path / "b.db"))) & set(NAMES)
    c = opened(tmp_path / "b.db")
    assert c.settings()["ram_index"] is True and c.settings()["cache_idle_minutes"] == 0
    c.close()


def test_same_text_with_every_combination(tmp_path):
    ref = filled(tmp_path / "ref.db")
    want = [ref.recall(q) for q in QUESTIONS]
    ref.close()
    for i, over in enumerate(({"ram_index": False}, {"keep_cache": False}, {"ram_index": False, "keep_cache": False},
                              {"cache_idle_minutes": SHORT}, {"warm_start": "on"}, {"warm_start": "background"})):
        mem = filled(tmp_path / f"{i}vB3.db", **over)
        assert [mem.recall(q) for q in QUESTIONS] == want, over
        mem.close()
        again = opened(tmp_path / f"{i}vB3.db", **over)
        assert [again.recall(q) for q in QUESTIONS] == want, over
        again.close()


# ------------------------------------------------------------------ idle
def test_idle_frees_waits_while_busy_and_is_armed_again(tmp_path, monkeypatch):
    log = record(monkeypatch)

    def drops():
        return sum(1 for e in log if e[0] == "drop_caches")

    mem = filled(tmp_path / "m.db")
    mem.for_user("bob").add_session("2023-05-08", TURNS)
    assert mem._family.timer is None and not idle_threads()
    mem.set(cache_idle_minutes=SHORT)
    timer = mem._family.timer
    assert timer.daemon and until(lambda: drops() == 2)  # both users
    time.sleep(0.4)
    assert drops() == 2  # once per idle period
    for _ in range(3):
        mem.recall(QUESTIONS[0])
    assert mem._family.timer is timer and len(idle_threads()) == 1  # no thread per call
    assert until(lambda: drops() == 4)

    log.clear()
    release = threading.Event()
    holding = threading.Event()

    def busy():
        with mem._guard():
            holding.set()
            release.wait(5)

    t = threading.Thread(target=busy)
    t.start()
    holding.wait(5)
    time.sleep(0.6)
    assert drops() == 0
    release.set()
    t.join()
    assert until(lambda: drops() == 2)

    log.clear()
    end = time.monotonic() + 0.7
    while time.monotonic() < end:
        mem.recall(QUESTIONS[0])
        time.sleep(0.03)
    assert drops() == 0  # in use: kept

    mem.set(cache_idle_minutes=0)
    assert mem._family.timer is None and until(lambda: not idle_threads())
    mem.set(cache_idle_minutes=SHORT)
    log.clear()
    mem.close()
    assert not idle_threads()
    time.sleep(0.4)
    assert drops() == 0


def test_idle_keeps_what_the_last_question_left(tmp_path):
    mem = filled(tmp_path / "m.db", cache_idle_minutes=SHORT, no_match="flag", date_search="boost", updates="mark")
    first = mem.recall("What is the name of Ada's cat?")
    match, period, ids = mem.last_match(), mem.last_period(), mem.last_limbo.node_ids
    assert until(lambda: mem._family.timer.dropped)
    assert mem.last_match() == match and mem.last_period() == period and mem.last_limbo.node_ids == ids
    assert mem.last_limbo.render() == first
    assert "not found" not in mem.tool("ltm_node", {"node_id": "#1"})
    assert until(lambda: mem._family.timer.dropped)
    assert mem.recall("What is the name of Ada's cat?") == first
    mem.close()


def test_close_of_a_view_keeps_the_timer(tmp_path):
    mem = filled(tmp_path / "m.db", cache_idle_minutes=SHORT)
    mem.for_user("bob").close()
    assert mem._family.timer is not None and len(idle_threads()) == 1
    mem.close()
    mem.close()
    assert not idle_threads()


def test_no_thread_left_and_memory_collected(tmp_path):
    for i in range(50):
        opened(tmp_path / "m.db", cache_idle_minutes=15, warm_start="background").close()
    assert not idle_threads()
    mem = filled(tmp_path / "m.db", cache_idle_minutes=15)
    ref = weakref.ref(mem)
    assert len(idle_threads()) == 1
    del mem  # forgotten, never closed
    gc.collect()
    assert ref() is None and until(lambda: not idle_threads())


# ------------------------------------------------------------------ warm
def test_warm_modes(tmp_path, monkeypatch):
    path = tmp_path / "m.db"
    filled(path).close()
    log = record(monkeypatch)
    embedded = []
    real = A.embed_queries
    monkeypatch.setattr(A, "embed_queries", lambda e, t: embedded.append(t) or real(e, t))

    def warms():
        return sum(1 for e in log if e[0] == "warm")

    mem = opened(path, warm_start="off")
    assert warms() == 0 and not embedded
    mem.set(warm_start="on")  # acts at open only
    assert warms() == 0
    mem.close()
    mem = opened(path, warm_start="on")
    assert warms() == 1 and len(embedded) == 1
    mem.close()
    mem = opened(path, warm_start="background")
    assert until(lambda: warms() == 2)
    mem.close()
    log.clear()
    embedded.clear()
    for p in (None, tmp_path / "new.db"):
        for mode in ("on", "background"):
            m = opened(p, warm_start=mode)
            m.close()
    empty_user = opened(path, user="nobody", warm_start="on")
    empty_user.close()
    assert warms() == 0 and not embedded


@pytest.mark.parametrize("mode", ["on", "background"])
def test_warming_leaves_no_trace(tmp_path, monkeypatch, mode):
    fill_warm(monkeypatch)
    path = tmp_path / "m.db"
    mem = filled(path)
    mem.recall(QUESTIONS[0])
    mem.close()
    tables = ("access_log", "nodes", "edges", "episodes", "node_dates", "meta")
    before = [count(path, t) for t in tables]
    mem = opened(path, warm_start=mode, no_match="flag", date_search="boost", updates="mark")
    assert until(lambda: mem._family.warmer is None or not mem._family.warmer.is_alive())
    assert mem._last_match is None and mem._last_period is None and mem.last_route() is None
    assert mem.last_limbo.node_ids == ()
    assert mem._days_cache is not None
    mem.close()
    assert [count(path, t) for t in tables] == before


@pytest.mark.parametrize("mode", ["on", "background"])
def test_warm_errors_are_swallowed(tmp_path, monkeypatch, mode):
    path = tmp_path / "m.db"
    mem = filled(path)
    want = mem.recall(QUESTIONS[0])
    mem.close()

    def boom(self):
        raise RuntimeError("no")

    monkeypatch.setattr(SQLiteLTM, "warm", boom)
    seen = []
    monkeypatch.setattr(threading, "excepthook", lambda a: seen.append(a))
    mem = opened(path, warm_start=mode)
    assert mem.recall(QUESTIONS[0]) == want
    mem.close()
    assert not seen


def test_a_call_during_slow_warming_does_not_time_out(tmp_path, monkeypatch):
    path = tmp_path / "m.db"
    filled(path).close()
    started = threading.Event()

    def slow(self):
        started.set()
        time.sleep(0.6)

    monkeypatch.setattr(SQLiteLTM, "warm", slow)
    mem = opened(path, warm_start="background", lock_timeout=0.1)
    assert started.wait(5)
    assert mem.recall(QUESTIONS[0])
    release, holding = threading.Event(), threading.Event()

    def busy():
        with mem._guard():
            holding.set()
            release.wait(5)

    t = threading.Thread(target=busy)
    t.start()
    holding.wait(5)
    try:
        with pytest.raises(LockTimeout):  # other holders still time out
            mem.recall(QUESTIONS[0])
    finally:
        release.set()
        t.join()
        mem.close()


def test_background_warm_with_calls_and_close(tmp_path, monkeypatch):
    fill_warm(monkeypatch, delay=0.002)
    seen = []
    monkeypatch.setattr(threading, "excepthook", lambda a: seen.append(a))
    ref = filled(tmp_path / "ref.db")
    want = ref.recall(QUESTIONS[0])
    ref.close()
    for i in range(60):
        path = tmp_path / f"{i % 4}.db"
        if not path.exists():
            filled(path).close()
        mem = opened(path, warm_start="background", cache_idle_minutes=0.01 / 60 if i % 3 == 0 else 0)
        time.sleep((i % 5) * 0.001)
        kind = i % 4
        if kind == 0:
            mem.recall(QUESTIONS[0])
        elif kind == 1:
            sid = f"x{i}"
            mem.add_session("2023-06-01", [("Ada", "The boat is green.")], sid=sid)
            assert "green" in mem.recall("What colour is the boat?")
            mem.forget(sid=sid)
        elif kind == 2:
            sid = f"y{i}"
            mem.add_session("2023-06-02", [("Can", "My secret word is zebra.")], sid=sid)
            mem.forget(sid=sid)
            assert "zebra" not in mem.recall("What is the secret word?")
        mem.close()
        assert not idle_threads(), i
    mem = opened(tmp_path / "ref.db", warm_start="background")
    assert mem.recall(QUESTIONS[0]) == want
    mem.close()
    assert not seen


def test_exit_without_close_during_warming(tmp_path):
    path = tmp_path / "m.db"
    filled(path).close()
    code = (
        "import time\n"
        "from archive.ltm.sqlite_store import SQLiteLTM\n"
        "SQLiteLTM.warm = lambda self: time.sleep(0.5)\n"
        "from archive.vb7 import Archive\n"
        f"m = Archive.open({str(path)!r}, config={NANO!r}, warm_start='background', cache_idle_minutes=15)\n"
        "time.sleep(0.05)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(A.__file__).resolve().parents[1])}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and out.stderr == "", out.stderr


