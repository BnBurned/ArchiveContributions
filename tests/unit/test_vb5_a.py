"""vB5 fixes: deletion selectors, paths, turn input, budgets, reindex and edit."""

import threading

import pytest

from archive.context.budget import compute_budget, profile_for_window
from archive.core import MemorySystem
from archive.errors import BudgetExceeded, LockTimeout
from archive.vb5 import Archive


def open_mem(path=None, window=4096, **switches):
    return Archive.open(None if path is None else str(path), config={"preset": "nano", **switches}, window=window)


def filled(tmp_path, user):
    """Two users ("" is the memory's own), each with two sessions and two files."""
    m = open_mem(tmp_path / "m.db", files=True, files_text=True)
    ids = {}
    for u in ("", "bob"):
        for s in ("s1", "s2"):
            m.add_session("2023-01-10", [("A", f"hello {s} {u}"), ("B", f"reply {s} {u}")], sid=s, user=u)
        fids = []
        for i in (1, 2):
            p = tmp_path / f"{u or 'me'}{i}.txt"
            p.write_text(f"note {i} of {u}", encoding="utf-8")
            fids.append(m.for_user(u).add_file(p, date="2023-01-10"))
        ids[u] = fids
    return m, ids


def state(m):
    return {u: (sorted((s, len(t)) for s, _, t in m.for_user(u).sessions()),
                sorted(f["id"] for f in m.files(u))) for u in ("", "bob")}


SESS = [("s1", 2), ("s2", 2)]


@pytest.mark.parametrize("user", ["", "bob"])
def test_forget_file_with_user_deletes_only_that_file(tmp_path, user):
    m, ids = filled(tmp_path, user)
    out = m.forget(file=ids[user][0], user=user)
    assert out["files"] == 1 and out["sessions"] == 0
    got = state(m)
    for u in ("", "bob"):
        assert got[u] == (SESS, sorted(ids[u][1:] if u == user else ids[u]))


@pytest.mark.parametrize("user", ["", "bob"])
@pytest.mark.parametrize("file", [[], "nope"])
def test_forget_no_known_file_deletes_nothing(tmp_path, user, file):
    m, ids = filled(tmp_path, user)
    before = state(m)
    out = m.forget(file=file, user=user)
    assert out["files"] == 0 and out["sessions"] == 0 and out["unknown"] == (1 if file else 0)
    assert state(m) == before


@pytest.mark.parametrize("user", ["", "bob"])
def test_forget_file_with_other_selectors(tmp_path, user):
    m, ids = filled(tmp_path, user)
    other = "bob" if user == "" else ""
    before = state(m)[other]
    m.forget(file=ids[user][0], sid="s1", user=user)
    assert state(m)[user] == ([("s2", 2)], sorted(ids[user][1:]))
    m.forget(file=ids[user][1], ids=["s2:00000"], user=user)
    assert state(m)[user] == ([("s2", 1)], [])
    assert state(m)[other] == before


@pytest.mark.parametrize("user", ["", "bob"])
def test_forget_user_alone_deletes_that_user_only(tmp_path, user):
    m, ids = filled(tmp_path, user)
    other = "bob" if user == "" else ""
    before = state(m)[other]
    m.forget(user=user)
    assert state(m)[user] == ([], [])
    assert state(m)[other] == before


@pytest.mark.parametrize("user", ["", "bob"])
def test_forget_file_dry_run_deletes_nothing(tmp_path, user):
    m, ids = filled(tmp_path, user)
    before = state(m)
    pre = m.forget(file=[ids[user][0], "nope"], user=user, dry_run=True)
    assert state(m) == before
    text = m.forget(file=ids[user][0], text_match="hello s1", user=user, dry_run=True)
    assert len(text["matches"]) == 1 and text["files"] == 1
    for sel in ({"sid": "s1"}, {"ids": ["s1:00000"]}):
        with pytest.raises(ValueError):
            m.forget(file=ids[user][0], user=user, dry_run=True, **sel)
    assert state(m) == before
    real = m.forget(file=[ids[user][0], "nope"], user=user)
    for k in ("files", "file_chunks", "file_images", "blobs", "unknown", "sessions", "turns"):
        assert pre[k] == real[k], k


def test_forget_file_passes_vacuum(tmp_path):
    m, ids = filled(tmp_path, "")
    seen = []
    old = m._finish_hard
    m._finish_hard = lambda vacuum=False: seen.append(vacuum) or old(vacuum)
    m.forget(file=ids[""][0], vacuum=True)
    assert seen == [True]


@pytest.mark.parametrize("user", [None, "bob"])
def test_forget_ids_as_one_string(tmp_path, user):
    m = open_mem(tmp_path / "m.db")
    for s in ("0", "1", "2"):
        m.add_session("2023-01-10", [("A", "hello " + s), ("B", "reply " + s)], sid=s, user=user)
    out = m.forget(ids="1:00000", user=user)
    assert out["turns"] == 1 and out["sessions"] == 0 and out["unknown"] == 0
    view = m.for_user(user) if user else m
    assert sorted((s, len(t)) for s, _, t in view.sessions()) == [("0", 2), ("1", 1), ("2", 2)]
    with pytest.raises(TypeError):
        m.forget(ids=b"1", user=user)


@pytest.mark.parametrize("name", ["a#b.db", "a?b.db", "a%41.db", "boş yer #1?.db"])
def test_path_with_uri_characters_reopens(tmp_path, name):
    d = tmp_path / "d#1?%41"
    d.mkdir()
    m = open_mem(d / name)
    m.add_session("2023-01-10", [("A", "my cat is Pamuk")])
    m.close()
    m = open_mem(d / name)
    assert "Pamuk" in m.recall("cat")
    m.close()


def test_dict_messages(tmp_path):
    a, b = open_mem(), open_mem()
    a.add_session("2023-01-10", [{"role": "user", "content": "my cat is Pamuk", "id": 1},
                                 {"role": "assistant", "name": "Ada", "content": [{"type": "text", "text": "nice"},
                                                                                {"type": "text", "text": "name"}]},
                                 {"role": "user", "speaker": "Can", "content": ""}], sid="s")
    b.add_session("2023-01-10", [("user", "my cat is Pamuk"), ("Ada", "nice\nname")], sid="s")
    assert a.sessions() == b.sessions()
    a.add_turns("s", [{"role": "user", "content": "more"}])
    assert a.sessions()[0][2][-1] == ("user", "more")


@pytest.mark.parametrize("turns", [
    [("A", "fine"), {"role": "user"}],
    [("A", "fine"), {"content": "x"}],
    [("A", "fine"), {"role": "user"}],
    [("A", "fine"), {"role": "user", "content": [{"type": "hologram", "data": "u"}]}],
    [("A", "fine"), {"role": "user", "content": [{"type": "text"}]}],
    [("A", "fine"), {"role": 3, "content": "x"}],
    [("A", "fine"), "ab"],
    [("A", "fine"), ("a", "b", "c")],
    [("A", "fine"), 5],
    {"role": "user", "content": "x"},
    "ab",
])
def test_wrong_turn_shape_writes_nothing(tmp_path, turns):
    m = open_mem(tmp_path / "m.db")
    with pytest.raises(ValueError):
        m.add_session("2023-01-10", turns, sid="s")
    assert m.sessions() == []


def test_vb2_pairs_with_empty_text_unchanged():
    m = open_mem()
    m.add_session("2023-01-10", [("A", "x"), ("A", ""), ("A", None)], sid="s")
    assert m.sessions()[0][2] == [("A", "x")]


LONG = "word " * 700 + "Zanzibar is the secret."


@pytest.mark.parametrize("new", ["b.db", None])
def test_reindex_from_vb2_keeps_long_messages(tmp_path, new):
    m = Archive.open(str(tmp_path / "a.db"), config="vb2")
    m.add_session("2023-01-10", [("A", LONG)], sid="s")
    r = m.reindex(None if new is None else str(tmp_path / new), base="vB3", learned_ranker=False, embedder="hashing")
    assert r.settings()["split_long_turns"] is True
    assert "Zanzibar" in r.recall("Zanzibar secret")
    off = m.reindex(None, base="vB3", split_long_turns=False, learned_ranker=False)
    assert off.settings()["split_long_turns"] is False


def listing(d):
    return sorted((str(p.relative_to(d)), p.read_bytes() if p.is_file() else b"/") for p in d.rglob("*"))


def fail_on_second_row(monkeypatch):
    real, calls = Archive._create_from_row, []

    def boom(self, row):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("boom")
        real(self, row)

    monkeypatch.setattr(Archive, "_create_from_row", boom)


@pytest.mark.parametrize("empty_first", [False, True])
def test_failed_reindex_leaves_nothing_new(tmp_path, monkeypatch, empty_first):
    m = open_mem(tmp_path / "a.db")
    for s in ("s1", "s2"):
        m.add_session("2023-01-10", [("A", "hello " + s)], sid=s)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine", encoding="utf-8")
    if empty_first:
        (out / "b.db").write_bytes(b"")
    before = listing(out)
    fail_on_second_row(monkeypatch)
    with pytest.raises(RuntimeError):
        m.reindex(str(out / "b.db"))
    assert listing(out) == before
    monkeypatch.undo()
    r = m.reindex(str(out / "b.db"))
    assert len(r.sessions()) == 2


@pytest.mark.parametrize("had_dir", [False, True])
def test_failed_reindex_removes_copied_files_only(tmp_path, monkeypatch, had_dir):
    import archive.files.copy as C

    m, _ = filled(tmp_path, "")
    out = tmp_path / "out"
    out.mkdir()
    if had_dir:
        (out / "b.db.files").mkdir()
        (out / "b.db.files" / "mine").write_text("mine", encoding="utf-8")
    before = listing(out)
    source = listing(tmp_path / "m.db.files")
    real = C.copy_files

    def boom(src, dst):
        real(src, dst)
        raise OSError("boom")

    monkeypatch.setattr(C, "copy_files", boom)
    with pytest.raises(OSError):
        m.reindex(str(out / "b.db"))
    assert listing(out) == before
    assert listing(tmp_path / "m.db.files") == source


def test_cleanup_covers_second_index_files_and_spares_old_ones(tmp_path):
    from archive.vb3_aio import _undo_new_files

    (tmp_path / "b.db-wal").write_text("old", encoding="utf-8")
    before = listing(tmp_path)
    with pytest.raises(KeyError), _undo_new_files(str(tmp_path / "b.db")):
        for name in ("b.db", "b.db-wal", "b.db-shm", "b.db.second.sqlite3", "b.db.second.sqlite3-wal"):
            (tmp_path / name).write_text("new" if name != "b.db-wal" else "old", encoding="utf-8")
        raise KeyError
    assert listing(tmp_path) == before


def budget_mem(window=4096, **switches):
    m = open_mem(window=window, **switches)
    for i in range(40):
        m.add_session("2023-01-10", [("A", f"my cat number {i} is Pamuk and likes fish " * 3),
                                     ("B", "ok " + "talk about boats " * 80)])
    return m


def tokens(m, text):
    return m.system.counter.count(text)


@pytest.mark.parametrize("switches", [{}, {"autopreset": "rules"}, {"compact_pack": True}])
@pytest.mark.parametrize("n", [6250, 10000, 50000])
def test_long_question_still_gets_evidence(n, switches):
    m = budget_mem(**switches)
    q = ("what does my cat like? " * 3000)[:n]
    out = m.recall(q)
    assert "Pamuk" in out
    assert tokens(m, out) <= compute_budget(m.system.profile, 0).available
    assert m.load(q)


def test_plain_memory_system_still_refuses_a_task_too_long():
    m = budget_mem()
    ms = MemorySystem.open(None, m.system.embedder, "tiny-4k")
    with pytest.raises(BudgetExceeded):
        ms.start_task("x " * 20000)


def test_load_honours_date_filter():
    m = open_mem(date_search="filter")
    m.add_session("2023-01-10", [("A", "my cat is Pamuk")], sid="jan")
    m.add_session("2023-05-10", [("A", "my cat is Duman")], sid="may")
    q = "what did I say about my cat in May 2023?"
    m.recall(q)
    last = m.last_period()
    m.recall("cat")
    ids = m.load(q)
    assert ids and all(i.startswith("may") for i in ids)
    assert last and m.last_period() is None


@pytest.mark.parametrize("window", [2048, 3000, 4096, 8192])
@pytest.mark.parametrize("files", [False, True])
def test_no_match_note_fits_the_budget(tmp_path, window, files):
    m = budget_mem(window, no_match="flag", files=files, files_text=files)
    if files:
        (tmp_path / "n.txt").write_text("boats", encoding="utf-8")
        m.add_file(tmp_path / "n.txt", date="2023-01-10")
    out = m.recall("zxqv wvut qqpl?")
    if m.last_match()["decision"] == "no_match":
        assert out.startswith("Note:") and "\n" in out
        assert tokens(m, out) <= m.system._rebudget().limbo_tokens
    else:
        assert files


def test_reserve_ramp_is_monotonic_and_keeps_fixed_windows():
    want = {4096: 1024, 8192: 1024, 16384: 1024, 32768: 4096, 65536: 4096, 131072: 8192}
    assert {w: profile_for_window(w).output_reserve for w in want} == want
    room = [compute_budget(profile_for_window(w), 0).limbo_tokens
            for w in [*range(16000, 21000), *range(65000, 71000)]]
    assert room == sorted(room)


def test_edit_returns_all_ids_of_the_turn():
    m = open_mem()
    long = "alpha words here. " * 100 + "beta words here. " * 100
    m.add_session("2023-01-10", [("A", "short"), ("A", long)], sid="s")
    parts = [i for i in ("s:00001", "s:00001#p2", "s:00001#p3") if m.system.store.get_node(i) is not None]
    assert len(parts) > 1
    assert m.edit("s:00001", long) == parts
    assert m.edit("s:00001", long + "gamma.") == parts
    assert m.edit("s:00000", "short") == ["s:00000"]


@pytest.mark.parametrize("user", [None, "bob"])
def test_tools_call_takes_the_lock(tmp_path, user):
    m = open_mem(tmp_path / "m.db")
    m.add_session("2023-01-10", [("A", "my cat is Pamuk")], user=user)
    v = m.for_user(user) if user else m
    v._family.lock_timeout = 0.05
    held, free = threading.Event(), threading.Event()

    def hold():
        with v._family.lock:
            held.set()
            free.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    try:
        with pytest.raises(LockTimeout):
            v.system.tools.call("ltm_search", {"query": "cat"})
    finally:
        free.set()
        t.join()
    assert "Pamuk" in v.system.tools.call("ltm_search", {"query": "cat"})
    assert "Pamuk" in m.tool("ltm_search", {"query": "cat"}, user=user)


def test_no_match_note_never_grows_past_the_first_budget(monkeypatch):
    m = budget_mem(4096, no_match="flag")
    cls, real, budgets = type(m), type(m)._load, []

    def spy(self, question):
        out = real(self, question)
        budgets.append(self.system.limbo._last_budget)
        return out

    monkeypatch.setattr(cls, "_load", spy)
    note_seen = 0
    for n in [*range(4800, 6300, 100), 10000]:
        budgets.clear()
        out = m.recall(("zxqv wvut qqpl " * 1000)[:n])
        assert m.last_match()["decision"] == "no_match"
        note = m.system.counter.count(out.split("\n")[0] + "\n")
        if budgets[0] > note:
            note_seen += 1
            assert tokens(m, out) <= budgets[0], n
        else:
            assert len(budgets) == 1, n
    assert note_seen > 3


def test_messages_without_text():
    m = open_mem()
    ids = m.add_session("2023-01-10", [
        {"role": "user", "content": [{"type": "text", "text": "my new bike"}, {"type": "image_url", "image_url": {"url": "u"}}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "name": "x"}]},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]},
        {"role": "assistant", "content": "a fine bike"},
    ])
    assert len(ids) == 3  # tool calls hold nothing anyone said
    text = m.recall("bike")
    assert "my new bike" in text and "[image]" in text and "a fine bike" in text and "None" not in text
    assert m.add_session("2023-01-11", [{"role": "assistant", "content": None}]) == []
