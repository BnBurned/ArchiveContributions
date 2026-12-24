"""vB5: dates of sessions that run past midnight, and the bounded term-count cache."""

from archive.ltm import sqlite_store
from archive.vb7 import Archive

NANO = {"embedder": "hashing", "resolve_dates": False}


def test_late_session_resolves_dates_from_its_own_day():
    mem = Archive.open(None, config={**NANO, "resolve_dates": True})
    mem.add_session("2023-05-08T23:59:58", [("A", "hello there")] * 5 + [("A", "I saw Rex yesterday")])
    text = mem.recall("When did I see Rex?")
    assert "2023-05-07" in text or "7 May 2023" in text


def test_term_count_cache_is_bounded_and_does_not_change_results(tmp_path, monkeypatch):
    mem = Archive.open(str(tmp_path / "m.db"), config=NANO)
    mem.add_session("2023-05-08", [("A", f"cat number {i}") for i in range(30)])
    want = mem.system.store.text_search("cat number 7", 10)
    monkeypatch.setattr(sqlite_store, "COUNTED_MAX", 3)
    mem.add_session("2023-05-08", [("A", "zebra")], sid="z")
    mem.forget(sid="z")
    assert mem.system.store.text_search("cat number 7", 10) == want
