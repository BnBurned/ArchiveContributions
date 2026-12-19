"""LoCoMo dev data for AIOMemory checks (vB3.AIO.2): sessions, tasks and gold turn ids.

    for world, sessions, tasks in dev_worlds():
        mem = AIOMemory.open(None, window=8192); gold_of = feed(mem, sessions)
        got = set(mem.load(task.task.title)); gold = [i for g in task.gold for i in gold_of[g]]

Gold is matched by stored node id (a split turn counts every part), never by text.
"""
from __future__ import annotations

import evals.public.common as common
import evals.public.locomo as loc
from evals.public.common import split_text


def dev_worlds(suite=loc):
    """[(world id, sessions, tasks)] of the LoCoMo dev split (2 conversations)."""
    cap: list = []
    orig = common.build_world

    def grab(s, seed, sessions, tasks, meta, stats, *a, **k):
        cap.append((sessions, tasks, meta))
        return orig(s, seed, sessions, tasks, meta, stats, *a, **k)

    suite.build_world = grab
    try:
        for _ in suite.load_worlds("dev"):
            sessions, tasks, meta = cap[-1]
            yield meta["id"], sessions, tasks
    finally:
        suite.build_world = orig


def feed(mem, sessions) -> dict[str, list[str]]:
    """Add every session; returns {dataset turn id: [stored node ids]}."""
    gold_of: dict[str, list[str]] = {}
    for n, s in enumerate(sessions):  # fixed session ids: node ids (and tie breaks) repeat across runs
        ids = mem.add_session(s.when.isoformat(), [(t.speaker, t.text) for t in s.turns], sid=f"s{n:03d}")
        k = 0
        for t in s.turns:
            if not t.text or not t.text.strip():
                continue
            n = len(split_text(t.text)) if mem.split_long_turns else 1
            gold_of[t.node_id] = ids[k : k + n]
            k += n
        assert k == len(ids)
    return gold_of
