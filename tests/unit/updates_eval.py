"""Pair evaluation of archive/updates.py on example lists (see updates_cases.py)."""
from __future__ import annotations

from archive import updates as U

OLD_DAY, NEW_DAY = "2023-01-10", "2023-03-05"


def _stmts(who, text, day, sid, num):
    from datetime import date
    return [U.Stmt(who, day, (day, 0, num), sid, num, c) for c in U.extract(text, date.fromisoformat(day))]


def pair_marks(item):
    if len(item) == 4:
        w1, t1, w2, t2 = item
    else:
        (t1, t2), w1, w2 = item, "Ana", "Ana"
    st = _stmts(w1, t1, OLD_DAY, "s1", 0) + _stmts(w2, t2, NEW_DAY, "s2", 0)
    return U.find_marks(st)


def evaluate(pos, neg):
    tp = [p for p in pos if any(m.old_sid == "s1" and m.new_sid == "s2" for m in pair_marks(p))]
    fn = [p for p in pos if p not in tp]
    fp = [n for n in neg if pair_marks(n)]
    return tp, fn, fp
