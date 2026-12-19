"""LongMemEval-S (MIT) as Worlds: one world per question over its own haystack.

Gold = turns with has_answer true; if none, every turn of the answer sessions
(tagged `session_level`). Abstention questions (ids ending `_abs`, 30 of 500)
test whether the reader declines, not retrieval: skipped and counted, as are
questions with empty gold. Split: dev = first 20% of questions in file order, test = rest.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

from archive.contracts import Task
from evals.bench.world import BenchTask, World
from evals.public.common import FALLBACK_START, Session, Stats, Turn, build_world, parse_date

DEFAULT_PATH = Path("evals/data/longmemeval_s_cleaned.json")
DATE_FORMATS = ["%Y/%m/%d (%a) %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%d"]
DEV_SHARE = 0.2
STATS = Stats()
SKIPPED: list[str] = []


def _true(v) -> bool:
    return v is True or str(v).strip().lower() == "true"


SPLIT_SEED = "archive-lme-2026-12-04"  # ADR-0015


def dev_ids(data: list[dict]) -> set[str]:
    """ADR-0015: dev = DEV_SHARE of each question type, drawn with a fixed seed.

    The first 20% by file order (the split before ADR-0015) held only two of the
    six question types, so tuning never saw temporal reasoning, knowledge updates,
    assistant-side or preference questions."""
    by_type: dict[str, list[str]] = {}
    for q in data:
        by_type.setdefault(str(q.get("question_type", "?")), []).append(str(q["question_id"]))
    out: set[str] = set()
    for qtype, ids in sorted(by_type.items()):
        k = round(len(ids) * DEV_SHARE)
        out.update(random.Random(f"{SPLIT_SEED}:{qtype}").sample(sorted(ids), k))
    return out


def _split(items: list, split: str | None) -> list:
    """`items` are (index, question) pairs over the whole file."""
    if split is None:
        return items
    dev = dev_ids([q for _, q in items])
    if split == "dev":
        return [(i, q) for i, q in items if q["question_id"] in dev]
    if split == "test":
        return [(i, q) for i, q in items if q["question_id"] not in dev]
    raise ValueError(f"split must be dev, test or None, not {split!r}")


def to_world(q: dict, index: int, stats: Stats | None = None) -> World | None:
    stats = STATS if stats is None else stats
    qid = q["question_id"]
    if qid.endswith("_abs"):  # abstention tests the reader, not retrieval
        SKIPPED.append(qid)
        return None
    sessions: list[Session] = []
    gold: set[str] = set()
    answer_sessions = set(q.get("answer_session_ids") or [])
    by_session: dict[str, list[str]] = {}
    for k, (sid, date, turns) in enumerate(
        zip(q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"], strict=True)
    ):
        when = parse_date(date, DATE_FORMATS, FALLBACK_START + timedelta(days=k), stats)
        # haystack position k disambiguates the 13 questions that repeat a session id
        s = Session(f"lme:{qid}:{k}:{sid}", f"session {sid} {when:%Y-%m-%d}", when)
        for i, t in enumerate(turns):
            nid = f"lme:{qid}:{k}:{sid}:{i}"
            s.turns.append(Turn(nid, t.get("role", "user"), t.get("content") or ""))
            by_session.setdefault(sid, []).append(nid)
            if _true(t.get("has_answer")):
                gold.add(nid)
        sessions.append(s)
    tags = {q["question_type"]}
    if not gold:
        for sid in answer_sessions:
            gold.update(by_session.get(sid, []))
        tags.add("session_level")
    if not gold:
        SKIPPED.append(qid)
        return None
    task = BenchTask(
        task=Task(f"q:{qid}", q["question"], f"Question date: {q.get('question_date', '')}"),
        steps=(),
        gold=frozenset(gold),
        step_gold={},
        gold_tags={g: frozenset(tags) for g in gold},
        lang="en",
        meta={"question_type": q["question_type"], "answer": str(q.get("answer", ""))},
    )
    return build_world("longmemeval", index, sessions, [task],
                       {"id": qid, "question_type": q["question_type"]}, stats)  # fmt: skip


def load_worlds(
    split: str | None = None, limit: int | None = None, path: str | Path | None = None
) -> Iterator[World]:
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise SystemExit(f"{p} missing: run python scripts/fetch_public.py longmemeval")
    with p.open(encoding="utf-8") as f:
        data = json.load(f)
    items = _split(list(enumerate(data)), split)
    del data
    n = 0
    for index, q in items:
        if limit is not None and n >= limit:
            return
        w = to_world(q, index)
        if w is not None:
            n += 1
            yield w
