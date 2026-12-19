"""LoCoMo as Worlds: one world per conversation, one task per QA (file order).

Gold = turns whose dia_id is in `evidence`. Category 5 (adversarial, no
answer) and QAs with no resolvable evidence are skipped and counted.
Split: dev = conversations 1 and 2 in file order, test = 3 to 10.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

from archive.contracts import Task
from evals.bench.world import BenchTask, World
from evals.public.common import FALLBACK_START, Session, Stats, Turn, build_world, parse_date

DEFAULT_PATH = Path("evals/data/locomo10.json")
DATE_FORMATS = ["%I:%M %p on %d %B, %Y", "%I:%M %p on %d %b, %Y", "%d %B %Y"]
STATS = Stats()
SKIPPED: dict[str, int] = {"adversarial": 0, "no_evidence": 0, "unknown_evidence_ids": 0}
_SESSION = re.compile(r"^session_(\d+)$")


def _evidence(raw) -> list[str]:
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            raw = [raw]
    out: list[str] = []
    for item in raw or []:
        out.extend(x.strip() for x in re.split(r"[;,]", str(item)) if x.strip())
    return out


def to_world(conv: dict, index: int, stats: Stats | None = None) -> World:
    stats = STATS if stats is None else stats
    sample = conv.get("sample_id", f"conv{index}")
    c = conv["conversation"]
    nums = sorted(int(m.group(1)) for k in c if (m := _SESSION.match(k)))
    sessions: list[Session] = []
    dia: dict[str, str] = {}
    for k, n in enumerate(nums):
        raw = c.get(f"session_{n}_date_time", "")
        when = parse_date(raw, DATE_FORMATS, FALLBACK_START + timedelta(days=k), stats)
        s = Session(f"loc:{sample}:S{n}", f"session {n} {when:%Y-%m-%d}", when)
        for t in c[f"session_{n}"]:
            nid = f"loc:{sample}:{t['dia_id']}"
            text = t.get("text", "")
            if t.get("blip_caption"):
                text += f" [shares an image: {t['blip_caption']}]"
            s.turns.append(Turn(nid, t.get("speaker", "speaker"), text))
            dia[t["dia_id"]] = nid
        sessions.append(s)
    tasks: list[BenchTask] = []
    for i, qa in enumerate(conv.get("qa", [])):
        cat = str(qa.get("category", ""))
        if cat == "5":
            SKIPPED["adversarial"] += 1
            continue
        ids = _evidence(qa.get("evidence"))
        gold = {dia[e] for e in ids if e in dia}
        SKIPPED["unknown_evidence_ids"] += sum(1 for e in ids if e not in dia)
        if not gold:
            SKIPPED["no_evidence"] += 1
            continue
        tasks.append(BenchTask(
            task=Task(f"q:{sample}:{i}", str(qa["question"]), ""),
            steps=(),
            gold=frozenset(gold),
            step_gold={},
            gold_tags={g: frozenset({f"cat{cat}"}) for g in gold},
            lang="en",
            meta={"category": cat, "answer": str(qa.get("answer", ""))},
        ))  # fmt: skip
    return build_world("locomo", index, sessions, tasks, {"id": sample}, stats)


def load_worlds(
    split: str | None = None, limit: int | None = None, path: str | Path | None = None
) -> Iterator[World]:
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        raise SystemExit(f"{p} missing: run python scripts/fetch_public.py locomo")
    data = json.loads(p.read_text(encoding="utf-8"))
    if split not in (None, "dev", "test"):
        raise ValueError(f"split must be dev, test or None, not {split!r}")
    items = list(enumerate(data))
    if split == "dev":
        items = items[:2]
    elif split == "test":
        items = items[2:]
    for n, (index, conv) in enumerate(items):
        if limit is not None and n >= limit:
            return
        yield to_world(conv, index)
