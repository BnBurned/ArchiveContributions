"""Eval runner (evals/README.md §4, §5).

    python -m evals.run --suite smoke
    python -m evals.run --suite test --embedder model2vec --jobs 4
    python -m evals.run --suite longmemeval --split test --limit 100

For each world: embed every node once; for each window and condition, build a
fresh store holding the world, run `setup`, walk tasks then steps, compute the
same budget for every condition from the window and the STM text, and score
each load against gold. Only `oracle` ever sees gold (R8).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path

from archive.context.assembler import frame_tokens
from archive.context.budget import compute_budget, profile_for_window
from archive.ltm import InMemoryLTM
from evals.bm25 import BM25InMemoryLTM, BM25SQLiteLTM
from evals.embedders import get_embedder
from archive.tokens import make_counter
from evals import report
from evals.bench.stm_text import render_stm
from evals.bench.world import BenchTask, World
from evals.conditions import REGISTRY, make
from evals.metrics import score_load
from evals.suites import load_worlds

DEFAULT_WINDOWS = (4096, 8192, 32768, 131072)
_CLOCK_T = datetime(2026, 1, 1, tzinfo=UTC)
_EMBEDDERS: dict[str, object] = {}


def _embedder(name: str):
    if name not in _EMBEDDERS:
        if name.startswith("shrink:"):  # "shrink:<dims>:<bits>:<embedder>" (T-125)
            from evals.embed_cache import ShrunkEmbedder

            _, dims, bits, inner = name.split(":", 3)
            _EMBEDDERS[name] = ShrunkEmbedder(_embedder(inner), int(dims), int(bits))
        elif name.startswith("cache:"):  # resumable runs (evals/embed_cache.py)
            from evals.embed_cache import CachedEmbedder

            _EMBEDDERS[name] = CachedEmbedder(name.removeprefix("cache:"))
        else:
            _EMBEDDERS[name] = get_embedder(name)
    return _EMBEDDERS[name]


_XR: dict[str, object] = {}


def _cross_encoder(spec: str):
    """spec = "<model.onnx>,<tokenizer.json>[,<cache.sqlite3>]"; one per process."""
    if spec not in _XR:
        from archive.rerank import CrossEncoder

        parts = spec.split(",")
        _XR[spec] = CrossEncoder(parts[0], parts[1], cache_path=parts[2] if len(parts) > 2 else None)
    return _XR[spec]


def blind(bt: BenchTask) -> BenchTask:
    return replace(bt, gold=frozenset(), step_gold={}, gold_tags={})


def build_store(world: World, embedder, vectors, kind: str = "memory", text_rank=("tfidf", 1.2, 0.75),
                extras: dict | None = None):
    mode, k1, b = text_rank
    opts = {"k1": k1, "b": b} if mode == "bm25" else {}
    if kind == "sqlite":
        if mode == "bm25":
            cls = BM25SQLiteLTM
        else:
            from archive.ltm.sqlite_store import SQLiteLTM as cls
        store = cls(":memory:", embedder.embedder_id, clock=lambda: _CLOCK_T, **opts)
    else:
        cls = BM25InMemoryLTM if mode == "bm25" else InMemoryLTM
        store = cls(embedder.embedder_id, clock=lambda: _CLOCK_T, **opts)
    for node, vec in zip(world.nodes, vectors, strict=True):
        store.add_node(node, vec, index_extra=(extras or {}).get(node.id, ""))
    for edge in world.edges:
        store.add_edge(edge)
    for ep in world.episodes:
        store.add_episode(ep)
    return store


def run_world(
    world: World,
    world_index: int,
    conditions: list[str],
    overrides: dict[str, dict],
    windows: Iterable[int],
    embedder_name: str,
    store_kind: str = "memory",
    rerank_name: str = "",
    text_rank: tuple = ("tfidf", 1.2, 0.75),
    counter_spec: str = "char",
    audit_spec: str = "",
    xr_spec: str = "",
    ctx_index: str = "",
) -> list[dict]:
    embedder = _embedder(embedder_name)
    reranker = _embedder(rerank_name) if rerank_name else None
    # counters are built per process (spawned workers build their own)
    counter = make_counter(counter_spec)
    audit = make_counter(audit_spec) if audit_spec else None
    print(f"[worker] archive={__import__('archive').__file__} evals={__import__('evals').__file__}", file=sys.stderr)
    xr = _cross_encoder(xr_spec) if xr_spec else None
    texts = [n.embed_text() for n in world.nodes]
    extras: dict[str, str] = {}
    if ctx_index:  # change C: only index/embedding text changes, rendering untouched
        from evals.ctxindex import index_plan

        plan = index_plan(world, ctx_index)
        texts = [plan[n.id][0] if n.id in plan else t for n, t in zip(world.nodes, texts, strict=True)]
        extras = {i: x for i, (_, x) in plan.items() if x}
    vectors = embedder.embed(texts) if texts else []
    world_id = f"{world.suite}:{world.seed}:{world_index}"
    stm_texts = {
        (bt.task.id, s.id if s else ""): render_stm(bt, s)
        for bt in world.tasks
        for s in (None, *bt.steps)
    }
    rows: list[dict] = []
    for window in windows:
        profile = profile_for_window(window)
        for cname in conditions:
            cond = make(cname, **overrides.get(cname, {}))
            store = build_store(world, embedder, vectors, store_kind, text_rank, extras)
            cond.setup(world, store, embedder, counter)
            if xr is not None:  # cross-encoder (phase 2, E); used when xr_pool > 0
                if hasattr(cond, "limbo"):
                    cond.limbo.cross_encoder = xr
                else:
                    cond.cross_encoder = xr
            if reranker is not None and hasattr(cond, "limbo"):
                cond.limbo.reranker = reranker  # two-stage mode (ADR-0017)
            prev_gold = None
            for bt in world.tasks:
                given = bt if cname == "oracle" else blind(bt)
                for step in (None, *bt.steps):
                    stm_text = stm_texts[(bt.task.id, step.id if step else "")]
                    budget = compute_budget(profile, frame_tokens(stm_text, counter)).limbo_tokens
                    res = cond.load(given, step, stm_text, budget)
                    if res.tokens > budget:
                        raise AssertionError(f"{cname} used {res.tokens} > budget {budget}")
                    gold = bt.gold if step is None else bt.step_gold.get(step.id, frozenset())
                    m = score_load(res.node_ids, gold, bt.gold_tags,
                                   prev_gold if step is None else None)  # fmt: skip
                    rows.append({
                        "suite": world.suite, "world": world_id, "seed": world.seed,
                        "condition": cname, "window": window, "task": bt.task.id,
                        "step": step.id if step else "", "budget": budget,
                        "tokens": res.tokens, "ms": round(res.elapsed_ms, 3), **m,
                    })  # fmt: skip
                    if audit is not None:  # same text counted by a second counter
                        rows[-1]["tokens_audit"] = audit.count(res.text)
                prev_gold = bt.gold
            store.close()
    return rows


def _job(args):
    return run_world(*args)


def parse_sets(items: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for item in items:
        key, _, raw = item.partition("=")
        cond, _, param = key.partition(".")
        if not cond or not param or not _:
            raise SystemExit(f"--set expects cond.param=value, got {item!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        out.setdefault(cond, {})[param] = value
    return out


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.run")
    p.add_argument("--suite", required=True)
    p.add_argument("--split", default=None)
    p.add_argument("--seeds", default=None, help="comma list, overrides the suite's seeds")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--windows", default=",".join(map(str, DEFAULT_WINDOWS)))
    p.add_argument("--embedder", default="hashing")
    p.add_argument(
        "--rerank", default="", help="two-stage mode: embedder that re-orders Limbo's pool"
    )
    p.add_argument("--conditions", default=None, help="comma list; default: all registered")
    p.add_argument("--set", dest="sets", action="append", default=[])
    p.add_argument("--out-dir", default="evals/reports")
    p.add_argument("--store", choices=["memory", "sqlite"], default="memory")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--tag", default="", help="suffix for the report file name")
    p.add_argument("--system", default="limbo", help="condition the paired tables compare")
    p.add_argument("--text-rank", choices=["tfidf", "bm25"], default="tfidf",
                   help="text_search scoring of every store in the run (default: old tf-idf)")
    p.add_argument("--bm25-k1", type=float, default=1.2)
    p.add_argument("--bm25-b", type=float, default=0.75)
    p.add_argument("--counter", default="char",
                   help='token counter: "char" (3.5 chars/token) or a tokenizer.json path')
    p.add_argument("--audit-counter", default="",
                   help="also count each loaded text with this counter (column tokens_audit)")
    p.add_argument("--xr", default="", help="cross-encoder: model.onnx,tokenizer.json[,cache.sqlite3]")
    p.add_argument("--ctx-index", default="", choices=["", "prev", "noprev"],
                   help="context-enriched index/embedding text (change C); rendering unchanged")
    p.add_argument("--ids", default="",
                   help="file with one world id (meta id: LoCoMo sample, LongMemEval question) per line; "
                        "only these worlds run")
    a = p.parse_args(argv)

    conditions = a.conditions.split(",") if a.conditions else sorted(REGISTRY)
    unknown = [c for c in conditions if c not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown conditions {unknown}; known: {sorted(REGISTRY)}")
    windows = [int(w) for w in a.windows.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else None
    overrides = parse_sets(a.sets)

    t0 = time.perf_counter()
    worlds = load_worlds(a.suite, a.split, a.limit, seeds)
    if a.ids:
        keep = {x.strip() for x in Path(a.ids).read_text().split() if x.strip()}
        worlds = (w for w in worlds if str(w.meta.get("id")) in keep)
    jobs = ((w, i, conditions, overrides, windows, a.embedder, a.store, a.rerank,
             (a.text_rank, a.bm25_k1, a.bm25_b), a.counter, a.audit_counter, a.xr, a.ctx_index)
            for i, w in enumerate(worlds))  # fmt: skip
    rows: list[dict] = []
    if a.jobs > 1:
        with get_context("spawn").Pool(a.jobs) as pool:
            for r in pool.imap(_job, jobs):
                rows.extend(r)
    else:
        for j in jobs:
            rows.extend(_job(j))
    elapsed = time.perf_counter() - t0

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    stem = f"{datetime.now(UTC):%Y-%m-%d}-{sha}-{a.suite}"
    stem += f"-{a.split}" if a.split else ""
    # model ids like "fastembed:org/model" must not become directories in the file name
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in a.embedder)
    stem += f"-{safe}" if a.embedder != "hashing" else ""
    if a.rerank:
        stem += "-rerank_" + "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in a.rerank)
    stem += f"-{a.tag}" if a.tag else ""
    csv_path, md_path = out / f"{stem}.csv", out / f"{stem}.md"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    config = {
        "suite": a.suite, "split": a.split, "seeds": seeds, "limit": a.limit,
        "windows": windows, "embedder": a.embedder, "rerank": a.rerank, "store": a.store,
        "text_rank": [a.text_rank, a.bm25_k1, a.bm25_b], "counter": a.counter,
        "audit_counter": a.audit_counter, "xr": a.xr, "ctx_index": a.ctx_index,
        "conditions": conditions, "set": overrides, "git": sha, "system": a.system,
        "elapsed_s": round(elapsed, 1), "rows": len(rows), "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
    }  # fmt: skip
    md_path.write_text(report.render(rows, config), encoding="utf-8")
    print(f"wrote {md_path} and {csv_path} ({len(rows)} rows, {elapsed:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
