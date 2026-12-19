"""Re-grade stored AMB answers with another judge model (ADR-0018).

NVIDIA retired the judge behind every earlier run (Mistral Large 4, end of life
2026-12-15). The answers are stored in each run's output file, so a new judge can
grade them without regenerating anything. This writes a parallel output file with
the new verdicts and keeps the old ones in `correct_prev` / `judge_reason_prev`,
so both judges can be compared question by question.

    python -m evals.amb.rejudge <in.json> <out.json>

Judge: OMB_JUDGE_LLM / OMB_JUDGE_MODEL, exactly as `evals.amb.run`; pacing by the
same process-wide OMB_RPM throttle. The judge prompt is the dataset's own (AMB's
`get_judge_prompt_fn` or `build_judge_prompt`), as in a normal run. Resumable: an
existing <out.json> is read and its graded questions are skipped.

REJUDGE_ONLY_DEFERRED=1 grades only rows a deferred-judge run left as "DEFERRED"
(`OMB_JUDGE_LLM=defer`) and keeps every other verdict as it is.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from evals.amb.run import DEFERRED, ENDPOINTS, _compat_llm, stub_optional


def _judge_and_prompt(dataset_name: str):
    stub_optional()
    os.environ.setdefault("GEMINI_API_KEY", "unused-no-gemini-llm-selected")
    from memory_bench import llm as amb_llm
    from memory_bench.dataset import get_dataset
    from memory_bench.judge import GeminiJudge

    for name in ENDPOINTS:
        amb_llm.REGISTRY[name] = _compat_llm(name)
    dataset = get_dataset(dataset_name)
    judge = GeminiJudge(llm=amb_llm.get_judge_llm())

    def prompt_fn(row):
        meta = row.get("meta") or {}
        if hasattr(dataset, "get_judge_prompt_fn"):
            return dataset.get_judge_prompt_fn(
                meta.get("question_type") or meta.get("category"), meta=meta
            )
        return dataset.build_judge_prompt

    return judge, prompt_fn


def main(argv: list[str] | None = None) -> int:
    src, dst = (argv or sys.argv[1:])[:2]
    with open(src, encoding="utf-8") as fh:
        data = json.load(fh)
    judge, prompt_fn = _judge_and_prompt(data["dataset"])
    model = os.environ.get("OMB_JUDGE_MODEL", "")
    done: dict[str, dict] = {}
    if os.path.exists(dst):
        with open(dst, encoding="utf-8") as fh:
            done = {r["query_id"]: r for r in json.load(fh)["results"]}
    lock = threading.Lock()
    rows = data["results"]
    only_deferred = os.environ.get("REJUDGE_ONLY_DEFERRED") == "1"

    def grade(row: dict) -> dict:
        if row["query_id"] in done:
            return done[row["query_id"]]
        out = dict(row, correct_prev=row.get("correct"), judge_reason_prev=row.get("judge_reason"))
        if only_deferred and row.get("judge_reason") != DEFERRED:
            return out  # graded at answer time by the current judge
        if not (row.get("context") or "").strip() and data.get("mode") == "rag":
            return out  # AMB marks an empty context wrong without asking the judge
        res = judge.score(
            row.get("query", ""),
            row.get("answer") or "",
            row.get("gold_answers") or [],
            prompt_fn(row),
        )
        out.update(correct=bool(res.correct), judge_reason=res.reason)
        return out

    def save(results: list[dict]) -> None:
        n = len(results)
        summary = {k: v for k, v in data.items() if k != "results"}
        summary.update(
            judge_llm=model or summary.get("judge_llm"),
            judge_llm_prev=data.get("judge_llm"),
            total_queries=n,
            correct=sum(bool(r["correct"]) for r in results),
            accuracy=(sum(bool(r["correct"]) for r in results) / n) if n else 0.0,
            results=results,
        )
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        tmp = dst + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False)
        os.replace(tmp, dst)

    results: dict[str, dict] = dict(done)
    with ThreadPoolExecutor(int(os.environ.get("OMB_CONCURRENCY", "16"))) as pool:
        for i, out in enumerate(pool.map(grade, rows), 1):
            with lock:
                results[out["query_id"]] = out
                if i % 50 == 0:
                    save([results[r["query_id"]] for r in rows if r["query_id"] in results])
                    print(f"{dst}: {i}/{len(rows)}", flush=True)
    final = [results[r["query_id"]] for r in rows]
    save(final)
    n = len(final)
    new = sum(bool(r["correct"]) for r in final) / n
    old = sum(bool(r["correct_prev"]) for r in final) / n
    agree = sum(bool(r["correct"]) == bool(r["correct_prev"]) for r in final) / n
    print(
        f"done {dst}: {n} graded, accuracy {new:.4f} (previous judge {old:.4f}), "
        f"agreement {agree:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
