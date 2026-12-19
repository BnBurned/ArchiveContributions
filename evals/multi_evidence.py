"""Multi-evidence scorecard for T-111 research conditions.

    python -m evals.multi_evidence --runs evals/reports/<run>.csv ... \
        --baseline limbo --out evals/reports/<date>-<sha>-research-<area>.md

A task is multi-evidence when its gold set has 2+ nodes (`n_gold`, written by
evals/metrics.py since T-111). Units are tasks: a task's load points (task start
and its steps) are averaged first, as in evals/report.py. For every suite and
window the report gives, per condition:

- recall and full support on multi-evidence tasks (the target),
- recall and full support on all tasks (a method must not buy the target with
  losses elsewhere),
- paired difference to `--baseline` on the same tasks, with a 95% bootstrap CI,
- mean tokens and mean load ms.

`--score` adds the selection score used for frozen configs: sum over suites and
windows 4096 and 8192 of (recall + full_support), on all tasks and on
multi-evidence tasks.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from collections import defaultdict
from datetime import date
from pathlib import Path

from evals.stats import bootstrap_ci, paired_bootstrap

SCORE_WINDOWS = (4096, 8192)


def _f(x: str) -> float | None:
    return None if x in ("", None) else float(x)


def read_rows(paths: list[str]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if "n_gold" not in r:
                    raise SystemExit(f"{p}: no n_gold column; rerun with T-111 evals/metrics.py")
                rows.append(r)
    return rows


def units(rows: list[dict]) -> dict[tuple, dict]:
    """(suite, window, condition, world, task) -> task-level means and flags."""
    acc: dict[tuple, dict] = {}
    for r in rows:
        rec = _f(r["recall"])
        if rec is None:  # a load point with no gold
            continue
        k = (r["suite"], int(r["window"]), r["condition"], r["world"], r["task"])
        u = acc.setdefault(k, {"recall": [], "full": [], "tokens": [], "ms": [], "multi": False})
        u["recall"].append(rec)
        u["full"].append(_f(r["full_support"]))
        u["tokens"].append(float(r["tokens"]))
        u["ms"].append(float(r["ms"]))
        u["multi"] = u["multi"] or float(r["n_gold"]) >= 2
    out = {}
    for k, u in acc.items():
        n = len(u["recall"])
        out[k] = {
            "recall": sum(u["recall"]) / n,
            "full": sum(u["full"]) / n,
            "tokens": sum(u["tokens"]) / n,
            "ms": sum(u["ms"]) / n,
            "multi": u["multi"],
        }
    return out


def table(us: dict[tuple, dict], baseline: str) -> tuple[list[str], dict]:
    by: dict[tuple, dict[tuple, dict]] = defaultdict(dict)  # (suite, window, cond) -> task -> unit
    for (suite, window, cond, world, task), u in us.items():
        by[(suite, window, cond)][(world, task)] = u
    lines: list[str] = []
    score: dict[str, dict[str, float]] = defaultdict(lambda: {"all": 0.0, "multi": 0.0})
    for suite, window in sorted({(s, w) for s, w, _ in by}):
        conds = sorted(c for s, w, c in by if (s, w) == (suite, window))
        base = by.get((suite, window, baseline), {})
        n_multi = sum(u["multi"] for u in base.values())
        lines += [
            f"### {suite}, window {window} ({len(base)} tasks, {n_multi} multi-evidence)",
            "",
            "| Condition | Multi recall | Multi full support | Δ multi recall vs "
            f"{baseline} | Δ multi full support | All recall | All full support | "
            "Δ all recall | Tokens | ms |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in conds:
            cu = by[(suite, window, c)]
            tasks = sorted(cu)
            multi = [t for t in tasks if cu[t]["multi"]]

            def m(ts, key, cu=cu):
                return bootstrap_ci([cu[t][key] for t in ts])[0] if ts else float("nan")

            def d(ts, key, cu=cu, c=c, base=base):
                ts = [t for t in ts if t in base]
                if not ts or c == baseline:
                    return "-"
                mean, lo, hi, _ = paired_bootstrap([cu[t][key] for t in ts],
                                                   [base[t][key] for t in ts])  # fmt: skip
                return f"{mean:+.3f} [{lo:+.3f}, {hi:+.3f}]"

            lines.append(
                f"| {c} | {m(multi, 'recall'):.3f} | {m(multi, 'full'):.3f} | "
                f"{d(multi, 'recall')} | {d(multi, 'full')} | {m(tasks, 'recall'):.3f} | "
                f"{m(tasks, 'full'):.3f} | {d(tasks, 'recall')} | {m(tasks, 'tokens'):.0f} | "
                f"{m(tasks, 'ms'):.1f} |"
            )
            if window in SCORE_WINDOWS:
                score[c]["all"] += m(tasks, "recall") + m(tasks, "full")
                score[c]["multi"] += (m(multi, "recall") + m(multi, "full")) if multi else 0.0
        lines.append("")
    return lines, score


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals.multi_evidence")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline", default="limbo")
    ap.add_argument("--label", default="")
    ap.add_argument("--note", action="append", default=[])
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    us = units(read_rows(a.runs))
    body, score = table(us, a.baseline)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    lines = [
        f"# Multi-evidence scorecard{': ' + a.label if a.label else ''}",
        "",
        f"Generated by `python -m evals.multi_evidence` on {date.today()} at "
        f"`{sha.stdout.strip()}`. Runs: {', '.join(Path(p).name for p in a.runs)}.",
        "Multi-evidence = gold set of 2+ nodes. Δ = paired mean difference to "
        f"`{a.baseline}` on the same tasks, 95% bootstrap CI.",
        "",
        *[f"- {n}" for n in a.note],
        "",
        *body,
    ]
    if a.score:
        lines += [
            f"## Selection score (sum over suites, windows {', '.join(map(str, SCORE_WINDOWS))})",
            "",
            "| Condition | All tasks: recall + full support | "
            "Multi-evidence: recall + full support |",
            "|---|---|---|",
            *[
                f"| {c} | {s['all']:.3f} | {s['multi']:.3f} |"
                for c, s in sorted(score.items(), key=lambda kv: -kv[1]["multi"])
            ],
        ]
    text = "\n".join(lines) + "\n"
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
