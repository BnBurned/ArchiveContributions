"""Compact comparison of eval CSVs (for dev tuning; reports stay the record).

python -m evals.summarize evals/reports/*.csv [--metric recall,full_support,leak]
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def summarize(paths: list[str], metrics: list[str]) -> str:
    acc: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    windows: set[int] = set()
    for p in paths:
        tag = Path(p).stem
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (tag, r["condition"])
                w = int(r["window"])
                windows.add(w)
                for m in metrics:
                    if r.get(m) not in ("", None):
                        acc[key][f"{m}@{w}"].append(float(r[m]))
    cols = [f"{m}@{w}" for m in metrics for w in sorted(windows)]
    lines = ["| run | condition | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for (tag, cond), vals in sorted(acc.items()):
        cells = [f"{sum(v) / len(v):.3f}" if (v := vals.get(c)) else "-" for c in cols]
        lines.append(f"| {tag} | {cond} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.summarize")
    p.add_argument("paths", nargs="+")
    p.add_argument("--metric", default="recall,full_support,leak")
    a = p.parse_args(argv)
    print(summarize(a.paths, a.metric.split(",")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
