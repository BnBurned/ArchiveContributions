"""python -m evals.public.inspect longmemeval|locomo [--split S] [--limit N]"""

from __future__ import annotations

import argparse
import importlib
import time
from collections import Counter


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.public.inspect")
    p.add_argument("suite", choices=["longmemeval", "locomo"])
    p.add_argument("--split", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--quiet", action="store_true", help="totals only")
    a = p.parse_args(argv)
    mod = importlib.import_module(f"evals.public.{a.suite}")
    t0 = time.perf_counter()
    tot: Counter[str] = Counter()
    tags: Counter[str] = Counter()
    for w in mod.load_worlds(split=a.split, limit=a.limit):
        gold = sum(len(t.gold) for t in w.tasks)
        row = {"nodes": len(w.nodes), "edges": len(w.edges), "episodes": len(w.episodes),
               "tasks": len(w.tasks), "gold": gold}  # fmt: skip
        tot.update(row)
        tot["worlds"] += 1
        for t in w.tasks:
            for g in t.gold:
                tags.update(t.gold_tags.get(g, ()))
        if not a.quiet:
            print(w.meta.get("id"), row)
    print("totals", dict(tot))
    print("gold tags", dict(sorted(tags.items())))
    print("adapter stats", vars(mod.STATS))
    print("skipped", mod.SKIPPED if isinstance(mod.SKIPPED, dict) else len(mod.SKIPPED))
    print(f"load time {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
