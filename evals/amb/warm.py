"""Fill the AMB embedding cache before a run (ADR-0017).

    ARCHIVE_AMB_EMBED_CACHE=vec.sqlite3 python -m evals.amb.warm \
        --dataset longmemeval --split s [--category conv-41,conv-42]

Builds every isolation unit's graph exactly as the provider will (same documents,
`build_unit`, split long turns for v5/v6) and embeds each distinct node text once into
the cache. The provider then reads its vectors from the cache in every window's run,
so a held-out sweep embeds once instead of once per window, and an interrupted warm
resumes where it stopped. Run it in the AMB environment (it loads AMB's datasets).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from evals.amb.graph import build_unit
from evals.amb.provider import _embedder
from evals.amb.run import stub_optional

stub_optional()
from memory_bench.dataset import get_dataset  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.amb.warm")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--category", default="", help="comma list, as for the AMB run")
    p.add_argument("--chunk", type=int, default=1024, help="texts per cache commit")
    a = p.parse_args(argv)
    if not os.environ.get("ARCHIVE_AMB_EMBED_CACHE"):
        raise SystemExit("set ARCHIVE_AMB_EMBED_CACHE to the cache file the runs will use")
    config = os.environ.get("ARCHIVE_AMB_CONFIG", "v6")
    name = os.environ.get(
        "ARCHIVE_AMB_EMBEDDER", "gemma" if config in ("v6", "v7") else "model2vec"
    )

    ds = get_dataset(a.dataset)
    docs = []
    for cat in a.category.split(",") if a.category else [None]:
        docs.extend(ds.load_documents(a.split, cat))
    units: dict[str, list] = {}
    for doc in docs:
        units.setdefault(doc.user_id or "", []).append(doc)
    texts: dict[str, None] = {}
    for key, unit_docs in units.items():
        graph = build_unit(key or "all", unit_docs, split=config in ("v5", "v6", "v7"))
        texts.update(dict.fromkeys(n.embed_text() for n in graph.world.nodes))
    todo = list(texts)
    emb = _embedder(name)
    print(f"{len(units)} units, {len(todo)} distinct node texts, embedder {emb.embedder_id}",
          flush=True)  # fmt: skip
    t0 = time.perf_counter()
    for i in range(0, len(todo), a.chunk):
        emb.embed(todo[i : i + a.chunk])
        done = min(i + a.chunk, len(todo))
        rate = done / max(time.perf_counter() - t0, 1e-9) * 60
        print(f"{done}/{len(todo)} texts ({rate:.0f}/min incl. cache hits)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
