"""Where worlds come from: TaskWorld suites or public benchmarks."""

from __future__ import annotations

import importlib
from collections.abc import Iterator

from evals.bench.generator import SUITE_SEEDS, generate
from evals.bench.world import World

PUBLIC = {"longmemeval": "evals.public.longmemeval", "locomo": "evals.public.locomo"}


def load_worlds(
    suite: str,
    split: str | None = None,
    limit: int | None = None,
    seeds: list[int] | None = None,
) -> Iterator[World]:
    if suite in SUITE_SEEDS:
        for i, seed in enumerate(seeds if seeds is not None else SUITE_SEEDS[suite]):
            if limit is not None and i >= limit:
                return
            yield generate(seed, suite)
        return
    if suite in PUBLIC:
        try:
            mod = importlib.import_module(PUBLIC[suite])
        except ImportError as exc:
            raise SystemExit(f"{suite} adapter missing ({exc}); see tasks/T-105") from exc
        yield from mod.load_worlds(split=split, limit=limit)
        return
    raise SystemExit(f"unknown suite {suite!r}")
