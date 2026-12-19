"""T-112 query-side research conditions: budget, determinism, fusion (smoke world)."""

import pytest

from evals.bench.generator import generate
from evals.conditions.research.query import METHODS, rrf
from evals.run import run_world

NAMES = [f"r_query_{k}" for k in METHODS]


def _strip(rows):
    return [{k: v for k, v in r.items() if k != "ms"} for r in rows]


@pytest.mark.parametrize("name", NAMES)
def test_within_budget_and_deterministic(name):
    world = generate(0, "smoke")
    a = run_world(world, 0, [name], {}, [4096], "hashing")  # the runner asserts the budget
    b = run_world(world, 0, [name], {}, [4096], "hashing")
    assert a and _strip(a) == _strip(b)
    assert all(r["tokens"] <= r["budget"] for r in a)


def test_rrf_orders_by_fused_rank_then_id():
    assert rrf([["a", "b", "c"], ["c", "b", "d"]]) == ["c", "b", "a", "d"]  # 1/63+1/61 > 2/62
    assert rrf([]) == []


def test_limbo_config_overrides_pass_through():
    world = generate(0, "smoke")
    rows = run_world(world, 0, ["r_query_control"], {"r_query_control": {"seed_k": 2}},
                     [4096], "hashing")  # fmt: skip
    assert rows
