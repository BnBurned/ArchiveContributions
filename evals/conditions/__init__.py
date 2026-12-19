"""Condition registry. Baselines register at import; Limbo conditions register
themselves from evals.conditions.limbo when it imports."""

from __future__ import annotations

import contextlib
from collections.abc import Callable

from evals.conditions.base import Condition

REGISTRY: dict[str, Callable[..., Condition]] = {}


def register(name: str):
    def deco(factory: Callable[..., Condition]):
        if name in REGISTRY:
            raise ValueError(f"condition {name!r} registered twice")
        REGISTRY[name] = factory
        return factory

    return deco


def make(name: str, **kwargs) -> Condition:
    if name not in REGISTRY:
        raise KeyError(f"unknown condition {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](**kwargs)


from evals.conditions import baselines  # noqa: E402, F401
from evals.conditions import sade  # noqa: E402, F401

with contextlib.suppress(ImportError):  # Limbo and its ablations (T-106)
    from evals.conditions import limbo  # noqa: F401

with contextlib.suppress(ImportError):  # T-111 research conditions (dev only, r_* names)
    from evals.conditions import research  # noqa: F401

with contextlib.suppress(ImportError):  # vB3 (gelistirme phase 5)
    from evals.conditions import vb3  # noqa: F401
