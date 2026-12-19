"""T-111 research conditions: ways to raise multi-evidence recall with no extra model.

Dev splits only (R8). Nothing here is part of Archive; a method that wins moves
into archive/limbo later, through its own task and, if it touches a contract, an ADR.

Rules for every module in this package:
- One module per research area (`query.py`, `graph.py`, `packing.py`), owned by
  one task. Each method registers one condition named `r_<area>_<method>` with
  `evals.conditions.register`, so `python -m evals.run --conditions r_...` runs it.
- No new dependencies (R3), no new model: the only model is the run's embedder
  (`model2vec` for every reported number); a method may read that embedder's own
  vocabulary or token vectors. No LLM calls.
- Never edit `archive/`, `evals/bench/world.py`, `evals/conditions/base.py`,
  `evals/conditions/limbo.py` or `evals/conditions/packing.py`. Subclass or wrap
  `LimboCondition`, or rank with the store's public methods and pack with
  `evals.conditions.packing.pack` (same rendering as Limbo, so token counts are fair).
- Stay within the budget the runner passes (the runner asserts it) and stay
  deterministic: same inputs, same load.
- What may change the rendered text: dropping or shortening relation lines.
  Every loaded node keeps its header line (kind, label, date, id) and its full text.

Every module in this directory is imported here, so a new module registers its
conditions without editing shared files.
"""

from __future__ import annotations

import importlib
import pkgutil

for _m in pkgutil.iter_modules(__path__):
    if not _m.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_m.name}")
