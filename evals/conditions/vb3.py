"""vB3 research conditions (gelistirme phase 5): the team's v6/v7 limbo configs as named
conditions, and vB3 (v7 + vB2 features) read from evals/configs/vb3.json.

limbo_v6cfg  the LimboConfig of AMB provider config "v6" (= limbo_v4 + split + gemma;
             split and embedder are not part of the config)
limbo_v7     v6 + cost_alpha .75, resolve_dates, order "time" (provider config "v7")
limbo_vb3    v7 + the vB2 options frozen in vb3.json["limbo_config"] (written before test)
Text rank (bm25), index text (ctx prev) and embedder are run flags, not conditions.
"""

from __future__ import annotations

import json
from pathlib import Path

from evals.conditions import register
from evals.conditions.limbo import LimboCondition, frozen_config

VB3_PATH = Path(__file__).resolve().parent.parent / "configs" / "vb3.json"

V4 = {"relations": "auto", "ids": "short", "backfill_k": 200, "seed_tokens": 250}
V7 = {"cost_alpha": 0.75, "resolve_dates": True, "order": "time"}


def v6_config() -> dict:
    return {**frozen_config(), **V4}


def v7_config() -> dict:
    return {**v6_config(), **V7}


def vb3_config() -> dict:
    cfg = json.loads(VB3_PATH.read_text(encoding="utf-8"))["limbo_config"]
    if "ltr_model" in cfg:  # path relative to evals/configs
        cfg = {**cfg, "ltr_model": str(VB3_PATH.parent / cfg["ltr_model"])}
    return {**v7_config(), **cfg}


@register("limbo_v6cfg")
def _v6(**kw):
    return LimboCondition("limbo_v6cfg", **{**v6_config(), **kw})


@register("limbo_v7")
def _v7(**kw):
    return LimboCondition("limbo_v7", **{**v7_config(), **kw})


@register("limbo_vb3")
def _vb3(**kw):
    return LimboCondition("limbo_vb3", **{**vb3_config(), **kw})
