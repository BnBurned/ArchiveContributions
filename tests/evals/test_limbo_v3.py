"""ADR-0013: frozen v1/v2 keep their relation rendering; v3 renders links only if room."""

from evals.conditions import make
from evals.conditions.limbo import frozen_config


def test_frozen_configs_pin_always():
    assert frozen_config()["relations"] == "always"
    assert frozen_config("limbo_v2_config")["relations"] == "always"
    assert make("limbo").config.relations == "always"
    assert make("limbo_v2").config.relations == "always"


def test_v3_is_v2_with_auto_relations():
    v2, v3 = make("limbo_v2").config, make("limbo_v3").config
    assert v3.relations == "auto" and make("limbo_v1_auto").config.relations == "auto"
    for f in ("expand_decay", "seed_k", "hop_decay", "backfill_k", "seed_tokens"):
        assert getattr(v2, f) == getattr(v3, f)
    assert v3.backfill_k > 0


def test_v4_is_v3_with_short_ids():
    v3, v4 = make("limbo_v3").config, make("limbo_v4").config
    assert v3.ids == "full" and make("limbo").config.ids == "full"
    assert v4.ids == "short" and v4.relations == "auto" and v4.backfill_k == v3.backfill_k
