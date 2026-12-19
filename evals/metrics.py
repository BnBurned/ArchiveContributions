"""Per-load-point metrics (evals/README.md §1)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

TAGS = ("direct", "semantic", "multihop", "crosslingual", "skill")


def score_load(
    loaded: Iterable[str],
    gold: frozenset[str],
    tags: Mapping[str, frozenset[str]],
    prev_gold: frozenset[str] | None,
) -> dict[str, float | None]:
    got = set(loaded)
    hit = got & gold
    recall = len(hit) / len(gold) if gold else None
    precision = len(hit) / len(got) if got else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if recall is not None and precision + recall > 0
        else 0.0
    )
    row: dict[str, float | None] = {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "full_support": None if not gold else float(gold <= got),
        "leak": None,
        "n_loaded": float(len(got)),
        "n_gold": float(len(gold)),  # T-111: multi-evidence = n_gold >= 2
    }
    if prev_gold is not None:
        stale = prev_gold - gold
        row["leak"] = len(got & stale) / len(got) if got else 0.0
    names = set(TAGS) | {t for g in gold for t in tags.get(g, frozenset())}
    for tag in sorted(names):
        tagged = {g for g in gold if tag in tags.get(g, frozenset())}
        row[f"recall@{tag}"] = len(tagged & got) / len(tagged) if tagged else None
    return row
