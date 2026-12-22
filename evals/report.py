"""Markdown report from eval rows. Generated, never edited by hand (R9)."""

from __future__ import annotations

import json
from collections import defaultdict

from evals.stats import bootstrap_ci, paired_bootstrap

MAIN = ("recall", "precision", "f1", "full_support", "leak")
SYSTEM = "limbo"
THREATS = "\n".join(
    [
        "## Threats to validity",
        "",
        "- **TaskWorld is designed by the authors.** Its structure (skills shared across projects,"
        " facts two or more edges away) is the kind Limbo was built for. Treat it as a controlled"
        " probe of mechanisms; public benchmarks carry the headline claim.",
        "- **Public benchmarks are scored at retrieval level.** A gold turn in the context is"
        " necessary, not sufficient, for a correct answer. No LLM answer accuracy is measured.",
        "- **Public graphs are heuristic** (turn adjacency, session membership, capitalised-token"
        " co-mention), not LLM-extracted; a better graph may change the ranking of graph methods.",
        "- **The hashing embedder has no semantics.** `hashing` results measure lexical structure"
        " only; `model2vec` results are the meaningful ones for `semantic` and `crosslingual`.",
        "- **Token counts are estimated** (3.5 characters per token), the same way for"
        " every condition.",
        "- **Parameters are tuned on dev splits only** and frozen before test runs;"
        " see the config.",
        "",
    ]
)


def _unit_means(rows: list[dict], metric: str) -> dict[tuple, float]:
    """Mean of a metric over the load points of each (world, task)."""
    acc: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        v = r.get(metric)
        if v is not None and v != "":
            acc[(r["world"], r["task"])].append(float(v))
    return {k: sum(v) / len(v) for k, v in acc.items()}


def _fmt(ci: tuple[float, float, float]) -> str:
    m, lo, hi = ci
    if m != m:  # nan
        return "-"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def render(rows: list[dict], config: dict) -> str:
    title = f"# Eval report: {config['suite']}"
    if config.get("split"):
        title += f" ({config['split']})"
    out = [title, "", "## Config", "", "```json", json.dumps(config, indent=2), "```", ""]
    by: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by[(r["window"], r["condition"])].append(r)
    windows = sorted({r["window"] for r in rows})
    system = config.get("system", SYSTEM)
    conds = sorted({r["condition"] for r in rows}, key=lambda c: (c != system, c))
    worlds = len({r["world"] for r in rows})
    tasks = len({(r["world"], r["task"]) for r in rows})
    out += [f"Worlds: {worlds}. Tasks: {tasks}. Load rows: {len(rows)}. "
            "Cells: mean and 95% bootstrap CI over tasks.", ""]  # fmt: skip

    for w in windows:
        out += [f"## Window {w} tokens", "",
                "| condition | " + " | ".join(MAIN) + " | tokens | ms |",
                "|---|" + "---|" * (len(MAIN) + 2)]  # fmt: skip
        for c in conds:
            rs = by[(w, c)]
            cells = [_fmt(bootstrap_ci(list(_unit_means(rs, m).values()))) for m in MAIN]
            tok = sum(r["tokens"] for r in rs) / max(1, len(rs))
            ms = sum(r["ms"] for r in rs) / max(1, len(rs))
            out.append(f"| {c} | " + " | ".join(cells) + f" | {tok:.0f} | {ms:.1f} |")
        out.append("")

        tag_cols = sorted(
            {k[len("recall@"):] for r in rows for k, v in r.items()
             if k.startswith("recall@") and v is not None}
        )  # fmt: skip
        if tag_cols:
            out += [f"### Recall by gold tag, window {w}", "",
                    "| condition | " + " | ".join(tag_cols) + " |",
                    "|---|" + "---|" * len(tag_cols)]  # fmt: skip
            for c in conds:
                rs = by[(w, c)]
                cells = [_fmt(bootstrap_ci(list(_unit_means(rs, f"recall@{t}").values())))
                         for t in tag_cols]  # fmt: skip
                out.append(f"| {c} | " + " | ".join(cells) + " |")
            out.append("")

        if system in conds:
            out += [f"### Paired: {system} minus each condition, window {w}", "",
                    "| vs | Δ recall [CI] | p(Δ<=0) | Δ full_support [CI] | p(Δ<=0) |",
                    "|---|---|---|---|---|"]  # fmt: skip
            sys_rec = _unit_means(by[(w, system)], "recall")
            sys_full = _unit_means(by[(w, system)], "full_support")
            for c in conds:
                if c in (system, "oracle"):
                    continue
                oth_rec = _unit_means(by[(w, c)], "recall")
                oth_full = _unit_means(by[(w, c)], "full_support")
                keys = sorted(set(sys_rec) & set(oth_rec))
                d1 = paired_bootstrap([sys_rec[k] for k in keys], [oth_rec[k] for k in keys])
                keys2 = sorted(set(sys_full) & set(oth_full))
                d2 = paired_bootstrap([sys_full[k] for k in keys2], [oth_full[k] for k in keys2])
                out.append(
                    f"| {c} | {d1[0]:+.3f} [{d1[1]:+.3f}, {d1[2]:+.3f}] | {d1[3]:.3f} "
                    f"| {d2[0]:+.3f} [{d2[1]:+.3f}, {d2[2]:+.3f}] | {d2[3]:.3f} |"
                )
            out.append("")
    out.append(THREATS)
    return "\n".join(out)
