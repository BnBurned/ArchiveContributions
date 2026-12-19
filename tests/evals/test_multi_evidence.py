"""evals.multi_evidence: task units, multi-evidence filter, paired deltas (T-111)."""

import csv

from evals.conditions import REGISTRY
from evals.metrics import score_load
from evals.multi_evidence import main, read_rows, units

FIELDS = ["suite", "world", "condition", "window", "task", "step", "tokens", "ms",
          "recall", "full_support", "n_gold"]  # fmt: skip


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(dict(zip(FIELDS, r, strict=True)))


def test_score_load_counts_gold():
    assert score_load(["a"], frozenset({"a", "b"}), {}, None)["n_gold"] == 2.0


def test_units_average_load_points_and_flag_multi(tmp_path):
    p = tmp_path / "run.csv"
    _write(p, [
        ("s", "w0", "limbo", 4096, "t1", "", 10, 1.0, 0.5, 0.0, 2),
        ("s", "w0", "limbo", 4096, "t1", "s1", 30, 3.0, 1.0, 1.0, 1),
        ("s", "w0", "limbo", 4096, "t2", "", 10, 1.0, 1.0, 1.0, 1),
        ("s", "w0", "limbo", 4096, "t3", "", 10, 1.0, "", "", 0),
    ])  # fmt: skip
    us = units(read_rows([str(p)]))
    t1 = us[("s", 4096, "limbo", "w0", "t1")]
    assert t1["recall"] == 0.75 and t1["full"] == 0.5 and t1["multi"] and t1["tokens"] == 20
    assert not us[("s", 4096, "limbo", "w0", "t2")]["multi"]
    assert ("s", 4096, "limbo", "w0", "t3") not in us


def test_report_has_paired_delta_and_score(tmp_path):
    p, out = tmp_path / "run.csv", tmp_path / "r.md"
    rows = []
    for i in range(6):
        rows.append(("locomo", "w0", "limbo", 4096, f"t{i}", "", 10, 1.0, 0.5, 0.0, 2))
        rows.append(("locomo", "w0", "r_x_y", 4096, f"t{i}", "", 10, 1.0, 1.0, 1.0, 2))
    _write(p, rows)
    assert main(["--runs", str(p), "--score", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "| r_x_y | 1.000 | 1.000 | +0.500 [+0.500, +0.500] | +1.000 [+1.000, +1.000] |" in text
    assert "| r_x_y | 2.000 | 2.000 |" in text  # selection score, one suite and window


def test_research_package_imports():
    assert "limbo" in REGISTRY  # research package import does not break the registry
