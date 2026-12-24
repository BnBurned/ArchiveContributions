"""Download public benchmarks into evals/data/ (git-ignored, never committed).

python scripts/fetch_public.py longmemeval locomo
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

DATA = Path("evals/data")
SOURCES = {
    "longmemeval": (
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
        "longmemeval_s_cleaned.json",
        "MIT (dataset card of xiaowu0162/longmemeval-cleaned)",
    ),
    "locomo": (
        "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
        "see https://github.com/snap-research/locomo (UNVERIFIED: CC BY-NC 4.0)",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(names: list[str]) -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Downloaded benchmark data (not committed)",
        "",
        "| name | url | size | sha256 | license | fetched |",
        "|---|---|---|---|---|---|",
    ]
    for name in names or sorted(SOURCES):
        if name not in SOURCES:
            print(f"unknown: {name}; choose from {sorted(SOURCES)}")
            return 2
        url, lic = SOURCES[name]
        dest = DATA / url.rsplit("/", 1)[1]
        if dest.exists():
            print(f"{dest} present, skipping download")
        else:
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dest)
        digest = sha256(dest)
        size = dest.stat().st_size
        print(f"{dest}: {size} bytes, sha256 {digest}")
        lines.append(f"| {name} | {url} | {size} | `{digest}` | {lic} | "
                     f"{datetime.now(UTC):%Y-%m-%d} |")  # fmt: skip
    (DATA / "SOURCES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
