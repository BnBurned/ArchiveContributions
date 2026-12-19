"""Archive vB4.3: vB4.2 plus three optional behaviours, all off by default.

    from archive.vb43 import Archive
    mem = Archive.open("brain.sqlite3", no_match="flag", date_search="filter", updates="mark")
    mem.recall("What did we discuss last week?")     # only that week (archive/datesearch.py)
    mem.last_match()                                  # may the answer be missing? (archive/nomatch.py)
    mem.updates()                                     # facts a newer message replaced (archive/updates.py)

With all three off every output equals vB4.2's. Command line: `python -m archive.vb43 --help`.
"""

from __future__ import annotations

from archive.vb42 import Archive as _Archive42

VERSION = "vB4.3"
__all__ = ["VERSION", "Archive", "main"]


class Archive(_Archive42):
    """vB4.2's memory with `no_match`, `date_search` and `updates`. See the module doc."""


def main(argv: list[str] | None = None) -> int:
    from archive import vb42_cli

    vb42_cli.PROG = "python -m archive.vb43"
    return vb42_cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
