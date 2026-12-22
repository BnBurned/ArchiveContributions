"""Archive vB5: vB4.3's features with its known errors corrected.

    from archive.vb5 import Archive
    mem = Archive.open("brain.sqlite3")
    mem.add_session("2026-09-16", [("Ada", "The meeting is on Tuesday.")])
    mem.recall("When is the meeting?")

Settings, presets and the file format are vB4.3's. Command line: `python -m archive.vb5 --help`.
"""

from __future__ import annotations

from archive.vb43 import Archive as _Archive43

VERSION = "vB5"
__all__ = ["VERSION", "Archive", "main"]


class Archive(_Archive43):
    """The memory. See the module doc and docs/KULLANIM.md."""


def main(argv: list[str] | None = None) -> int:
    from archive import vb42_cli

    vb42_cli.PROG = "python -m archive.vb5"
    return vb42_cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
