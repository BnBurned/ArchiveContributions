"""Archive vB7: the memory. EmbeddingGemma embeddings (8 bit by default), no other model needed.

    from archive.vb7 import Archive
    mem = Archive.open("brain.sqlite3")
    mem.add_session("2026-09-16", [("Ada", "The meeting is on Tuesday.")], sid="s1")
    mem.add_turns("s1", [("Can", "Which room?")])
    mem.recall("When is the meeting?")
    mem.forget(ids=["s1:00001"])
    alice = mem.for_user("alice")            # other user, same file, never mixed

A file made with an earlier version's embedder (potion) or base="vB2" is converted first:

    from archive.vb7 import reindex
    reindex("old.sqlite3", "new.sqlite3").close()

Command line: `python -m archive.vb7 --help` (`reindex OLD NEW` converts).
"""

from __future__ import annotations

from typing import Any

from archive.vb42 import Archive as _Archive
from archive.vb42 import reindex_file

VERSION = "vB7"
__all__ = ["VERSION", "Archive", "main", "reindex"]


class Archive(_Archive):
    """The memory. See the module doc and archive/vb3_aio.toml."""


def reindex(old_path: str, new_path: str, **settings: Any) -> Archive:
    """Convert a memory file (of this or an earlier version) into a new one and return it open;
    the old file is not changed and its embedder is not loaded. See archive.vb42.reindex_file."""
    return reindex_file(old_path, new_path, cls=Archive, **settings)


def main(argv: list[str] | None = None) -> int:
    from archive import vb42_cli

    return vb42_cli.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
