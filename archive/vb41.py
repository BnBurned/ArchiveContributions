"""Archive vB4.1: the main entry point.

    from archive.vb41 import Archive
    mem = Archive.open("brain.sqlite3", config="compact")
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "Name?")], sid="s1")
    mem.add_turns("s1", [("Ada", "Her name is Pamuk.")])
    print(mem.recall("What pet did Ada adopt?"))
    mem.edit("s1:00002", "Her name is Duman.")
    mem.forget(ids=["s1:00001"])
    alice = mem.for_user("alice")            # other user, same file, never mixed

Everything is in archive.vb3_aio.AIOMemory (still importable); this module names the version
and adds the command line (`python -m archive.vb41 --help`).
"""

from __future__ import annotations

from archive.vb3_aio import AIOMemory

VERSION = "vB4.1"
__all__ = ["VERSION", "Archive", "main"]


class Archive(AIOMemory):
    """vB3.AIO's memory with atomic writes, threads and processes, one-time dates, hard delete,
    users and the vB2 base."""


def main(argv: list[str] | None = None) -> int:
    from archive.vb41_cli import main as _main

    return _main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
