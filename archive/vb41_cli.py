"""Command line of vB4.1: the vB3.AIO commands (init, presets, show, reindex) plus users and forget."""

from __future__ import annotations

from archive.vb3_aio import main as _main


def main(argv: list[str] | None = None) -> int:
    return _main(argv, prog="python -m archive.vb41")
