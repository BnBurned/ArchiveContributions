"""Command line of vB4.2: the vB4.1 commands (init, presets, show, reindex, users, forget) plus
`files`, `add-file`, `process` and `download`."""

from __future__ import annotations

import sys

from archive.errors import ArchiveError, ConfigError

PROG = "python -m archive.vb42"  # shown in help; later versions set their own name


def _files_cmd(args) -> None:
    from archive.vb42 import Archive

    mem = Archive.open(args.db, user=args.user or "")
    try:
        rows = mem.files()
        for r in rows:
            procs = ", ".join(f"{k}={v}" for k, v in r["processors"].items()) or "-"
            print(f"{r['id']}  {r['name']}  {r['kind']}  {r['date'][:10]}  {r['size']} B  {r['status']}  [{procs}]")
        if not rows:
            print("no files")
    finally:
        mem.close()


def _add_cmd(args) -> None:
    from archive.vb42 import Archive

    cfg = args.config or "multimodal"
    mem = Archive.open(args.db, user=args.user or "", config=cfg)
    try:
        fid = mem.add_file(args.path, sid=args.sid, date=args.date, note=args.note or "", speaker=args.speaker)
        st = mem.file_status(fid)
        print(f"{fid}: {st['status']}  " + ", ".join(f"{k}={v}" for k, v in st["processors"].items()))
        for w in st.get("warnings", []):
            print(f"  not: {w}")
    finally:
        mem.close()


def _process_cmd(args) -> None:
    from archive.vb42 import Archive

    mem = Archive.open(args.db, user=args.user or "", config=args.config or "multimodal")
    try:
        done = mem.process_pending(retry_errors=args.retry)
        print(f"processed {len(done)} file(s)")
    finally:
        mem.close()


def _download_cmd(args) -> None:
    from archive import models

    names: list[str] = []
    for fs in args.files:
        names += models.FILE_SETS[fs]
    if not names:
        print("nothing to download: give --files ocr|audio|photo")
        return
    models.download(names, yes=args.yes)


def main(argv: list[str] | None = None) -> int:
    import argparse

    from archive import vb3_aio

    # the shared commands first: anything vb41 knows is handled there
    known = {"init", "presets", "show", "reindex", "users", "forget"}
    from archive.vb42 import Archive

    vb3_aio.CLI_CLASS = Archive
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in known or args_list[0] in ("-h", "--help"):
        if args_list and args_list[0] not in ("-h", "--help"):
            return vb3_aio.main(args_list, prog=PROG)
        p = argparse.ArgumentParser(prog=PROG, description="Archive: memory with files")
        p.add_argument("command", help="init, presets, show, reindex, users, forget (as vB4.1); files, add-file, process, download")
        p.parse_args(args_list or ["-h"])
        return 0
    p = argparse.ArgumentParser(prog=PROG)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("files", help="list the files of a memory file")
    f.add_argument("db")
    f.add_argument("--user")
    a = sub.add_parser("add-file", help="add a file (files switches from --config, default: multimodal)")
    a.add_argument("db")
    a.add_argument("path")
    a.add_argument("--sid")
    a.add_argument("--date")
    a.add_argument("--note")
    a.add_argument("--speaker")
    a.add_argument("--user")
    a.add_argument("--config", help="preset name or .toml file (default: multimodal)")
    c = sub.add_parser("process", help="process files whose processors were switched on later")
    c.add_argument("db")
    c.add_argument("--user")
    c.add_argument("--config")
    c.add_argument("--retry", action="store_true", help="also run again what failed")
    d = sub.add_parser("download", help="download the model files of a processor (asks first)")
    d.add_argument("--files", action="append", default=[], choices=["ocr", "audio", "photo"])
    d.add_argument("--yes", action="store_true")
    args = p.parse_args(args_list)
    try:
        {"files": _files_cmd, "add-file": _add_cmd, "process": _process_cmd, "download": _download_cmd}[args.cmd](args)
    except (ArchiveError, ConfigError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0
