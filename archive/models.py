"""Model catalogue and downloader: `python -m archive.models list | status | download | path | remove`.

Standard library only. Only a command of the user downloads anything; opening a memory never
does (loaders look in the models directory and raise an error that names the command).

  list                            every catalogue model: kind, size on this machine, licence, state
  status [--verify]               where each model is found; --verify also checks every checksum
  download NAME... [--preset P]   fetch the files of models (or of what an AIO preset needs)
        [--yes] [--accept-license] [--all-platforms]
  path NAME                       directory of a model (exit code 1 if it is not on this machine)
  quantize gemma [8]              build gemma-8 from the local 32-bit gemma (needs `onnx`)
  remove NAME... [--yes]          delete the catalogue files of NAME from the models directory

Models directory: ARCHIVE_MODELS_DIR, else ~/.cache/archive-models; each model in <dir>/<NAME>.
Every file is pinned to a revision and checked: LFS files by SHA-256, small files by their git
blob SHA-1 (both from the Hugging Face API, not computed here). A file is written to
<file>.part, verified and renamed; a failed or interrupted download leaves no file at the final
path. HTTPS only (plain http only for a loopback address given in ARCHIVE_MODELS_BASE_URL, which
is meant for tests and mirrors). The Gemma licence needs an explicit confirmation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from archive import modelhome as mh
from archive.errors import ConfigError

BASE_URL_ENV = "ARCHIVE_MODELS_BASE_URL"  # replaces https://huggingface.co (tests, mirrors)
DEFAULT_BASE = "https://huggingface.co"
CHUNK = 1 << 20
ARM = ("arm64", "aarch64", "armv8l")
LICENSE_TEXT = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "gemma": "Gemma terms of use (https://gemma.ai/resources/terms) and prohibited use policy",
    "": "not specified (no license in the repository tags)",
}
KIND = {"gemma": "embedder", "paddleocr": "ocr", "whisper-base": "speech",
        "clip": "photo"}
FILE_SETS = {"ocr": ["paddleocr"], "audio": ["whisper-base"], "photo": ["clip"]}  # download --files
NOTE = {
    "gemma": "multilingual, ONNX", "minilm": "reranker light",
    "tinybert-l2": "reranker tiny", "bge-reranker-base": "reranker heavy",
    "paddleocr": "OCR (PaddleOCR det v3 + latin rec), file handler", "whisper-base": "speech to text (whisper-base, quantized)",
    "clip": "photo search (CLIP ViT-B/32, quantized)",
}


class DownloadError(ConfigError):
    """Network failure, wrong size or checksum, refused licence or full disk."""


@dataclass(frozen=True)
class File:
    path: str
    size: int
    algo: str  # "sha256" (LFS files) | "git-sha1" (small files)
    digest: str
    arch: str | None = None  # None: every CPU; "arm" / "x86": only there


@dataclass(frozen=True)
class Model:
    name: str
    repo: str
    revision: str
    license: str
    files: tuple[File, ...]

    @property
    def kind(self) -> str:
        return KIND.get(self.name, "reranker")

    @property
    def needs_confirmation(self) -> bool:
        return self.license == "gemma"

    def for_machine(self, all_platforms: bool = False) -> tuple[File, ...]:
        mine = "arm" if platform.machine().lower() in ARM else "x86"
        return tuple(f for f in self.files if all_platforms or f.arch in (None, mine))

    def size(self, all_platforms: bool = False) -> int:
        return sum(f.size for f in self.for_machine(all_platforms))


_RAW = {
    "gemma": ("onnx-community/embeddinggemma-300m-ONNX", "5090578d9565bb06545b4552f76e6bc2c93e4a66", "gemma", (
        ("config.json", 1765, "git-sha1", "edb6342fb0d447a42960920034c773ddd6ed6d55", None),
        ("tokenizer.json", 20323312, "sha256", "4dda02faaf32bc91031dc8c88457ac272b00c1016cc679757d1c441b248b9c47", None),
        ("tokenizer_config.json", 1156830, "git-sha1", "73b499ae604d0bcbeb2889639a42f46462e9d372", None),
        ("special_tokens_map.json", 662, "git-sha1", "1a6193244714d3d78be48666cb02cdbfac62ad86", None),
        ("onnx/model.onnx", 479932, "sha256", "ea91fd315a7c152d427d231746f0f811a1ac93beaba656abfdf2b24e091265e4", None),
        ("onnx/model.onnx_data", 1234521088, "sha256", "ef835ae565d8695236652475903078e8ed794c7c35faf1164d78ec3238e8a88d", None),
    )),
    "minilm": ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a", "apache-2.0", (
        ("config.json", 794, "git-sha1", "88bc4f74b33a2073abc9a66cb532b889448ac3ed", None),
        ("tokenizer.json", 711396, "git-sha1", "688882a79f44442ddc1f60d70334a7ff5df0fb47", None),
        ("onnx/model_qint8_arm64.onnx", 23200716, "sha256", "3573b6b9593cb2f75987a31815d409ca3dd8808629118fd20451bb1a5d90cec7", 'arm'),
        ("onnx/model_quint8_avx2.onnx", 23200716, "sha256", "c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9", 'x86'),
    )),
    "tinybert-l2": ("cross-encoder/ms-marco-TinyBERT-L2-v2", "81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc", "apache-2.0", (
        ("config.json", 787, "git-sha1", "b4a8b8549bd075571ebedf155efcb571b7bf1463", None),
        ("tokenizer.json", 711396, "git-sha1", "688882a79f44442ddc1f60d70334a7ff5df0fb47", None),
        ("onnx/model_qint8_arm64.onnx", 4518071, "sha256", "7497b40504d425ef6482693039690106dca4f1f8d88fb5c4aedd63e73ed6ef68", 'arm'),
        ("onnx/model_quint8_avx2.onnx", 4518068, "sha256", "a1ebdfe09dc81382cfabe64ddce946c1e75c9afaef0ec4e8d4f6d8274b23b48c", 'x86'),
    )),
    "bge-reranker-base": ("Xenova/bge-reranker-base", "280bcc27a84e0b898c251e06fddb25171bd9b101", "", (
        ("config.json", 782, "git-sha1", "ef36f7221740ddc57b6cfae14977840d1fc0fc95", None),
        ("tokenizer.json", 17098079, "sha256", "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c", None),
        ("onnx/model_int8.onnx", 278825308, "sha256", "2059d8ef0b6e935b4845e11b38c9af9e9e2e7b91f69fc99efe03254e0a7da8d3", None),
    )),
    # vB4.2 file processors (archive/files/); `download --files ocr|audio|photo` fetches them
    "paddleocr": ("monkt/paddleocr-onnx", "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65", "apache-2.0", (
        ("detection/v3/det.onnx", 2429873, "sha256", "ee40e80071ba3a320d4efda75f3e22047a7d049e9bf7bcaaf9daea23fc21b935", None),
        ("languages/latin/rec.onnx", 7862832, "sha256", "614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409", None),
        ("languages/latin/dict.txt", 1634, "git-sha1", "e2497aec268ef61cac813a7d34181fd960f8ded6", None),
    )),
    "whisper-base": ("onnx-community/whisper-base", "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c", "apache-2.0", (
        ("generation_config.json", 3832, "git-sha1", "a57cdbf036979f80bb7ff092a0fee6256a81d329", None),
        ("preprocessor_config.json", 339, "git-sha1", "91876762a536a746d268353c5cba57286e76b058", None),
        ("tokenizer.json", 2480466, "git-sha1", "1e95340ff836fad1b5932e800fb7b8c5e6d78a74", None),
        ("onnx/encoder_model_quantized.onnx", 23201314, "sha256", "5862993336bf33acd23736071aae2b32261d3b1b2f37780194460d4ef974dd46", None),
        ("onnx/decoder_model_merged_quantized.onnx", 53693315, "sha256", "fa3ef9902734ce5ae6f9ef2bdb2ba9a6c4b5785b09f4f420ce036573dc9d090b", None),
    )),
    "clip": ("Xenova/clip-vit-base-patch32", "6b7c523703ae26e39be4b03774966f8571c7f523", "mit", (
        ("preprocessor_config.json", 520, "git-sha1", "e0675735fd0052745f2f7b7291e4aa7859389998", None),
        ("tokenizer.json", 2224119, "git-sha1", "bc1f77d20440541dd073ebae6f6c401087c7d34e", None),
        ("onnx/vision_model_quantized.onnx", 89117001, "sha256", "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299", None),
        ("onnx/text_model_quantized.onnx", 64504507, "sha256", "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a", None),
    )),
}
CATALOGUE: dict[str, Model] = {
    n: Model(n, repo, rev, lic, tuple(File(*f) for f in files)) for n, (repo, rev, lic, files) in _RAW.items()
}
assert all(mh.REPOS[n] == (m.repo, m.revision) for n, m in CATALOGUE.items())


# ------------------------------------------------------------------ helpers
def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}".replace(".", ",")
        n /= 1024
    return str(n)


# what a converted folder holds (archive/quantize.py); no checksums, nothing to download
CONVERTED_FILES = [*(f.path for f in CATALOGUE["gemma"].files), mh.MARKER]


def _model(name: str) -> Model:
    if name in mh.CONVERTED:
        raise ConfigError(f"{name} is not downloaded; build it with: {mh.download_hint(name)}")
    if name not in CATALOGUE:
        raise ConfigError(f"unknown model {name!r}; catalogue: {', '.join(CATALOGUE)}")
    return CATALOGUE[name]


def git_blob_sha1(path: Path) -> str:
    h = hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def file_ok(path: Path, f: File, *, deep: bool) -> bool:
    """Right size (always) and, with `deep`, right checksum."""
    if not path.is_file() or path.stat().st_size != f.size:
        return False
    if not deep:
        return True
    return (sha256_of(path) if f.algo == "sha256" else git_blob_sha1(path)) == f.digest


def locate(name: str, *, deep: bool = False) -> tuple[str, Path | None]:
    """(where, directory): "env", "models-dir", "hf-cache", "package" (shipped) or "absent"."""
    if name in mh.CONVERTED:
        return _locate_converted(name)
    m = _model(name)
    need = m.for_machine()
    env = os.environ.get(mh.env_name(name))
    if env:
        p = Path(env).expanduser()
        return ("env", p) if all(file_ok(p / f.path, f, deep=False) for f in need) else ("absent", None)
    p = mh.models_dir() / name
    if all(file_ok(p / f.path, f, deep=deep) for f in need):
        return "models-dir", p
    hf = mh.hf_cache_dir(name, [f.path for f in need]) if name in mh.REPOS else None
    return ("hf-cache", hf) if hf is not None else ("absent", None)


def _locate_converted(name: str) -> tuple[str, Path | None]:
    env = os.environ.get(mh.env_name(name))
    if env:
        p = Path(env).expanduser()
        return ("env", p) if mh.has_files(p, CONVERTED_FILES) else ("absent", None)
    for where, root in (("models-dir", mh.models_dir()), ("package", mh.SHIPPED_DIR)):
        if mh.has_files(root / name, CONVERTED_FILES):
            return where, root / name
    return "absent", None


def _base_url() -> str:
    base = os.environ.get(BASE_URL_ENV) or DEFAULT_BASE
    u = urllib.parse.urlparse(base)
    loopback = u.hostname in ("127.0.0.1", "localhost", "::1")
    if u.scheme != "https" and not (u.scheme == "http" and loopback and os.environ.get(BASE_URL_ENV)):
        raise DownloadError(f"only https downloads are allowed (got {base!r})")
    return base.rstrip("/")


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urllib.parse.urlparse(newurl)
        if u.scheme != "https" and u.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise DownloadError(f"refusing a redirect to a non-https address: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch(url: str, dest: Path, expect: File, progress) -> None:
    """Download `url` to dest.part, verify size and checksum, rename. Nothing is left at
    dest on any failure (the partial file is deleted)."""
    part = dest.with_name(dest.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_HttpsOnly)
    h = hashlib.sha256() if expect.algo == "sha256" else hashlib.sha1(b"blob %d\0" % expect.size)
    got = 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "archive-models"})
        with opener.open(req, timeout=60) as r, open(part, "wb") as out:
            while chunk := r.read(CHUNK):
                got += len(chunk)
                if got > expect.size:
                    raise DownloadError(f"{expect.path}: more data than the expected {expect.size} bytes")
                h.update(chunk)
                out.write(chunk)
                progress(len(chunk))
            out.flush()
            os.fsync(out.fileno())
        if got != expect.size:
            raise DownloadError(f"{expect.path}: incomplete ({got} of {expect.size} bytes); nothing was kept")
        if h.hexdigest() != expect.digest:
            raise DownloadError(f"{expect.path}: checksum mismatch ({expect.algo}); the file was deleted")
        os.replace(part, dest)
    except urllib.error.URLError as exc:
        raise DownloadError(f"{expect.path}: network error: {exc.reason if hasattr(exc, 'reason') else exc}") from exc
    except OSError as exc:
        raise DownloadError(f"{expect.path}: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)


def confirm(question: str, yes: bool) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        raise DownloadError(f"{question} needs confirmation; give --yes (not interactive)")
    return input(f"{question} [y/Y=yes, other=no] ").strip().lower() in ("y", "yes")


def download(names: list[str], *, yes: bool = False, accept_license: bool = False,
             all_platforms: bool = False, out=print) -> list[Path]:
    """Download whatever of `names` is missing in the models directory. Returns the directories."""
    models = [_model(n) for n in dict.fromkeys(names)]
    base = _base_url()
    root = mh.models_dir()
    todo: list[tuple[Model, list[File]]] = []
    for m in models:
        missing = [f for f in m.for_machine(all_platforms) if not file_ok(root / m.name / f.path, f, deep=False)]
        if not missing:
            out(f"{m.name}: already there ({root / m.name})")
        else:
            todo.append((m, missing))
    if not todo:
        return [root / m.name for m in models]
    total = sum(f.size for _, fs in todo for f in fs)
    out(f"To download (pinned revision, source {base}):")
    for m, fs in todo:
        out(f"  {m.name}: {m.repo}@{m.revision[:7]}  {human(sum(f.size for f in fs))}  license: {LICENSE_TEXT.get(m.license, m.license)}")
        for f in fs:
            out(f"      {f.path}  {human(f.size)}")
    out(f"Total {human(total)} -> {root}")
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free < total * 1.05:
        raise DownloadError(f"not enough disk space in {root}: need {human(total)}, free {human(free)}")
    for m, _ in todo:
        if m.needs_confirmation:
            out(f"\nLICENSE NOTICE ({m.name}): this model is covered by {LICENSE_TEXT[m.license]}. "
                "Using it means accepting these terms; read them before downloading.")
            if not (accept_license or (sys.stdin.isatty() and confirm("I have read and accept the terms", False))):
                raise DownloadError(f"{m.name}: licence not accepted (use --accept-license to confirm in a script)")
    if not confirm("Start the download?", yes):
        raise DownloadError("cancelled by the user; nothing was downloaded")
    for m, fs in todo:
        for f in fs:
            done = [0]

            def progress(n, f=f, done=done):
                done[0] += n
                if sys.stderr.isatty():
                    print(f"\r  {f.path}: {done[0] * 100 // max(1, f.size)}%", end="", file=sys.stderr, flush=True)

            url = f"{base}/{m.repo}/resolve/{m.revision}/{urllib.parse.quote(f.path)}"
            _fetch(url, root / m.name / f.path, f, progress)
            if sys.stderr.isatty():
                print(file=sys.stderr)
            out(f"  ✓ {m.name}/{f.path}")
    return [root / m.name for m in models]


def remove(names: list[str], *, yes: bool = False, out=print) -> int:
    """Delete the catalogue files of `names` that lie inside the models directory (a file that
    resolves outside it, e.g. through a link, is left alone). Returns the number of files deleted."""
    root = mh.models_dir().resolve()
    plan: list[Path] = []
    for n in names:
        paths = [*CONVERTED_FILES, "NOTICE.txt", *mh.LICENSE_FILES] if n in mh.CONVERTED else [f.path for f in _model(n).files]
        for path in paths:
            p = root / n / path
            if p.is_file() or p.is_symlink():
                if Path(os.path.realpath(p)).is_relative_to(root / n):
                    plan.append(p)
                else:
                    out(f"  skipped (outside the models folder): {p}")
    if not plan:
        out("no files to delete")
        return 0
    out("Files to delete:")
    for p in plan:
        out(f"  {p}")
    if not confirm(f"Delete {len(plan)} files?", yes):
        out("cancelled")
        return 0
    for p in plan:
        p.unlink()
        d = p.parent
        while d != root and d.is_relative_to(root) and d.is_dir() and not any(d.iterdir()):
            d.rmdir()  # empty directories of the model go too, never the models directory itself
            d = d.parent
    out(f"{len(plan)} files deleted")
    return len(plan)


def preset_models(preset: str) -> list[str]:
    """Catalogue names still to download for an AIO preset (embedder and reranker model files).
    8 bit gemma is not downloaded but built from the 32-bit one: nothing to fetch if it is here."""
    from archive import aio2
    from archive.vb3_aio import PRESETS, resolve

    if preset not in PRESETS:
        raise ConfigError(f"unknown preset {preset!r}; presets: {', '.join(PRESETS)}")
    s, _ = resolve(preset)
    out = [s["embedder"]] if s["embedder"] in CATALOGUE else []
    if out == ["gemma"] and s["gemma_bits"] == 8 and locate("gemma-8")[1] is not None:
        out = []
    lv = aio2.level_of(s)
    if lv in aio2.CATALOGUE_NAME:
        out.append(aio2.CATALOGUE_NAME[lv])
    return out


# ------------------------------------------------------------------- CLI
STATE = {"absent": "absent", "models-dir": "present (models folder)", "env": "present (environment variable)",
         "hf-cache": "present (Hugging Face cache)", "package": "present (bundled with the package)"}


def cmd_list(out=print) -> None:
    out(f"Models folder: {mh.models_dir()}")
    for n, m in CATALOGUE.items():
        where, _ = locate(n)
        state = STATE[where]
        out(f"{n:18s} {m.kind:9s} {human(m.size()):>9s}  {LICENSE_TEXT.get(m.license, m.license)[:28]:28s} {state}  [{NOTE[n]}]")
    for n, bits in mh.CONVERTED.items():
        where, p = locate(n)
        size = human(sum(f.stat().st_size for f in p.rglob("*") if f.is_file())) if p else "-"
        note = f"gemma {bits} bit" if p else f"gemma {bits} bit; to create it: {mh.download_hint(n)}"
        out(f"{n:18s} {'embedder':9s} {size:>9s}  {LICENSE_TEXT['gemma'][:28]:28s} {STATE[where]}  [{note}]")


def cmd_status(deep: bool, out=print) -> None:
    out(f"Models folder: {mh.models_dir()}  (changed with ARCHIVE_MODELS_DIR)")
    for n in (*CATALOGUE, *mh.CONVERTED):
        where, p = locate(n, deep=deep)
        extra = f" {p}" if p else f"  -> {mh.download_hint(n)}"
        out(f"{n:18s} {where:10s}{extra}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m archive.models", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="catalogue, sizes, licences, state")
    a = sub.add_parser("status", help="where each model is found")
    a.add_argument("--verify", action="store_true", help="also check every checksum in the models directory")
    d = sub.add_parser("download", help="download models (asks first)")
    d.add_argument("names", nargs="*")
    d.add_argument("--preset", action="append", default=[], help="download what this AIO preset needs")
    d.add_argument("--files", action="append", default=[], choices=sorted(FILE_SETS),
                   help="vB4.2: the model files of a file processor (ocr, audio, photo)")
    d.add_argument("--yes", action="store_true", help="do not ask for the download itself")
    d.add_argument("--accept-license", action="store_true", help="accept the Gemma licence (separate from --yes)")
    d.add_argument("--all-platforms", action="store_true", help="also the ONNX files of the other CPU family")
    p = sub.add_parser("path", help="print the directory of a model")
    p.add_argument("name")
    r = sub.add_parser("remove", help="delete catalogue files from the models directory")
    r.add_argument("names", nargs="+")
    r.add_argument("--yes", action="store_true")
    q = sub.add_parser("quantize", help="build the 8 bit gemma from the local 32-bit one")
    q.add_argument("name", choices=["gemma"])
    q.add_argument("bits", nargs="?", choices=["8"], default="8")
    q.add_argument("--force", action="store_true", help="overwrite an existing folder")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "list":
            cmd_list()
        elif args.cmd == "status":
            cmd_status(args.verify)
        elif args.cmd == "download":
            names = list(args.names)
            for pr in args.preset:
                need = preset_models(pr)
                names += need
            for fs in args.files:
                names += FILE_SETS[fs]
            if "gemma" in names:
                print(f"gemma: 32-bit model (for gemma_bits = 32 and for building gemma-8). For the 8-bit (default) also: {mh.download_hint('gemma-8')}")
            if not names:
                print("no model to download (the preset has no model, or no name was given)")
            else:
                download(names, yes=args.yes, accept_license=args.accept_license, all_platforms=args.all_platforms)
        elif args.cmd == "path":
            where, path = locate(args.name)
            if path is None:
                print(f"{args.name}: not on this machine; to download: {mh.download_hint(args.name)}", file=sys.stderr)
                return 1
            print(path)
        elif args.cmd == "quantize":
            from archive.quantize import quantize  # needs numpy and, for this, onnx

            quantize(force=args.force)
        else:
            remove(args.names, yes=args.yes)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
