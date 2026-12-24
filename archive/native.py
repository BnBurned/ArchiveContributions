"""The compiled part of Archive (rust/), if this machine has it; `lib` is None otherwise.

    python -m archive.native            say what is used
    python -m archive.native build      compile it here (needs Rust: https://rustup.rs)

Results never depend on it, only the speed. ARCHIVE_NATIVE=0 turns it off.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "0.7.0"  # of rust/Cargo.toml; another build is not used


def target() -> str:
    machine = platform.machine().lower()
    return f"{sys.platform}-{ {'aarch64': 'arm64', 'amd64': 'x86_64'}.get(machine, machine) }"


def path() -> Path:
    return HERE / "bin" / target() / ("_native.pyd" if sys.platform == "win32" else "_native.abi3.so")


def _load():
    p = path()
    if os.environ.get("ARCHIVE_NATIVE") == "0" or not p.is_file():
        return None
    try:
        loader = importlib.machinery.ExtensionFileLoader("archive._native", str(p))
        spec = importlib.util.spec_from_file_location("archive._native", p, loader=loader)
        mod = importlib.util.module_from_spec(spec)
        loader.exec_module(mod)
    except (ImportError, OSError):
        return None  # built for another system
    return mod if getattr(mod, "VERSION", None) == VERSION else None


lib = _load()


def build() -> Path:
    cargo = shutil.which("cargo")
    source = HERE.parent / "rust"
    if cargo is None or not source.is_dir():
        raise SystemExit("needs Rust (https://rustup.rs) and the folder rust/ beside archive/")
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    home = env.get("CARGO_HOME") or str(Path.home() / ".cargo")
    flags = env.pop("RUSTFLAGS", "").split()
    target_dir = Path(env.get("CARGO_TARGET_DIR") or source / "target").resolve()  # cargo runs in rust/
    flags += [f"--remap-path-prefix={home}=cargo", f"--remap-path-prefix={source}=rust",
              f"--remap-path-prefix={target_dir}=target"]  # no local paths inside
    if sys.platform == "darwin":  # Python's own symbols are found when the module is loaded
        flags += ["-Clink-arg=-undefined", "-Clink-arg=dynamic_lookup"]
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    subprocess.run([cargo, "build", "--release", "--locked", "--target-dir", str(target_dir)], cwd=source, env=env, check=True)
    name = {"win32": "_native.dll", "darwin": "lib_native.dylib"}.get(sys.platform, "lib_native.so")
    out = path()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".new")
    shutil.copyfile(target_dir / "release" / name, tmp)
    os.replace(tmp, out)
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        print(build())
    else:
        print(f"compiled part: {path() if lib else 'not used (Python does the work)'}")
