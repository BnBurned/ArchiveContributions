"""Machine resources and the cost of every preset: what the autopreset router may choose from.

    python -m archive.resources            # what this machine has (same as `archive.autopreset status`)

Contents
  detect()           free and total RAM (cgroup limits included), cores, free disk. No psutil:
                     Linux /proc/meminfo and cgroup files, macOS sysctl and vm_stat, Windows ctypes.
                     A value that cannot be read is None and listed in `notes`: unknown is never
                     treated as unlimited.
  need_for(...)      peak RAM (MB) and time per question (ms) of a settings dict, with its source:
                     "measured" measured on this machine (calibration file), "measured (<machine>)"
                     measured on another machine (archive/resources_reference.json), "composed"
                     composed from measured parts, "estimated" never measured.
  calibrate()        measures every profile whose model files are present, one fresh process per
                     profile (peak RSS of open + indexing a fixed synthetic corpus + questions),
                     and saves the JSON that `need_for` prefers afterwards.

Profiles are named by embedder; "gemma" is the 8 bit model (the default), "gemma-32" the 32-bit
one. Peak RAM is not the file size, so measured values come first.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from archive import modelhome as mh

HERE = Path(__file__).resolve().parent
REFERENCE_PATH = HERE / "resources_reference.json"
CALIBRATION_ENV = "ARCHIVE_CALIBRATION"
UNKNOWN_RAM_OK_MB = 300  # with unknown RAM only profiles needing at most this are allowed
RAM_SAFETY = 0.9  # a profile may use at most this share of the free RAM


# ----------------------------------------------------------------- detection
@dataclass
class Resources:
    total_mb: float | None = None
    available_mb: float | None = None  # free + reclaimable, limited by a cgroup when there is one
    limit_mb: float | None = None  # cgroup limit, if any
    cores: int | None = None
    disk_free_mb: float | None = None
    machine: str = ""
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("total_mb", "available_mb", "limit_mb", "cores", "disk_free_mb", "machine", "notes")}

    @property
    def ram_known(self) -> bool:
        return self.available_mb is not None or self.total_mb is not None

    def ram_budget_mb(self) -> float | None:
        """RAM a profile may use: RAM_SAFETY × free RAM; total/2 if only the total is known."""
        if self.available_mb is not None:
            return self.available_mb * RAM_SAFETY
        if self.total_mb is not None:
            return self.total_mb * 0.5
        return None


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text()
    except OSError:
        return None


def _linux() -> tuple[float | None, float | None, float | None, list[str]]:
    notes: list[str] = []
    total = avail = limit = None
    txt = _read("/proc/meminfo")
    if txt:
        kv = {ln.split(":")[0]: int(ln.split()[1]) for ln in txt.splitlines() if ":" in ln and len(ln.split()) > 1}
        total = kv.get("MemTotal", 0) / 1024 or None
        a = kv.get("MemAvailable")
        avail = a / 1024 if a is not None else None
        if avail is None and total:
            notes.append("MemAvailable missing: free RAM unknown")
    for lim_f, use_f in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                         ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        lim = (_read(lim_f) or "").strip()
        if lim.isdigit() and int(lim) < (1 << 60):  # "max" or a huge number means no limit
            limit = int(lim) / 1048576
            use = (_read(use_f) or "").strip()
            room = limit - int(use) / 1048576 if use.isdigit() else limit
            avail = room if avail is None else min(avail, room)
            notes.append(f"cgroup limit {limit:.0f} MB")
            break
    return total, avail, limit, notes


def _darwin() -> tuple[float | None, float | None, float | None, list[str]]:
    notes: list[str] = []
    total = avail = None
    try:
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout) / 1048576
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(out.split("page size of")[1].split("bytes")[0])
        pages = {ln.split(":")[0]: int(ln.split(":")[1].strip().rstrip(".")) for ln in out.splitlines() if ln.startswith("Pages ")}
        free = pages.get("Pages free", 0) + pages.get("Pages inactive", 0) + pages.get("Pages speculative", 0)
        avail = free * page / 1048576
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        notes.append("vm_stat could not be read: free RAM unknown")
    return total, avail, None, notes


def _windows() -> tuple[float | None, float | None, float | None, list[str]]:
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MS()
        st.dwLength = ctypes.sizeof(MS)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            raise OSError("GlobalMemoryStatusEx")
        return st.ullTotalPhys / 1048576, st.ullAvailPhys / 1048576, None, []
    except Exception:
        return None, None, None, ["GlobalMemoryStatusEx could not be read: RAM unknown"]


def detect(path: str | os.PathLike | None = None) -> Resources:
    """Resources of this machine. `path`: where free disk is measured (default: models directory)."""
    system = platform.system()
    if system == "Linux":
        total, avail, limit, notes = _linux()
    elif system == "Darwin":
        total, avail, limit, notes = _darwin()
    elif system == "Windows":
        total, avail, limit, notes = _windows()
    else:
        total = avail = limit = None
        notes = [f"{system}: RAM okuma desteklenmiyor, RAM bilinmiyor"]
    if total is None and avail is None:
        notes.append("RAM unknown: not treated as unlimited")
    where = Path(path) if path else mh.models_dir()
    while not where.exists() and where != where.parent:
        where = where.parent
    try:
        disk = shutil.disk_usage(where).free / 1048576
    except OSError:
        disk = None
        notes.append("free disk could not be read")
    return Resources(total, avail, limit, os.cpu_count(), disk, machine_name(), notes)


def cpu_name() -> str:
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip() or platform.machine()
        if platform.system() == "Linux":
            for ln in (_read("/proc/cpuinfo") or "").splitlines():
                if ln.lower().startswith(("model name", "hardware")):
                    return ln.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def machine_name() -> str:
    """Label of the machine type (no host name): "Apple M2 (Darwin arm64, 8 cores)"."""
    return f"{cpu_name()} ({platform.system()} {platform.machine()}, {os.cpu_count()} cores)"


def peak_rss_mb() -> float | None:
    """Peak resident memory of this process so far."""
    try:
        import resource

        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / 1048576 if platform.system() == "Darwin" else v / 1024
    except ImportError:  # Windows
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            h = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)  # type: ignore[attr-defined]
            return pmc.PeakWorkingSetSize / 1048576
        except Exception:
            return None


# -------------------------------------------------------------------- needs
@dataclass(frozen=True)
class Need:
    ram_mb: float
    latency_ms: float
    source: str  # "measured" | "measured (<machine>)" | "composed" | "estimated"

    @property
    def estimated(self) -> bool:
        return self.source in ("estimated", "composed")


# (embedder, reranker level) -> model files needed (catalogue names; hashing needs none)
EMBEDDER_MODEL = {"hashing": None, "gemma": "gemma", "gemma-32": "gemma"}  # profile -> catalogue name
RERANKER_MODEL = {"off": None, "tiny": "tinybert-l2", "light": "minilm", "heavy": "bge-reranker-base"}
# Values used when a profile is in neither the calibration nor the reference file (labelled "estimated").
# Embedder rows repeat what was measured on the reference machine.
ESTIMATE_EMBED = {  # profile -> (peak RAM MB, ms per question)
    "hashing": (36, 3.6), "gemma": (537, 13.3), "gemma-32": (741, 21.3),
}
ESTIMATE_RERANK = {"off": (0, 0), "tiny": (99, 7.6), "light": (220, 68.8), "heavy": (1230, 1186.0)}  # extra RAM MB, extra ms


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def calibration_path() -> Path:
    return Path(os.environ.get(CALIBRATION_ENV) or mh.models_dir() / "calibration.json")


def reference() -> dict:
    return _load(REFERENCE_PATH)


def profile(embedder: str, bits: int) -> str:
    """The profile name of an embedder at a gemma precision."""
    return "gemma-32" if embedder == "gemma" and bits == 32 else embedder


def _entry_key(embedder: str, level: str) -> str:
    return f"{embedder}|{level}"


def _same_machine(meta: dict) -> bool:
    return bool(meta) and meta.get("machine") == machine_name() and meta.get("cores") == os.cpu_count()


def _lookup(table: dict, key: str):
    e = (table.get("entries") or {}).get(key)
    return (float(e["ram_mb"]), float(e["latency_ms"])) if e else None


ESTIMATE_DATES_MS = 0.3  # never-measured date-resolution cost per question: dates are resolved once, when the turn is written


def dates_extra_ms(table: dict) -> float | None:
    a, b = _lookup(table, "hashing|off|dates"), _lookup(table, "hashing|off")
    return max(0.0, a[1] - b[1]) if a and b else None


def need_for(embedder: str, level: str = "off", *, dates: bool = False, calibration: dict | None = None,
             ref: dict | None = None) -> Need:
    """Peak RAM and ms per question of a profile; the best source available (see module doc).
    `dates`: relative-date resolution is on (resolve_dates or compact_pack): it adds a measured
    per-question cost on top of the profile's time."""
    n = _need_for(embedder, level, calibration=calibration, ref=ref)
    if not dates:
        return n
    cal = calibration if calibration is not None else _load(calibration_path())
    ref = ref if ref is not None else reference()
    extra = (dates_extra_ms(cal) if _same_machine(cal) else None)
    if extra is None:
        extra = dates_extra_ms(ref)
    src = n.source if extra is not None else "estimated"
    return Need(n.ram_mb, n.latency_ms + (ESTIMATE_DATES_MS if extra is None else extra), src)


def _need_for(embedder: str, level: str, *, calibration: dict | None, ref: dict | None) -> Need:
    cal = calibration if calibration is not None else _load(calibration_path())
    ref = ref if ref is not None else reference()
    key = _entry_key(embedder, level)
    own = _same_machine(cal)
    for table, src in ((cal, "measured"), (ref, f"measured (reference: {str(ref.get('machine', '?')).split(' (')[0]})")):
        if table is cal and not own:
            continue
        hit = _lookup(table, key)
        if hit:
            return Need(hit[0], hit[1], src)
    # composed from a measured embedder alone and a measured reranker increment
    for table in ((cal,) if own else ()) + (ref,):
        base, off = _lookup(table, _entry_key(embedder, "off")), _lookup(table, _entry_key("hashing", "off"))
        rr = _lookup(table, _entry_key("hashing", level)) if level != "off" else (0, 0)
        if base and off and rr:
            return Need(base[0] + max(0.0, rr[0] - off[0]), base[1] + max(0.0, rr[1] - off[1]), "composed")
    e, r = ESTIMATE_EMBED[embedder], ESTIMATE_RERANK[level]
    return Need(e[0] + r[0], e[1] + r[1], "estimated")


def model_names(embedder: str, level: str, *, bits: int = 32) -> list[str]:
    """Catalogue names of the model files needed; `bits`: the gemma precision."""
    name = EMBEDDER_MODEL.get(embedder)
    if embedder == "gemma" and bits != 32:
        name = f"gemma-{bits}"
    return [m for m in (name, RERANKER_MODEL.get(level)) if m]


# --------------------------------------------------------------- calibration
_QUESTIONS = ["What did Ada say about the cat named Miso?", "Where did Ada move near the harbour?",
              "Who is planning a wedding in june?", "What is Can training for?",
              "When did Mira start the new job at the bakery?", "What bread is Leo learning to bake?",
              "Who visited grandmother in the village?", "What lessons does Ada take on tuesday?"]


def _corpus():
    import random

    r = random.Random(7)
    names = ["Ada", "Can", "Mira", "Leo"]
    topics = ["hiking trip to the mountains", "adopted a cat named Miso", "new job at the bakery",
              "guitar lessons on tuesday", "moved to a flat near the harbour", "planning a wedding in june",
              "training for a marathon", "fixing the old bicycle", "learning to bake sourdough bread",
              "visiting grandmother in the village"]
    fill = ["well", "really", "maybe", "sure", "fine", "because", "again", "cat", "bakery", "bread"]
    out = []
    for d in range(1, 21):
        turns = []
        for i in range(12):
            who, t = r.choice(names), r.choice(topics)
            n = r.choice([8, 20, 40, 120])
            turns.append((who, f"{who} said: I {t} {'yesterday' if i % 4 == 0 else 'today'}. "
                          + " ".join(r.choice(fill) for _ in range(n))))
        out.append((f"2023-05-{d:02d}", turns))
    return out


def measure_here(embedder: str, level: str, dates: bool = False) -> dict:
    """Run IN THIS PROCESS: open a memory with the profile, index the fixed corpus (240 turns),
    ask 8 questions at an 8k window. Returns peak RSS (whole process) and median ms per question."""
    from archive.vb3_aio import AIOMemory

    over = {"embedder": "gemma" if embedder == "gemma-32" else embedder, "resolve_dates": dates}
    if embedder.startswith("gemma"):
        over["gemma_bits"] = 32 if embedder == "gemma-32" else 8
    if level != "off":
        over["reranker"] = level
    t0 = time.perf_counter()
    mem = AIOMemory.open(None, window=8192, **over)
    open_s = time.perf_counter() - t0
    sessions = _corpus()
    for i, (d, turns) in enumerate(sessions):
        mem.add_session(d, turns, sid=f"s{i:03d}")
    mem.recall(_QUESTIONS[0])  # warm-up (model load, first-use allocations)
    times = []
    for q in _QUESTIONS:
        t = time.perf_counter()
        mem.recall(q)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return {"ram_mb": round(peak_rss_mb() or 0.0, 1), "latency_ms": round(times[len(times) // 2], 2),
            "open_s": round(open_s, 2), "turns": sum(len(t) for _, t in sessions), "questions": len(times)}


def _profiles() -> list[tuple[str, str]]:
    """Profiles worth measuring: every embedder alone, and each reranker next to the smallest one."""
    out = [(e, "off") for e in EMBEDDER_MODEL]
    out += [("hashing", lv) for lv in ("tiny", "light", "heavy")]
    out += [("gemma", "heavy")]
    return out  # plus ("hashing", "off", dates=True): the cost of date resolution


def calibrate(progress=print, *, only: list[str] | None = None, timeout: int = 900) -> dict:
    """Measure the profiles whose model files are on this machine (one process each), save the
    JSON (calibration_path()) and return it. A profile whose model is missing is skipped."""
    entries: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for emb, lv in _profiles() + [("hashing", "off|dates")]:
        key = _entry_key(emb, lv)
        if only and key not in only and emb not in only:
            continue
        missing = [m for m in model_names(emb, lv.split("|")[0], bits=8) if not _present(m)]
        if missing:
            skipped[key] = "model missing: " + ", ".join(missing)
            progress(f"  {key}: skipped ({skipped[key]})")
            continue
        progress(f"  {key}: measuring ...")
        try:
            lvl, _, flag = lv.partition("|")
            r = subprocess.run([sys.executable, "-m", "archive.resources", "_measure", emb, lvl, *([flag] if flag else [])],
                               capture_output=True, text=True, timeout=timeout, env={**os.environ, "HF_HUB_OFFLINE": "1"})
            entries[key] = json.loads(r.stdout.strip().splitlines()[-1])
            progress(f"  {key}: {entries[key]['ram_mb']:.0f} MB, {entries[key]['latency_ms']:.1f} ms")
        except (subprocess.SubprocessError, ValueError, IndexError) as exc:
            skipped[key] = f"measurement failed: {str(exc)[:120]}"
            progress(f"  {key}: {skipped[key]}")
    res = detect()
    data = {"machine": machine_name(), "cores": os.cpu_count(), "total_ram_mb": res.total_mb,
            "measured_at": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(),
            "workload": "240 synthetic turns, 8 questions, 8k window, flat pack, resolve_dates off (\"|dates\" input: on)", "entries": entries, "skipped": skipped}
    path = calibration_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    progress(f"kaydedildi: {path}")
    return data


def _present(model: str) -> bool:
    """Model files are on this machine (any place a loader looks). Never downloads."""
    from archive import models as M

    return M.locate(model)[0] != "absent" or _dev_dir(model)


def _dev_dir(model: str) -> bool:
    """The development folder next to the repository (older loader default for rerankers)."""
    from archive import aio2

    lv = next((k for k, v in aio2.CATALOGUE_NAME.items() if v == model), None)
    return lv is not None and aio2.onnx_file(lv) and (aio2.DEFAULT_DIR[lv] / aio2.onnx_file(lv)).is_file()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_measure"]:
        print(json.dumps(measure_here(argv[1], argv[2], argv[3:] == ["dates"])))
        return 0
    r = detect()
    for k, v in r.as_dict().items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
