"""The memory engine behind archive.vb7: every option behind a switch.

    from archive.vb3_aio import AIOMemory
    mem = AIOMemory.open("brain.sqlite3", window=8192)          # EmbeddingGemma, 8 bit
    mem = AIOMemory.open("brain.sqlite3", config="my.toml", prf=True)   # file, then overrides
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "Name?")])
    print(mem.recall("What pet did Ada adopt?"))
    mem.set(speaker_prior=False, decompose=True)                # instant switches
    mem.settings()                                              # every effective value
    new = mem.reindex("brain-32.sqlite3", gemma_bits=32)        # index-time switches: new file

Two kinds of switch (full table and defaults: archive/vb3_aio.toml):
  instant   search and selection settings; change on a stored memory at once (`set`).
  reindex   settings applied while writing (embedder, context_index, split_long_turns,
            gemma_bits, vector_size). They are saved in the sqlite file; opening it with other values raises
            IndexMismatch. `reindex` replays the original sessions (kept in the file) into a new
            file and leaves the old one untouched. Vectors of two embedders are never mixed.

Gemma precision (reindex):
  gemma_bits               8 (default for a new file; the folder models/gemma-8 ships with the
                           package) or 32. A file without a saved value is 32 bit. The hashing
                           embedder (tests only) ignores it.
Settings and embedders that vB7 no longer has are refused by name; a file made with one of them
is converted with `python -m archive.vb7 reindex OLD NEW` (archive.vb7.reindex).

Speed switches (instant; no recall result depends on them; not saved in the memory file):
  device                   gemma only. "auto" = the faster of the CPU and a working NVIDIA GPU
                           (short race at open); on Apple silicon with `mlx` installed, 32 bit
                           runs on MLX and 8 bit on the CPU. "gpu" = the NVIDIA GPU, a warning
                           when there is none; "cpu"; "mlx" = the Apple GPU at either precision
                           (extra `mlx`). What is really used: `mem.system.embedder.device`.
  ram_index, keep_cache    passed to the store (word index in RAM; writes keep the read caches).
  ram_links                the links between memories stay in RAM from one question to the next.
  parallel_recall          gemma only. The question is embedded on a helper thread while the search
                           work that does not need the vector runs.
  cache_idle_minutes       0 = never free. Else, after that long without any public call, a
                           background thread frees the read caches of every user view; the next
                           question fills them again (it is slower). The embedding and reranker
                           models stay loaded. Not used in memory only.
  warm_start               "background" (default) fills the caches in a thread after open
                           returns (a call made meanwhile waits for the current step); "on"
                           fills them inside open(); "off". Acts at open only: `set` changes
                           nothing until the next open.

Also here: `add_turns`, `edit`, `forget`, users
(`open(..., user=)`, `for_user`), atomic writes, thread and process safety.
Command line: `python -m archive.vb7 --help`.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import re
import shlex
import sqlite3
import sys
import threading
import time
import tomllib
import uuid
import weakref
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from archive.context.budget import profile_for_window
from archive import aio2
from archive.casefold import fold
from archive.contracts import Edge, LimboConfig, Node, NodeKind
from archive.ctxindex import index_plan
from archive.core import MemorySystem
from archive import shorten
from archive.embed import embed_queries, get_embedder
from archive.shorten import border, level, parse_steps, size_at
from archive.embed.device import DEVICES
from archive.errors import ArchiveError, ConfigError, DuplicateId, EmbedderMismatch, LockTimeout, NotFound, UserError
from archive import modelhome as mh
from archive.ltm import InMemoryLTM
from archive.limbo.helper import Helper
from archive.textsplit import TEXT_CAP, split_text

VERSION = "vB3.AIO"  # the class below is what archive.vb42.Archive builds on
HERE = Path(__file__).resolve().parent
TOML_PATH = HERE / "vb3_aio.toml"
# the frozen recipe of vB3 (seeds, graph, value-per-token packing)
V7 = {
    "expand_decay": 0.1, "backfill_k": 200, "seed_tokens": 250, "relations": "auto",
    "ids": "short", "cost_alpha": 0.75, "resolve_dates": True, "order": "time",
}  # fmt: skip
EMBEDDERS = ("gemma", "hashing")  # hashing: for tests only (no meaning, only shared words)
INDEX_KEYS = ("embedder", "context_index", "split_long_turns")
BITS_KEY = "gemma_bits"  # index-time, saved for every gemma file (a file without it is 32 bit)
SIZE_KEY = "vector_size"  # index-time, saved for every gemma file (a file without it is 768)
NAME_LISTS = ("autopreset_allow", "autopreset_ban")  # preset names: comma-separated text or a list
STALE_SIM_SIZES = {768: 0.7, 512: 0.71, 256: 0.74, 128: 0.77}  # stale_sim by length: cosines are higher
PRF_WEIGHT = 0.3  # value of prf_weight when the `prf` switch is on (phase 3 setting)
# what vB7 no longer has: named in the errors, never silently ignored
REMOVED_KEYS = ("base", "word_score", "word_score_k1", "word_score_b", "bm25", "bm25_k1", "bm25_b",
                "text_rank", "learned_ranker", "second_embedder", "potion_loader", "autopreset_max_heavy")
REMOVED_PRESETS = ("potion", "locomo", "vb2", "nano", "micro", "small", "medium", "fast", "longmemeval",
                   "assistant_chat")
REMOVED_EMBEDDERS = ("potion", "potion-2m", "potion-8m", "potion-32m", "model2vec")


class SettingError(ConfigError, ValueError):
    """Unknown switch, wrong type, value out of range or an incompatible combination."""


class IndexMismatch(SettingError, EmbedderMismatch):
    """A file written with other index-time settings; the message names `reindex`."""


@dataclass(frozen=True)
class Switch:
    name: str
    kind: str  # bool | int | float | choice | str | level | steps
    default: Any
    when: str  # "instant" | "reindex"
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str | int, ...] = ()
    flip: Any = None  # value used for "other than default" in the switch table (dev only)

    def check(self, value: Any) -> Any:
        n = self.name
        if self.kind == "steps":  # vector_by_window
            try:
                return parse_steps(value)
            except ValueError as exc:
                raise SettingError(f"{n}: {exc}") from None
        if self.kind == "bool":
            if not isinstance(value, bool):
                raise SettingError(f"{n}: expected true/false, got {value!r}")
            return value
        if self.kind in ("int", "float"):
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise SettingError(f"{n}: expected a number, got {value!r}")
            if self.kind == "int" and (isinstance(value, float) and not value.is_integer()):
                raise SettingError(f"{n}: expected a whole number, got {value!r}")
            v = int(value) if self.kind == "int" else float(value)
            if self.choices and v not in self.choices:
                raise SettingError(f"{n}: {v} is not one of {list(self.choices)}")
            if (self.lo is not None and v < self.lo) or (self.hi is not None and v > self.hi):
                raise SettingError(f"{n}: {v} is outside [{self.lo}, {self.hi}]")
            return v
        if self.kind == "level":  # reranker: "off" | "light" | "heavy"; False = "off"; True = custom model
            if value is True:
                return True
            if value is False or value == "off":
                return "off"
            if value not in aio2.LEVELS:
                raise SettingError(f"{n}: {value!r} is not one of {list(aio2.LEVELS)} (or true/false)")
            return value
        if n in NAME_LISTS and isinstance(value, list | tuple) and all(isinstance(x, str) for x in value):
            value = ", ".join(value)  # a TOML/Python list of preset names is fine too
        if not isinstance(value, str):
            raise SettingError(f"{n}: expected text, got {value!r}")
        if self.kind == "choice" and value not in self.choices:
            raise SettingError(f"{n}: {value!r} is not one of {list(self.choices)}")
        return value


_S = Switch
SWITCHES: dict[str, Switch] = {s.name: s for s in (
    # --- reindex: applied while writing
    _S("embedder", "choice", "gemma", "reindex", choices=EMBEDDERS, flip="hashing"),
    _S("context_index", "choice", "off", "reindex", choices=("off", "prev"), flip="prev"),
    _S("split_long_turns", "bool", True, "reindex", flip=False),
    _S("gemma_bits", "int", 8, "reindex", choices=(32, 8), flip=32),
    _S("vector_size", "int", 768, "reindex", choices=(768, 512, 256, 128), flip=256),
    # --- instant: ranking
    _S("vector_by_window", "steps", {"0": 768}, "instant", flip={"0": 768, "6k": 256}),
    _S("speaker_prior", "bool", True, "instant", flip=False),
    _S("speaker_bonus", "float", 0.2, "instant", 0.0, 5.0, flip=0.4),
    _S("speaker_penalty", "float", 0.1, "instant", 0.0, 5.0, flip=0.2),
    _S("reranker", "level", "off", "instant", flip="light"),  # off | light | heavy (true = custom)
    _S("reranker_model", "str", "", "instant"),  # custom form only (reranker = true)
    _S("reranker_pool", "int", 100, "instant", 2, 500),
    _S("reranker_mode", "choice", "rrf", "instant", choices=("rrf", "pure")),
    _S("reranker_light_model", "str", "", "instant"),
    _S("reranker_light_pool", "int", 30, "instant", 2, 500, flip=50),
    _S("reranker_light_mode", "choice", "rrf", "instant", choices=("rrf", "pure"), flip="pure"),
    _S("reranker_heavy_model", "str", "", "instant"),
    _S("reranker_heavy_pool", "int", 40, "instant", 2, 500, flip=20),
    _S("reranker_heavy_mode", "choice", "rrf", "instant", choices=("rrf", "pure"), flip="pure"),
    # --- instant: vB3.AIO.autopreset (archive/autopreset.py, archive/resources.py)
    _S("autopreset", "choice", "off", "instant", choices=("off", "rules"), flip="rules"),
    _S("autopreset_allow", "str", "", "instant"),
    _S("autopreset_ban", "str", "", "instant"),
    _S("max_ram_mb", "int", 0, "instant", 0, 100_000_000),
    _S("max_latency_ms", "float", 0.0, "instant", 0.0, 1_000_000.0),
    _S("reranker_tiny_model", "str", "", "instant"),
    _S("reranker_tiny_pool", "int", 30, "instant", 2, 500, flip=50),
    _S("reranker_tiny_mode", "choice", "rrf", "instant", choices=("rrf", "pure"), flip="pure"),
    # --- instant: vB3.AIO.2 evidence pack (archive/limbo/compact.py)
    _S("compact_pack", "bool", False, "instant", flip=True),
    _S("compact_refs", "bool", False, "instant", flip=True),
    _S("neighbour_turns", "int", 0, "instant", 0, 5, flip=1),
    _S("neighbour_top", "int", 5, "instant", 1, 50, flip=3),
    # --- instant: v7 parts
    _S("cost_packing", "bool", True, "instant", flip=False),
    _S("resolve_dates", "bool", True, "instant", flip=False),
    _S("time_order", "bool", True, "instant", flip=False),
    # --- instant: candidates
    _S("graph", "bool", True, "instant", flip=False),
    _S("neighbour_expand", "bool", True, "instant", flip=False),
    _S("decompose", "bool", False, "instant", flip=True),
    _S("prf", "bool", False, "instant", flip=True),
    _S("relevance_floor", "float", 0.0, "instant", 0.0, 1.0, flip=0.3),
    _S("mmr", "float", 0.0, "instant", 0.0, 1.0, flip=0.3),
    _S("graph_gate", "float", 0.0, "instant", 0.0, 5.0, flip=0.5),
    _S("stale", "choice", "off", "instant", choices=("off", "order", "mark"), flip="mark"),
    # --- instant: vB4.2 files (archive/files/); all off by default, none of them is an index setting
    _S("files", "bool", False, "instant", flip=True),
    _S("files_text", "bool", False, "instant", flip=True),
    _S("files_ocr", "bool", False, "instant", flip=True),
    _S("files_audio", "bool", False, "instant", flip=True),
    _S("files_photo", "bool", False, "instant", flip=True),
    _S("files_music", "bool", False, "instant", flip=True),
    _S("files_keep", "choice", "copy", "instant", choices=("copy", "path", "none"), flip="none"),
    _S("files_max_mb", "int", 100, "instant", 1, 4096, flip=10),
    _S("files_audio_language", "str", "auto", "instant"),
    # --- instant: vB4.3 (archive/nomatch.py, archive/datesearch.py); off = the output of vB4.2
    _S("no_match", "choice", "off", "instant", choices=("off", "flag", "empty"), flip="flag"),
    _S("date_search", "choice", "off", "instant", choices=("off", "boost", "filter"), flip="boost"),
    # --- instant: vB4.3 part C (archive/updates.py)
    _S("updates", "choice", "off", "instant", choices=("off", "mark"), flip="mark"),
    # --- instant: speed and RAM only, never a result (see the module doc)
    _S("ram_index", "bool", True, "instant", flip=False),
    _S("keep_cache", "bool", True, "instant", flip=False),
    _S("cache_idle_minutes", "float", 0.0, "instant", 0.0, 100_000.0, flip=15.0),
    _S("ram_links", "bool", True, "instant", flip=False),
    _S("parallel_recall", "bool", True, "instant", flip=False),
    _S("warm_start", "choice", "background", "instant", choices=("off", "on", "background"), flip="off"),
    # --- instant: where the gemma model runs (archive/embed/device.py); the other embedders ignore it
    _S("device", "choice", "auto", "instant", choices=DEVICES, flip="cpu"),
)}  # fmt: skip
DEFAULTS = {n: s.default for n, s in SWITCHES.items()}
PRESETS: dict[str, dict[str, Any]] = {
    "gemma": {"embedder": "gemma", "context_index": "off"},  # the defaults
    # compact evidence pack
    "compact": {"embedder": "gemma", "context_index": "off", "split_long_turns": True, "compact_pack": True},
    # the same + light reranker (MiniLM needed)
    "precise": {
        "embedder": "gemma", "context_index": "off", "split_long_turns": True,
        "compact_pack": True, "reranker": "light",
    },
}

from archive.aio_presets import PRESET_INFO, PRESET_SETTINGS  # purpose presets: data only

PRESETS.update({k: v for k, v in PRESET_SETTINGS.items() if k not in PRESETS})
# vB4.2: only file switches, everything else stays at the defaults. Never offered to autopreset.
FILE_PRESETS: dict[str, dict[str, Any]] = {
    "multimodal": {"files": True, "files_text": True, "files_ocr": True, "files_audio": True,
                   "files_photo": True, "files_music": True},
    "documents": {"files": True, "files_text": True},
}
PRESETS.update(FILE_PRESETS)
BASE_INFO = {  # purpose and window of the earlier presets (listed by the `presets` command)
    "gemma": dict(purpose="Default (EmbeddingGemma).", window="4096 / 8192"),
    "compact": dict(purpose="Short evidence pack, no reranker.", window="any window"),
    "precise": dict(purpose="Short evidence pack + light reranker.", window="any window"),
    "multimodal": dict(purpose='Default index + files and all handlers: text, OCR, audio, photo, music.', window="any window"),
    "documents": dict(purpose="Default index + files, written documents only: PDF, DOCX, TXT, MD.", window="any window"),
}


# ------------------------------------------------------------------ settings
def _validate(values: dict[str, Any]) -> dict[str, Any]:
    gone = [k for k in values if k in REMOVED_KEYS]
    if gone:
        raise SettingError(
            f"these settings no longer exist in vB7, delete them: {', '.join(gone)}"
        )
    out = {}
    for k, v in values.items():
        if k not in SWITCHES:
            near = [n for n in SWITCHES if n.startswith(k[:3])] or list(SWITCHES)
            raise SettingError(f"unknown switch {k!r}; known: {', '.join(near)}")
        if k == "embedder" and v in REMOVED_EMBEDDERS:
            raise SettingError(f"embedder {v!r} no longer exists in vB7; delete the setting (default: gemma)")
        if k == "autopreset" and v == "cascade":
            raise SettingError("autopreset 'cascade' no longer exists in vB7; use 'rules' or 'off'")
        out[k] = SWITCHES[k].check(v)
    return out


def _layer(src: Any) -> dict[str, Any]:
    """One config source -> validated switch values (preset keys first)."""
    if src is None:
        return {}
    if isinstance(src, dict):
        src = dict(src)
        out = _layer(src.pop("preset")) if "preset" in src else {}
        return {**out, **_validate(src)}
    if isinstance(src, str | Path):
        text = str(src)
        if text in REMOVED_PRESETS:
            raise SettingError(f"preset {text!r} no longer exists in vB7; presets: {', '.join(PRESETS)}")
        if text in PRESETS:
            return _validate(PRESETS[text])
        p = Path(text)
        if p.suffix == ".toml" or p.exists():
            if not p.is_file():
                raise SettingError(f"config file not found: {p}")
            try:
                data = tomllib.loads(p.read_text(encoding="utf-8"))
            except tomllib.TOMLDecodeError as exc:
                raise SettingError(f"{p}: not valid TOML ({exc})") from exc
            return _layer(data)
        raise SettingError(f"config {text!r} is neither a preset {list(PRESETS)} nor a TOML file")
    raise SettingError(f"config must be a preset name, a .toml path or a dict, not {type(src)}")


def resolve(config: Any = None, overrides: dict[str, Any] | None = None):
    """defaults < config (preset / toml / dict) < overrides. Returns (settings, explicit keys)."""
    given = {**_layer(config), **_validate(overrides or {})}
    return {**DEFAULTS, **given}, set(given)


FILE_KEYS = ("files", "files_text", "files_ocr", "files_audio", "files_photo", "files_music", "files_keep",
             "files_max_mb", "files_audio_language")
VB43A_KEYS = ("no_match", "date_search")
CACHE_KEYS = ("ram_index", "keep_cache", "cache_idle_minutes", "ram_links", "parallel_recall",
              "warm_start")
DEVICE_KEYS = ("device",)  # speed only, like CACHE_KEYS
VECTOR_KEYS = ("vector_by_window",)  # search length by window
_NOT_PRESET_KEYS = (*VB43A_KEYS, "autopreset", "max_ram_mb", "max_latency_ms", BITS_KEY, SIZE_KEY,
                    "reranker_model",
                    "reranker_light_model", "reranker_heavy_model", "reranker_tiny_model", *FILE_KEYS,
                    *CACHE_KEYS, *DEVICE_KEYS, *VECTOR_KEYS)


def _pinned_and_base(config: Any, overrides: dict[str, Any], s: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """(values the user gave, name of the preset the memory is) for the autopreset router.
    A preset name as config pins nothing of its own; a TOML file or dict pins every key it states.
    The memory is a preset when its resolved settings equal one (no config on an existing file
    counts: defaults and the file's index settings), else None: it then keeps its own settings."""
    pinned = _validate(overrides)
    if config is not None and not (isinstance(config, str) and config in PRESETS):
        given = _layer(config)
        pinned = {**{k: v for k, v in given.items() if SWITCHES[k].when == "instant"}, **pinned}
    skip = {k for k in s if k.startswith("autopreset")} | set(_NOT_PRESET_KEYS)
    for name in PRESETS:
        full = {**DEFAULTS, **PRESETS[name]}
        if all(s[k] == full[k] for k in s if k not in skip):
            return pinned, name
    return pinned, None


def find_cross_encoder(model: str) -> tuple[str, str]:
    """(onnx file, tokenizer.json) in a model directory (or an .onnx file)."""
    if not model:
        raise SettingError("reranker is on but reranker_model (the model directory) is empty")
    p = Path(model).expanduser()
    if not p.exists():
        raise SettingError(f"reranker_model: {p} does not exist")
    if p.is_file():
        onnx, base = p, p.parent
    else:
        found = sorted({*p.glob("*.onnx"), *p.glob("onnx/*.onnx")})
        if len(found) != 1:
            raise SettingError(f"reranker_model: need exactly one .onnx file in {p}, found {len(found)}")
        onnx, base = found[0], p
    tok = next((t for t in (base / "tokenizer.json", base.parent / "tokenizer.json") if t.is_file()), None)
    if tok is None:
        raise SettingError(f"reranker_model: no tokenizer.json next to {onnx}")
    return str(onnx), str(tok)


def cross_encoder_files(s: dict[str, Any]) -> tuple[str, str]:
    """(onnx, tokenizer.json) of the reranker the settings select (SettingError if missing)."""
    return aio2.model_files(aio2.plan(s))


def check_combination(s: dict[str, Any], *, probe_reranker: bool = True) -> None:
    if s.get(SIZE_KEY, 768) != 768 and not uses_gemma(s):
        raise SettingError(
            f"vector_size={s[SIZE_KEY]} works only with embedder='gemma' (its vectors can be shortened), "
            f"not {s['embedder']!r}; leave vector_size at 768."
        )
    if s["no_match"] != "off":
        from archive import nomatch  # vB4.3: refuses an embedder without a measured threshold

        try:
            nomatch.check_settings(s)
        except nomatch.NoMatchError as exc:
            raise SettingError(str(exc)) from exc
    if s["updates"] != "off" and s["stale"] != "off":  # vB4.3 part C
        raise SettingError("updates='mark' and stale both mark older turns; turn stale off.")
    if s["mmr"] > 0 and s["cost_packing"]:
        raise SettingError(
            "mmr has no effect while cost_packing is on (packing re-sorts every candidate by "
            "value per token, which discards the mmr order). Turn cost_packing off or mmr to 0."
        )
    if s["stale"] == "order" and s["time_order"]:
        raise SettingError(
            "stale='order' has no effect while time_order is on (the slot is rendered in time "
            "order anyway). Use stale='mark' or turn time_order off."
        )
    if s["compact_pack"] and s["stale"] != "off":
        raise SettingError("compact_pack has no room for stale markers (stale must be 'off').")
    if s["compact_pack"] and not s["time_order"]:
        raise SettingError("compact_pack always lists sessions in time order; time_order=false has no effect.")
    if (s["neighbour_turns"] > 0 or s["compact_refs"]) and not s["compact_pack"]:
        raise SettingError("neighbour_turns and compact_refs belong to the compact pack: turn compact_pack on.")
    from archive.autopreset import names as _names  # light import (no models)

    unknown = [n for n in _names(s["autopreset_allow"]) + _names(s["autopreset_ban"]) if n not in PRESETS]
    if unknown:
        raise SettingError(f"autopreset_allow/autopreset_ban: unknown preset(s) {unknown}; known: {', '.join(PRESETS)}")
    if aio2.level_of(s) != "off" and probe_reranker:
        aio2.model_files(aio2.plan(s))


def build_config(s: dict[str, Any]) -> LimboConfig:
    kw: dict[str, Any] = {
        "expand_decay": V7["expand_decay"], "backfill_k": V7["backfill_k"],
        "seed_tokens": V7["seed_tokens"], "relations": V7["relations"], "ids": V7["ids"],
        "cost_alpha": V7["cost_alpha"] if s["cost_packing"] else 0.0,
        "resolve_dates": s["resolve_dates"],
        "order": "time" if s["time_order"] else "score",
        "use_graph": s["graph"], "use_expand": s["neighbour_expand"],
        "decompose": s["decompose"], "prf_weight": PRF_WEIGHT if s["prf"] else 0.0,
        "relevance_floor": s["relevance_floor"], "mmr_lambda": s["mmr"],
        "graph_gate": s["graph_gate"], "stale_mode": s["stale"],
    }  # fmt: skip
    if s["speaker_prior"]:
        kw.update(speaker_bonus=s["speaker_bonus"], speaker_penalty=s["speaker_penalty"])
    rp = aio2.plan(s)
    if rp is not None:
        kw.update(xr_pool=rp.pool, xr_mode=rp.mode)
    return LimboConfig(**kw)


def compact_config(s: dict[str, Any]):
    """CompactConfig for the compact pack, or None when it is off (kept outside LimboConfig)."""
    if not s["compact_pack"]:
        return None
    from archive.limbo.compact import CompactConfig

    return CompactConfig(s["compact_refs"], s["neighbour_turns"], s["neighbour_top"])


def _embedder_kwargs(s: dict[str, Any]) -> dict[str, Any]:
    if not uses_gemma(s):
        return {}
    size = s.get(SIZE_KEY, 768)  # passed only when shortened
    return {"bits": s[BITS_KEY], **({"size": size} if size != 768 else {})}


def uses_gemma(s: dict[str, Any]) -> bool:
    return s["embedder"] == "gemma"


def search_length(s: dict[str, Any], window: int, stored: int) -> int:
    """Numbers of each gemma vector a recall at `window` searches with: what vector_by_window
    asks for, at most what the file stores."""
    return min(stored, size_at(s["vector_by_window"], window))


def removed_parts(saved: dict[str, Any]) -> list[str]:
    """What the saved index settings of a file need that vB7 no longer has."""
    gone = []
    if saved.get("base", "vB3") == "vB2":
        gone.append("base='vB2'")
    name = saved.get("embedder", "potion")  # earlier versions' default
    if name not in EMBEDDERS:
        gone.append(f"the embedder {name!r}")
    if saved.get("second_embedder", "off") != "off":
        gone.append("a second index (second_embedder)")
    return gone


def old_file_error(path: str, gone: list[str], saved: dict[str, Any]) -> str:
    new = f"{path}.vb7"
    flag = keyword = why = ""
    if saved.get("embedder") == "hashing":  # kept by reindex unless another one is named
        flag, keyword = " --set embedder=gemma", ", embedder='gemma'"
        why = "   (its main index is hashing, which sees words only; without this it stays hashing)"
    return (
        f"{path} was made with {' and '.join(gone)}, which vB7 no longer has. Convert it into a new "
        f"file (the old one stays as it is): python -m archive.vb7 reindex {shlex.quote(str(path))} "
        f"{shlex.quote(new)}{flag}   or in Python: from archive.vb7 import reindex; "
        f"reindex({str(path)!r}, {new!r}{keyword}){why}"
    )


# ------------------------------------------------------------- persistence
def _file_has_content(path: str) -> bool:
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


@contextmanager
def _undo_new_files(path: str | None) -> Iterator[None]:
    """When building the memory at `path` fails, remove what that attempt created (the file, its
    side files and `<path>.files`); nothing that existed before is removed."""
    if path is None:
        yield
        return
    bases = [str(path)]
    names = [b + suffix for b in bases for suffix in ("", "-wal", "-shm", "-journal")]
    old = {n for n in names if os.path.lexists(n)}
    empty = [b for b in bases if b in old and not _file_has_content(b)]
    side = Path(f"{path}.files")
    had_side = os.path.lexists(side)
    kept = set(side.rglob("*")) if had_side else set()
    try:
        yield
    except BaseException:
        from archive.files.store import zero_and_unlink

        with suppress(OSError):
            added = [p for p in side.rglob("*") if p not in kept] if side.is_dir() else []
            for p in sorted(added, key=lambda p: len(p.parts), reverse=True):  # contents first
                if p.is_dir() and not p.is_symlink():
                    p.rmdir()
                else:
                    zero_and_unlink(p)
            if not had_side and side.is_dir():
                side.rmdir()
        for n in names:
            if n not in old:
                with suppress(OSError):
                    os.unlink(n)
        for b in empty:  # it was there, empty: empty again, so a retry works
            with suppress(OSError):
                os.truncate(b, 0)
        raise


def read_index_meta(path: str) -> dict[str, Any] | None:
    """The index-time settings saved in a memory file; None if it is not an AIO file."""
    db = sqlite3.connect(Path(path).absolute().as_uri() + "?mode=ro", uri=True)  # quoted: "#", "?", "%"
    try:
        row = db.execute("SELECT value FROM meta WHERE key = 'aio_index'").fetchone()
    except sqlite3.DatabaseError:
        return None
    finally:
        db.close()
    return None if row is None else json.loads(row[0])


_TEXT_PARTS = {"text", "input_text", "output_text"}
_MARKED_PARTS = {  # kept as a mark: the memory knows something was sent, not what it shows
    "image": "[image]", "image_url": "[image]", "input_image": "[image]",
    "audio": "[audio]", "input_audio": "[audio]",
    "file": "[file]", "input_file": "[file]", "document": "[file]",
}  # fmt: skip
_SKIPPED_PARTS = {"tool_use", "tool_result", "thinking", "redacted_thinking"}  # nothing anyone said


def _parts_text(parts: list) -> str | None:
    """The text of a list of content parts; None when a part has an unknown shape."""
    out = []
    for p in parts:
        kind = p.get("type") if isinstance(p, dict) else None
        if not isinstance(kind, str):
            return None
        if kind in _TEXT_PARTS and isinstance(p.get("text"), str):
            out.append(p["text"])
        elif kind in _MARKED_PARTS:
            out.append(_MARKED_PARTS[kind])
        elif kind not in _SKIPPED_PARTS:
            return None
    return "\n".join(out)


def _turn_pair(turn: Any) -> tuple[Any, Any]:
    """(speaker, text) of one turn: a pair, or a message {"role": ..., "content": ...} where
    "name" or "speaker" wins over "role" and content is text, a list of parts, or None (a
    message that only calls a tool: no text, so nothing is stored)."""
    if isinstance(turn, dict):
        who = turn.get("speaker") or turn.get("name") or turn.get("role")
        text = turn.get("content")
        if text is None and ("content" in turn or "tool_calls" in turn):
            text = ""
        elif isinstance(text, list):
            text = _parts_text(text)
        if "role" in turn and isinstance(who, str) and isinstance(text, str):
            return who, text
    elif not isinstance(turn, (str, bytes)):
        try:
            who, text = turn
        except (TypeError, ValueError):
            pass
        else:
            return who, text
    raise ValueError('a turn is (speaker, text) or {"role": ..., "content": text, parts or None}, '
                     f"got {turn!r:.80}")


def check_user(user: Any) -> str:
    """A user name: any text without NUL, at most 256 characters; None means the default user ""."""
    if user is None:
        return ""
    if not isinstance(user, str) or "\x00" in user or len(user) > 256:
        raise UserError(f"user must be text of at most 256 characters without NUL, got {user!r:.60}")
    return user


# Table of the original sessions (kept so `reindex` can rebuild, and so a delete or edit reaches them).
# turns: JSON [[speaker, text], ...]; nums: JSON turn numbers (parallel, never reused: `next_i`
# is the next free number); rev: counts changes of the session.
_SESSIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS aio_sessions (seq INTEGER PRIMARY KEY AUTOINCREMENT,"
    " sid TEXT NOT NULL, date TEXT NOT NULL, turns TEXT NOT NULL,"
    " user TEXT NOT NULL DEFAULT '', nums TEXT, next_i INTEGER NOT NULL DEFAULT 0,"
    " rev INTEGER NOT NULL DEFAULT 0, UNIQUE (user, sid))"
)
_SESSION_COLS = {
    "user": "TEXT NOT NULL DEFAULT ''", "nums": "TEXT", "next_i": "INTEGER NOT NULL DEFAULT 0",
    "rev": "INTEGER NOT NULL DEFAULT 0",
}


def _sessions_current(db: sqlite3.Connection) -> bool:
    cols = {r[1] for r in db.execute("PRAGMA table_info(aio_sessions)")}
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='aio_sessions'").fetchone()
    return set(_SESSION_COLS) <= cols and row is not None and "sid TEXT UNIQUE" not in row[0]


def _sessions_migrate(db: sqlite3.Connection) -> None:
    """Create the sessions table, or bring a vB3.AIO one up to date (same transaction as the
    store's schema upgrade): turn numbers 0..n-1, next number n, user ''."""
    db.execute(_SESSIONS_DDL)
    cols = {r[1] for r in db.execute("PRAGMA table_info(aio_sessions)")}
    for name, ddl in _SESSION_COLS.items():
        if name not in cols:
            db.execute(f"ALTER TABLE aio_sessions ADD COLUMN {name} {ddl}")
    legacy = "sid TEXT UNIQUE" in db.execute("SELECT sql FROM sqlite_master WHERE name='aio_sessions'").fetchone()[0]
    for seq, turns in db.execute("SELECT seq, turns FROM aio_sessions WHERE nums IS NULL").fetchall():
        n = len(json.loads(turns))
        db.execute("UPDATE aio_sessions SET nums = ?, next_i = ? WHERE seq = ?",
                   (json.dumps(list(range(n))), n, seq))
    if legacy:  # session ids were unique over the whole file: now over (user, sid)
        db.execute("ALTER TABLE aio_sessions RENAME TO aio_sessions_old")
        db.execute(_SESSIONS_DDL)
        db.execute("INSERT INTO aio_sessions (seq, sid, date, turns, user, nums, next_i, rev) "
                   "SELECT seq, sid, date, turns, user, nums, next_i, rev FROM aio_sessions_old")
        db.execute("DROP TABLE aio_sessions_old")
    db.execute("CREATE INDEX IF NOT EXISTS aio_sessions_user ON aio_sessions(user)")


@dataclass
class _Spec:
    """One stored node of a session as the settings define it (a pure function of the session)."""

    node: Node
    num: int
    embed: str  # text that is embedded
    extra: str  # extra words of the text index


_WORKERS: weakref.WeakSet[_Worker] = weakref.WeakSet()  # running idle timers and warmers


class _Worker(threading.Thread):
    """A daemon thread that can be told to stop (also at interpreter exit: never killed mid-call)."""

    def __init__(self, name: str) -> None:
        super().__init__(name=name, daemon=True)
        self.stopped = False

    def cancel(self) -> None:
        self.stopped = True

    def finish(self) -> None:
        if self.ident is not None and self is not threading.current_thread():
            self.join(timeout=60)


@atexit.register
def _stop_workers() -> None:
    workers = list(_WORKERS)
    for w in workers:
        w.cancel()
    for w in workers:
        w.finish()


class _IdleTimer(_Worker):
    """Frees a family's read caches after `seconds` without use. Holds it only weakly."""

    def __init__(self, family: _Family, seconds: float) -> None:
        super().__init__("archive-idle")
        self.seconds = seconds
        self.dropped = False
        wake = self._wake = queue.SimpleQueue()  # put() is safe inside a weakref callback
        self._family = weakref.ref(family, lambda _: wake.put(None))
        _WORKERS.add(self)
        self.start()

    def used(self) -> None:
        if self.dropped:
            self.dropped = False
            self._wake.put(None)

    def cancel(self) -> None:
        self.stopped = True
        self._wake.put(None)

    def run(self) -> None:
        while not self.stopped:
            family = self._family()
            if family is None:
                return
            wait = self._step(family)
            del family
            with suppress(queue.Empty):
                self._wake.get(timeout=wait)

    def _step(self, family: _Family) -> float | None:
        """Free the caches if it is time; seconds until the next look (None: until used again)."""
        if self.dropped:
            return None
        left = family.last_use + self.seconds - time.monotonic()
        if left > 0:
            return left
        if not family.lock.acquire(blocking=False):  # busy: never make a call wait
            return min(max(self.seconds / 4, 0.01), 1.0)
        try:
            left = family.last_use + self.seconds - time.monotonic()
            if left > 0 or self.stopped:
                return max(left, 0.0)
            self.dropped = True
            family.drop_caches()
        except Exception:
            pass  # the caches stay; the next use arms the timer again
        finally:
            family.lock.release()
        return None


class _Warmer(_Worker):
    def __init__(self, mem: AIOMemory) -> None:
        super().__init__("archive-warm")
        self._mem = mem
        _WORKERS.add(self)

    def run(self) -> None:
        mem, self._mem = self._mem, None
        mem._warm(lambda: self.stopped)


class _Family:
    """What a memory and its user views share."""

    def __init__(self, lock, lock_timeout: float) -> None:
        self.lock = lock
        self.lock_timeout = lock_timeout
        self.views: dict[str, AIOMemory] = {}
        self.xr: dict[str, Any] = {}
        self.root: AIOMemory | None = None
        self.last_use = time.monotonic()
        self.timer: _IdleTimer | None = None
        self.helper = Helper()  # its thread starts with the first question that can use it
        self.warmer: _Warmer | None = None
        self.warming = False  # a warm step holds the lock: waiting calls do not time out
        self.warm_mark = 0  # counts the starts and ends of warm steps

    def used(self) -> None:
        self.last_use = time.monotonic()
        timer = self.timer
        if timer is not None:
            timer.used()

    def set_idle(self, seconds: float) -> None:
        """Start, change or stop the idle timer (0: none)."""
        timer = self.timer
        if timer is not None and timer.seconds == seconds:
            return
        if timer is not None:
            timer.cancel()
            self.timer = None
        if seconds > 0:
            self.last_use = time.monotonic()
            self.timer = _IdleTimer(self, seconds)

    def drop_caches(self) -> None:
        """Free the read caches of every view (under the lock). What the last question left
        (entries, references, last_*) stays."""
        for v in list(self.views.values()):
            v._drop_caches()


ID_RE = re.compile(r"^(?P<sid>.+):(?P<num>\d{5,})(?:#p(?P<part>\d+))?$")


class AIOMemory:
    """The memory; its settings come from `SWITCHES` (see the module doc)."""

    def __init__(self, system: MemorySystem, settings: dict[str, Any], window: int, path: str | None,
                 *, user: str = "", family: _Family | None = None):
        self.system = system
        self._s = dict(settings)
        self.window = window
        self.path = path
        self.user = user
        if family is None:
            store = system.store
            lock = store.core.lock if hasattr(store, "core") else threading.RLock()
            family = _Family(lock, getattr(store, "lock_timeout", 10.0))
        self._family = family
        family.views.setdefault(user, self)
        if family.root is None:
            family.root = self
        self.ctx_index = settings["context_index"]
        self.split_long_turns = settings["split_long_turns"]
        self._xr: dict[str, Any] = family.xr
        self._rows: dict[str, dict[str, Any]] = {}  # in-memory sessions (path None)
        self._pinned: dict[str, Any] = {}  # values the user gave (open overrides, set): they win over a routed preset
        self._base_name: str | None = None  # preset the memory was opened with
        self._router = None  # archive.autopreset.Router when autopreset != "off"
        self.picked: tuple[str, str, dict[str, str]] | None = None
        self._speakers: set[str] | None = set() if path is None or not _file_has_content(path) else None
        self._speakers_key: Any = self.system.store.content_key() if self._speakers is not None else None
        system.long_task_floor = True
        self._fit_vectors()
        self._apply_cache()
        self._lock_tools()
        self._attach_cross_encoder()
        watch = getattr(system.store, "on_removal", None)
        if watch is not None:
            watch(self._forget_memos)

    # ------------------------------------------------------- vector length
    @property
    def vector_length(self) -> int | None:
        """Numbers of each vector that recalls search with now (None: the embedder is not gemma)."""
        if not uses_gemma(self._s):
            return None
        return search_length(self._s, self.window, self.system.embedder.dim)

    def _fit_vectors(self) -> None:
        """Tell the store and Limbo the length for this window and these settings."""
        size = self.vector_length
        short = size is not None and size < self.system.embedder.dim
        self.system.store.set_length(size if short else None)
        self.system.limbo.stale_sim = (level(STALE_SIM_SIZES, size, up=True)
                                       if size is not None and size < 768 else None)

    def _level_settings(self) -> dict[str, Any]:
        """The settings with `vector_size` = the length searched with: score levels go by it."""
        size = self.vector_length
        return self._s if size is None else {**self._s, SIZE_KEY: size}

    # ------------------------------------------------------------ caches
    def _apply_cache(self) -> None:
        self.system.store.set_cache(ram_index=self._s["ram_index"], keep=self._s["keep_cache"],
                                    links=self._s["ram_links"])
        self.system.limbo.helper = self._family.helper if self._s["parallel_recall"] else None

    def _drop_caches(self) -> None:
        self.system.store.drop_caches()
        self._forget_memos()

    def _forget_memos(self) -> None:
        """Drop what is kept beside the store and was made from stored text (or counts on it)."""
        self.system.limbo.drop_memos()
        self._days_cache = None
        self._speakers = None
        upd = getattr(self, "_upd", None)
        if upd is not None:
            upd.clear()
        for model in self._xr.values():  # the rerankers' score memos, not the models
            model.clear_memo()
        files = getattr(self._family, "files", None)
        if files is not None:
            files.reset_caches_for(self.user)

    def _start_cache_work(self) -> None:
        """After open: the idle timer and the warming the settings ask for."""
        if self.path is None:
            return
        self._family.set_idle(self._s["cache_idle_minutes"] * 60)
        mode = self._s["warm_start"]
        if mode == "on":
            self._warm(lambda: False)
        elif mode == "background":
            warmer = _Warmer(self)
            self._family.warmer = warmer
            warmer.start()

    def _warm(self, stopped) -> None:
        """Fill what the first question would have to fill, in steps with the lock released in
        between. Reads only: nothing is logged, routed or remembered as a question. Never raises."""
        fam = self._family

        def step(work) -> Any:
            if stopped():
                return None
            with self._guard(snapshot=True):
                if stopped():
                    return None
                fam.warm_mark += 1
                fam.warming = True
                try:
                    return work()
                finally:
                    fam.warming = False
                    fam.warm_mark += 1

        def days() -> None:
            if self._s["date_search"] != "off":
                from archive import datesearch as DS

                store = self.system.store
                self._days_cache = (store.content_key(), DS.day_index(store))

        def speakers() -> None:
            if self._router is not None:
                self.speakers()

        try:
            if not step(lambda: self.system.store.count_nodes()):
                return
            embed_queries(self.system.embedder, ["warm up"])  # outside the lock
            works = [lambda: self.system.store.warm()]
            for work in (*works, days, speakers, self._warm_updates):
                time.sleep(0.001)  # let a waiting call in
                step(work)
        except Exception:
            pass  # warming only saves time; the question fills the caches itself

    def _lock_tools(self) -> None:
        """`system.tools.call` runs under the same lock and snapshot as recall."""
        call, ref = self.system.tools.call, weakref.ref(self)

        def locked(name: str, arguments: dict | str | None) -> str:
            mem = ref()
            if mem is None:
                return call(name, arguments)
            with mem._guard(snapshot=True):
                return call(name, arguments)

        self.system.tools.call = locked

    # ----------------------------------------------------------------- open
    @classmethod
    def open(
        cls, path: str | None = None, *, window: int = 8192, config: Any = None,
        user: str | None = "", lock_timeout: float = 10.0, **overrides: Any
    ) -> AIOMemory:
        """`config`: preset name ("gemma", "temporal", ...), path of a .toml file, or a dict of
        switches; `overrides` (keyword switches) win over it. For an existing file the
        index-time settings come from the file; giving different ones raises IndexMismatch.
        config="auto" (or autopreset on without a config): a new memory gets the best preset
        this machine and the limits allow (`picked` says which and why).
        `user`: the memory is a view of this user's data (several users can share one file;
        "" is the single-user behaviour). `lock_timeout`: seconds to wait for a lock held by
        another thread or process before LockTimeout."""
        mem = cls._open(path, window=window, config=config, user=user, lock_timeout=lock_timeout, **overrides)
        try:
            mem._start_cache_work()
        except BaseException:
            mem.close()
            raise
        return mem

    @classmethod
    def _open(
        cls, path: str | None = None, *, window: int = 8192, config: Any = None,
        user: str | None = "", lock_timeout: float = 10.0, **overrides: Any
    ) -> AIOMemory:
        """`open` without the idle timer and warming (a subclass calls those when it is ready)."""
        user = check_user(user)
        new = path is None or not _file_has_content(path)
        picked = None
        if config == "auto" or (config is None and overrides.get("autopreset", "off") != "off"):
            config = None
            if new and not any(k in overrides for k in INDEX_KEYS):
                from archive.autopreset import pick_for_machine  # the index cannot change later

                picked = pick_for_machine(resolve(None, overrides)[0], _validate(overrides), path)
                config = picked[0]
        s, explicit = resolve(config, overrides)
        if path is not None and _file_has_content(path):
            saved = read_index_meta(path)
            if saved is None:
                raise SettingError(f"{path} was not written by AIOMemory (no saved index settings)")
            if gone := removed_parts(saved):
                raise IndexMismatch(old_file_error(path, gone, saved))
            for k in INDEX_KEYS:
                have = saved.get(k, DEFAULTS[k])
                if k in explicit and s[k] != have:
                    raise IndexMismatch(
                        f"{path} was indexed with {k}={have!r}, not {s[k]!r}. Index-time "
                        f"settings cannot change in place: build a new file with "
                        f"reindex(new_path, {k}={s[k]!r}) (the old file stays)."
                    )
            s.update({k: saved.get(k, DEFAULTS[k]) for k in INDEX_KEYS})
            if uses_gemma(s):
                have = saved.get(BITS_KEY, 32)
                if BITS_KEY in explicit and s[BITS_KEY] != have:
                    raise IndexMismatch(
                        f"{path} was indexed with gemma_bits={have}, not {s[BITS_KEY]}. Vectors of two "
                        f"precisions are never mixed: build a new file with "
                        f"reindex(new_path, gemma_bits={s[BITS_KEY]}) (the old file stays)."
                    )
                s[BITS_KEY] = have
                have = saved.get(SIZE_KEY, 768)
                if SIZE_KEY in explicit and s[SIZE_KEY] != have:
                    raise IndexMismatch(
                        f"{path} was indexed with vector_size={have}, not {s[SIZE_KEY]}. Vectors of two "
                        f"sizes are never mixed: build a new file with "
                        f"reindex(new_path, vector_size={s[SIZE_KEY]}) (the old file stays)."
                    )
                s[SIZE_KEY] = have
        check_combination(s)
        try:
            emb = get_embedder(s["embedder"], **_embedder_kwargs(s))
        except ConfigError as exc:
            if new or not (uses_gemma(s) and s[BITS_KEY] == 32):
                raise
            raise SettingError(
                f"{path} was indexed with 32 bit gemma, which cannot be loaded: {exc} -- Either "
                f"download it ({mh.download_hint('gemma')}) or convert the file to 8 bit: python -m "
                f"archive.vb7 reindex {shlex.quote(str(path))} {shlex.quote(f'{path}.8bit')} --set "
                f"gemma_bits=8   (Python: archive.vb7.reindex(old, new, gemma_bits=8))"
            ) from exc
        if hasattr(emb, "set_device"):
            emb.set_device(s["device"])
        if path is None:
            store = InMemoryLTM(emb.embedder_id)
        else:
            from archive.ltm.sqlite_store import SQLiteLTM

            try:
                store = SQLiteLTM(path, emb.embedder_id, user="", lock_timeout=lock_timeout,
                                  hooks=(_sessions_current, _sessions_migrate))
            except EmbedderMismatch as exc:
                raise IndexMismatch(f"{exc}; use reindex to build a file for another embedder") from exc
            if user != "":  # this memory is a view of one user; the default view only opened the file
                base, store = store, store.view_for(user)
                base.close()
            meta = {k: s[k] for k in INDEX_KEYS}
            if uses_gemma(s):
                meta[BITS_KEY] = s[BITS_KEY]
                meta[SIZE_KEY] = s[SIZE_KEY]
            with store.tx() as db:
                db.execute("INSERT OR IGNORE INTO meta VALUES ('aio_index', ?)", (json.dumps(meta),))
        system = MemorySystem(
            store, emb, profile_for_window(window), limbo_config=build_config(s), archive_tasks=False
        )
        system.limbo.compact_cfg = compact_config(s)
        mem = cls(system, s, window, path, user=user)
        mem._family.lock_timeout = lock_timeout
        mem._pinned, mem._base_name = _pinned_and_base(config, overrides, s)
        mem.picked = picked  # (preset, reason, {rejected: reason}) when the machine decided, else None
        try:
            mem._attach_updates()
            mem._sync_auto()
        except Exception:
            mem.close()
            raise
        return mem

    # ---------------------------------------------------------------- guards
    @property
    def _root(self) -> _Family:
        return self._family

    @contextmanager
    def _guard(self, snapshot: bool = False) -> Iterator[None]:
        """One operation: the family lock (LockTimeout when it stays taken), the store's own
        operation block (sync with other processes; `snapshot`: one committed state for the
        whole read)."""
        fam = self._family
        while True:
            mark = fam.warm_mark
            if fam.lock.acquire(timeout=fam.lock_timeout):
                break
            if not fam.warming and fam.warm_mark == mark:
                raise LockTimeout(
                    f"another thread has used this memory for more than {fam.lock_timeout:g} s "
                    "(lock_timeout); try again or raise lock_timeout"
                )
        try:
            fam.used()
            with self.system.store.op(snapshot):
                yield
        finally:
            fam.used()
            fam.lock.release()

    @contextmanager
    def _tx(self) -> Iterator[None]:
        """All-or-nothing writes."""
        with self.system.store.tx():
            yield

    def for_user(self, user: str | None) -> AIOMemory:
        """The view of another user of the same file/memory (created once, then kept). It shares
        the connection and lock; its search never sees another user's data."""
        user = check_user(user)
        fam = self._family
        with self._guard():
            v = fam.views.get(user)
            if v is None:
                v = self._spawn(user)
            return v

    def _spawn(self, user: str) -> AIOMemory:
        s = dict(self._s)
        emb = self.system.embedder
        store = self.system.store
        if hasattr(store, "view_for"):
            ustore = store.view_for(user)
        else:
            ustore = InMemoryLTM(emb.embedder_id)
        system = MemorySystem(ustore, emb, profile_for_window(self.window),
                              limbo_config=build_config(s), archive_tasks=False)
        system.limbo.compact_cfg = compact_config(s)
        v = type(self)(system, s, self.window, self.path, user=user, family=self._family)
        v._pinned, v._base_name = dict(self._pinned), self._base_name
        v._speakers = set() if self.path is None else None
        v._attach_updates()
        v._sync_auto()
        return v

    def users(self) -> list[str]:
        """Every user with data in the file (an in-memory memory: the users opened so far)."""
        with self._guard():
            if self.path is not None:
                names = set(self.system.store.users())
                names |= {r[0] for r in self.system.store.db.execute("SELECT DISTINCT user FROM aio_sessions")}
            else:
                names = {u for u, v in self._family.views.items() if v._rows or v.system.store.count_nodes()}
            return sorted(names)

    # ------------------------------------------------------- session table
    def _row(self, sid: str) -> dict[str, Any] | None:
        if self.path is None:
            r = self._rows.get(sid)
            return None if r is None else {**r, "turns": list(r["turns"]), "nums": list(r["nums"])}
        r = self.system.store.db.execute(
            "SELECT date, turns, nums, next_i, rev FROM aio_sessions WHERE sid = ? AND user = ?",
            (sid, self.user),
        ).fetchone()
        return None if r is None else self._to_row(sid, r)

    def _to_row(self, sid: str, r: tuple) -> dict[str, Any]:
        return {"sid": sid, "date": r[0], "turns": [tuple(t) for t in json.loads(r[1])],
                "nums": json.loads(r[2]), "next_i": r[3], "rev": r[4]}

    def _all_rows(self) -> list[dict[str, Any]]:
        if self.path is None:
            return [self._row(sid) for sid in self._rows]
        cur = self.system.store.db.execute(
            "SELECT sid, date, turns, nums, next_i, rev FROM aio_sessions WHERE user = ? ORDER BY seq",
            (self.user,),
        )
        return [self._to_row(r[0], r[1:]) for r in cur.fetchall()]

    def _put_row(self, row: dict[str, Any], *, create: bool) -> None:
        if self.path is None:
            self._rows[row["sid"]] = {**row, "turns": list(row["turns"]), "nums": list(row["nums"])}
            return
        db = self.system.store.db
        turns = json.dumps(row["turns"], ensure_ascii=False)
        nums = json.dumps(row["nums"])
        if create:
            db.execute(
                "INSERT INTO aio_sessions (sid, date, turns, user, nums, next_i, rev) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (row["sid"], row["date"], turns, self.user, nums, row["next_i"], row["rev"]),
            )
        else:
            db.execute(
                "UPDATE aio_sessions SET turns = ?, nums = ?, next_i = ?, rev = ? WHERE sid = ? AND user = ?",
                (turns, nums, row["next_i"], row["rev"], row["sid"], self.user),
            )

    def _del_row(self, sid: str) -> None:
        if self.path is None:
            self._rows.pop(sid, None)
        else:
            self.system.store.db.execute("DELETE FROM aio_sessions WHERE sid = ? AND user = ?", (sid, self.user))

    # ------------------------------------------------------ session content
    def _parts(self, text: str) -> list[str]:
        return split_text(text) if self.split_long_turns else [text[:TEXT_CAP]]

    def _session_node(self, sid: str, date: str) -> Node:
        when = datetime.fromisoformat(date)
        when = when if when.tzinfo else when.replace(tzinfo=UTC)
        return Node(sid, NodeKind.ENTITY, f"session {when:%Y-%m-%d}", "", "en")

    def _specs(self, sid: str, date: str, turns: list, nums: list[int]) -> list[_Spec]:
        """Nodes of a session in order, with the text that is embedded and the extra index words.
        Everything follows from the stored session and the settings, so a session built by appends
        and one written at once give the same nodes, and a changed turn changes only its own
        nodes and the index text of the turn after it."""
        when = datetime.fromisoformat(date)
        when = when if when.tzinfo else when.replace(tzinfo=UTC)
        day = f"{when:%Y-%m-%d}"
        nodes: list[Node] = []
        nodenum: list[int] = []
        for (who, text), num in zip(turns, nums, strict=True):
            parts = self._parts(text)
            for k, part in enumerate(parts, 1):
                nid = f"{sid}:{num:05d}" + (f"#p{k}" if k > 1 else "")
                label = f"{who} @ {day}" + (f" (part {k}/{len(parts)})" if len(parts) > 1 else "")
                at = (when + timedelta(seconds=num, milliseconds=k - 1)).isoformat()
                nodes.append(Node(nid, NodeKind.MEMORY, label, part, "en", {"at": at}))
                nodenum.append(num)
        texts = [n.embed_text() for n in nodes]
        extras = [""] * len(nodes)
        if self.ctx_index != "off":  # same rule as the benchmark harness (archive/ctxindex.py)
            nxt = [Edge("", a.id, b.id, "next", 0.5) for a, b in zip(nodes, nodes[1:], strict=False)]
            plan = index_plan(SimpleNamespace(nodes=nodes, edges=nxt), self.ctx_index)
            texts = [plan[n.id][0] for n in nodes]
            extras = [plan[n.id][1] for n in nodes]
        return [_Spec(n, k, t, x) for n, k, t, x in zip(nodes, nodenum, texts, extras, strict=True)]

    def _clean(self, turns) -> list[tuple[str, str]]:
        if isinstance(turns, (str, bytes, dict)):
            raise ValueError(f"turns must be a list of turns, not one {type(turns).__name__}")
        turns = [_turn_pair(t) for t in turns]
        return [(who, text) for who, text in turns if text and text.strip()]

    def _plan(self, sid: str, row: dict[str, Any] | None, date: str, remove: set[int],
              insert: list[tuple[int, str, str]], create: bool) -> SimpleNamespace:
        """What a change does, without touching anything (pure: reads only the given row)."""
        if create:
            old_turns, old_nums = [], []
        else:
            old_turns, old_nums, date = row["turns"], row["nums"], row["date"]
        keep = [(n, t) for n, t in zip(old_nums, old_turns, strict=True) if n not in remove]
        pairs = sorted(keep + [(n, (who, text)) for n, who, text in insert], key=lambda p: p[0])
        new_nums = [n for n, _ in pairs]
        new_turns = [t for _, t in pairs]
        old = {sp.node.id: sp for sp in self._specs(sid, date, old_turns, old_nums)}
        new_specs = self._specs(sid, date, new_turns, new_nums)
        new = {sp.node.id: sp for sp in new_specs}
        purge = [i for i, sp in old.items()
                 if i not in new or new[i].node.text != sp.node.text or new[i].node.label != sp.node.label]
        purge_set = set(purge)
        add_ids = {i for i in new if i not in old or i in purge_set}
        reidx = [sp for i, sp in new.items()
                 if i in old and i not in purge_set and (sp.embed != old[i].embed or sp.extra != old[i].extra)]
        sess = self._session_node(sid, date) if create else None
        texts = ([sess.embed_text()] if create else []) + [sp.embed for sp in new_specs if sp.node.id in add_ids]
        texts += [sp.embed for sp in reidx]
        return SimpleNamespace(old=list(old), new_specs=new_specs, purge=purge, add_ids=add_ids, reidx=reidx,
                               sess=sess, texts=texts, new_turns=new_turns, new_nums=new_nums, date=date)

    def _preembed(self, sid: str, row: dict[str, Any] | None, date: str, remove: set[int],
                  insert: list[tuple[int, str, str]], create: bool) -> dict[str, Any]:
        """Vectors of a change, computed before the write transaction starts (the file is not
        locked while a slow model runs). The transaction uses them when the session is still as
        it was and embeds the rest itself."""
        pl = self._plan(sid, row, date, remove, insert, create)
        if not pl.texts:
            return {}
        return dict(zip(pl.texts, self.system.embedder.embed(pl.texts), strict=True))

    def _apply_change(self, sid: str, *, date: str, remove: set[int], insert: list[tuple[int, str, str]],
                      create: bool, next_i: int, rev: int, cache: dict[str, Any] | None = None,
                      counts: dict[str, int] | None = None) -> list[str]:
        """The one write path of a session: remove turns, insert turns (numbers are explicit), keep
        nodes, edges, vectors, text index, date cache and the stored session in step. Runs in the
        caller's transaction. Returns the ids of the nodes it created."""
        store = self.system.store
        row = self._row(sid)
        if create and row is not None:
            raise DuplicateId(sid)
        if not create and row is None:
            raise NotFound(sid)
        pl = self._plan(sid, row, date, remove, insert, create)
        date = pl.date
        if cache is None:
            vecs = self.system.embedder.embed(pl.texts) if pl.texts else []  # may fail: nothing written yet
        else:
            need = [t for t in dict.fromkeys(pl.texts) if t not in cache]
            if need:
                cache.update(zip(need, self.system.embedder.embed(need), strict=True))
            vecs = [cache[t] for t in pl.texts]
        k = 0
        if pl.purge:
            more = store.purge_nodes(pl.purge)
            if counts is not None:
                self._add(counts, more)
        if create:
            store.add_node(pl.sess, vecs[0])
            k = 1
        old_pred = {pl.old[j]: pl.old[j - 1] for j in range(1, len(pl.old))}
        resolve_dates = self._s["resolve_dates"]
        created: list[str] = []
        prev_id: str | None = None
        for sp in pl.new_specs:
            nid = sp.node.id
            if nid in pl.add_ids:
                stored = store.add_node(sp.node, vecs[k], index_extra=sp.extra)
                k += 1
                store.add_edge(Edge(f"{nid}>in", nid, sid, "in session", 0.5))
                created.append(nid)
                if resolve_dates:
                    text = self._dated_text(stored)
                    store.set_dated(stored, None if text == stored.text else text)
            if prev_id is not None and (nid in pl.add_ids or prev_id in pl.add_ids or old_pred.get(nid) != prev_id):
                store.add_edge(Edge(f"{nid}>next", prev_id, nid, "next", 0.5))
            prev_id = nid
        base = len(pl.texts) - len(pl.reidx)
        for j, sp in enumerate(pl.reidx):
            store.reindex_node(sp.node.id, vecs[base + j], sp.extra)
        nxt = max(next_i, (max(pl.new_nums) + 1) if pl.new_nums else 0)
        self._put_row({"sid": sid, "date": date, "turns": pl.new_turns, "nums": pl.new_nums,
                       "next_i": nxt, "rev": rev}, create=create)
        return created

    @staticmethod
    def _dated_text(node: Node) -> str:
        from archive.limbo.limbo import _dated

        return _dated(node).text

    # --------------------------------------------------------------- writing
    def add_session(self, date: str, turns, *, sid: str | None = None, user: str | None = None) -> list[str]:
        """One conversation session. `date`: YYYY-MM-DD or an ISO timestamp; turns are
        (speaker, text). A turn longer than TEXT_CAP characters becomes consecutive parts (ids end
        in "#p2", "#p3", ...). The original turns are kept so `reindex` can rebuild. All of it is written in one transaction: an error leaves nothing behind. `user`: write into this
        user's data instead of the memory's own. Returns the ids of the stored nodes."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).add_session(date, turns, sid=sid)
        items = self._clean(turns)
        if not items:
            return []
        sid = sid or f"s{uuid.uuid4().hex[:12]}"
        return self._write(sid, create=True, date=date, items=items)

    def add_turns(self, sid: str, turns, date: str | None = None, *, user: str | None = None) -> list[str]:
        """Add turns to the end of session `sid` (it is created when it does not exist; `date` is
        then required). Numbers, timestamps, the "next" edge and (context_index="prev") the previous
        turn's words continue where the session ended, so the result equals a session written at
        once. Two processes appending to one session never get the same numbers."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).add_turns(sid, turns, date)
        items = self._clean(turns)
        if not items:
            return []
        return self._write(sid, create=None, date=date, items=items)

    def _decide(self, sid: str, row: dict[str, Any] | None, create: bool | None, date: str | None,
                items: list[tuple[str, str]]):
        """(create now?, session date, first turn number, revision, turns to insert) from the
        session as the file has it."""
        if create is None:  # add_turns
            create_now = row is None
            if create_now and date is None:
                raise SettingError(f"add_turns: session {sid!r} does not exist; give date to create it")
            if not create_now and date is not None and not self._same_day(row["date"], date):
                raise SettingError(
                    f"add_turns: date {date!r} differs from the date of session {sid!r} "
                    f"({row['date']!r}); a session has one date"
                )
        else:
            create_now = create
            if create_now and row is not None:
                raise DuplicateId(sid)
        start = 0 if row is None else row["next_i"]
        rev = 0 if row is None else row["rev"] + 1
        d = date if create_now else row["date"]
        ins = [(start + j, who, text) for j, (who, text) in enumerate(items)]
        return create_now, d, start, rev, ins

    def _write(self, sid: str, *, create: bool | None, date: str | None, items: list[tuple[str, str]]) -> list[str]:
        with self._guard():
            pre_key = self.system.store.content_key()
            row0 = self._row(sid)
            create_now, d, start, rev, ins = self._decide(sid, row0, create, date, items)
            cache = self._preembed(sid, row0, d, set(), ins, create_now)  # no file lock yet
            try:
                with self._tx():
                    row = self._row(sid)  # the file's word counts: another process may have written
                    if (row is None) != (row0 is None) or (row is not None and row["rev"] != row0["rev"]):
                        create_now, d, start, rev, ins = self._decide(sid, row, create, date, items)
                    ids = self._apply_change(sid, date=d, remove=set(), insert=ins, create=create_now,
                                             next_i=start + len(ins), rev=rev, cache=cache)
            except BaseException:
                self._speakers = None
                raise
            if self._speakers is not None and self._speakers_key == pre_key:
                self._speakers.update(who for who, _ in items)
            else:
                self._speakers = None
            self._speakers_key = self.system.store.content_key()
            self._warm_updates()
            return ids

    @staticmethod
    def _same_day(a: str, b: str) -> bool:
        return a == b or a[:10] == b[:10]

    def _drop_session(self, sid: str) -> dict[str, int]:
        """Remove a whole session from this index: its nodes, the session node and the stored row."""
        store = self.system.store
        row = self._row(sid)
        ids = [sid]
        if row is not None:
            for sp in self._specs(sid, row["date"], row["turns"], row["nums"]):
                ids.append(sp.node.id)
        out = store.purge_nodes(ids)
        self._del_row(sid)
        return out

    def set_window(self, window: int) -> None:
        """Context window of the answering model (tokens); takes effect on the next recall."""
        with self._guard():
            for v in list(self._family.views.values()):
                v.window = window
                v.system.profile = profile_for_window(window)
                v._fit_vectors()

    def _sessions(self) -> list[tuple[str, str, list[tuple[str, str]]]]:
        with self._guard():
            return [(r["sid"], r["date"], list(r["turns"])) for r in self._all_rows()]

    def sessions(self) -> list[tuple[str, str, list[tuple[str, str]]]]:
        """(sid, date, turns) of every stored session of this user, oldest first."""
        return self._sessions()

    # -------------------------------------------------------------- settings
    def settings(self) -> dict[str, Any]:
        """Every effective switch value."""
        self._family.used()
        return {k: dict(v) if isinstance(v, dict) else v for k, v in self._s.items()}

    def set(self, **switches: Any) -> dict[str, Any]:
        """Change instant switches now. Index-time switches raise IndexMismatch (use reindex).
        Nothing changes if any value is invalid. Returns the effective settings."""
        new = _validate(switches)
        bad = [k for k in new if SWITCHES[k].when == "reindex"]
        if bad:
            raise IndexMismatch(
                f"{', '.join(bad)} change(s) how the memory is written; use "
                f"reindex(new_path, {bad[0]}=...) to build a new file (the old one stays)."
            )
        with self._guard():
            merged = {**self._s, **new}
            check_combination(merged)
            if merged["autopreset"] != "off":
                from archive.autopreset import Router

                Router.precheck(self, merged, {**self._pinned, **new})
            views = list(self._family.views.values())
            plan = []
            for v in views:  # build everything first: a failure changes nothing
                m = {**v._s, **new}
                cross = v._cross_encoder_for(m) if aio2.level_of(m) != "off" else None
                plan.append((v, m, build_config(m), compact_config(m), cross))
            if "device" in new:  # last step that loads something; a GPU failure keeps the CPU
                self._set_device(new["device"])
            for v, m, cfg, cc, cross in plan:
                v._s = m
                v.system.limbo.config = cfg
                v.system.limbo.compact_cfg = cc
                v.system.limbo.cross_encoder = cross
                v._pinned.update(new)
                v._fit_vectors()
            if any(k in new for k in CACHE_KEYS):
                cache = {k: new[k] for k in CACHE_KEYS if k in new}
                for v in views:
                    v._apply_cache()
                if "cache_idle_minutes" in cache and self.path is not None:
                    self._family.set_idle(cache["cache_idle_minutes"] * 60)
            for v in views:
                v._attach_updates()
                v._sync_auto()
            return self.settings()

    def _set_device(self, wish: str) -> None:
        """Reload the embedding session (lock held). Views share the embedder object, so they
        follow. Loading may be slow: waiting calls do not time out."""
        fam = self._family
        emb = self.system.embedder
        if not hasattr(emb, "prepare_device"):
            return
        fam.warm_mark += 1
        fam.warming = True
        try:
            backend = emb.prepare_device(wish)
        finally:
            fam.warming = False
            fam.warm_mark += 1
        emb.use_device(backend)

    def _cross_encoder_for(self, s: dict[str, Any]):
        onnx, tok = cross_encoder_files(s)
        if onnx not in self._xr:
            from archive.rerank import CrossEncoder

            self._xr[onnx] = CrossEncoder(onnx, tok)
        return self._xr[onnx]

    def _attach_cross_encoder(self) -> None:
        if aio2.level_of(self._s) != "off":
            self.system.limbo.cross_encoder = self._cross_encoder_for(self._s)

    # ------------------------------------------------------------ autopreset
    def _sync_auto(self) -> None:
        """Attach, refresh or detach the router after open/set (autopreset keys are instant)."""
        on = self._s["autopreset"] != "off"
        if not on:
            self._router = None
            return
        from archive.autopreset import Router

        if self._router is None:
            self._router = Router(self)
        else:
            self._router.refresh()

    # ------------------------------------------------------- updates (vB4.3 part C)
    def _attach_updates(self) -> None:
        """Give the Limbo the outdated-statement index, or take it away."""
        from archive import updates as _u

        idx = None
        if self._s["updates"] != "off":
            if getattr(self, "_upd", None) is None:
                self._upd = _u.UpdateIndex(self)
            idx = self._upd
        self.system.limbo.updates = idx

    def _warm_updates(self) -> None:
        """vB4.3 part C: the marks of the committed turn are worked out at once (they are a function of
        the stored sessions, so a failure here changes nothing: the next recall does it)."""
        if self._s["updates"] != "off" and getattr(self, "_upd", None) is not None:
            try:
                self._upd.refresh()
            except Exception:
                self._upd._key = None

    def updates(self, *, user: str | None = None) -> list[dict[str, str]]:
        """The current chains of outdated statements: speaker, attribute, id and date of the older
        and of the newest turn. Ids and dates only, no text. Computed from the stored sessions
        whatever the `updates` switch says (the switch decides only whether recall shows them)."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).updates()
        with self._guard(snapshot=True):
            from archive import updates as _u

            idx = getattr(self, "_upd", None)
            if idx is None:
                idx = self._upd = _u.UpdateIndex(self)
            return idx.chains()

    def speakers(self) -> set[str]:
        """Speaker names of this user's sessions; recomputed when the content changed (also by
        another process)."""
        self._family.used()
        key = self.system.store.content_key()
        if self._speakers is None or self._speakers_key != key:
            self._speakers = {who for _, _, turns in self._sessions() for who, _ in turns}
            self._speakers_key = key
        return self._speakers

    # ---------------------------------------------------------------- recall
    def _load(self, question: str) -> tuple[str, ...]:
        if self._router is None:
            self.system.start_task(question)
            return self.system.limbo.node_ids
        return self._router.load(question)

    def load(self, question: str, *, user: str | None = None) -> tuple[str, ...]:
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).load(question)
        with self._guard(snapshot=True):
            if self._s["date_search"] == "off":
                return self._load(question)
            last = self._last_period, self._last_match  # they describe the last recall, not load
            ctx = self._begin43(question, None, None, None)
            try:
                return self._load(ctx.query)
            finally:
                self._end43(ctx)
                self._last_period, self._last_match = last

    def recall(self, question: str, *, user: str | None = None, now: Any = None, since: Any = None,
               until: Any = None) -> str:
        """The memory block for a question. Safe from several threads: each call returns its own
        text. `user`: recall from this user's data. `now`, `since`, `until`: see date_search
        (vB4.3); with date_search off they are refused (since/until) or unused (now)."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).recall(question, now=now, since=since, until=until)
        with self._guard(snapshot=True):
            ctx = self._begin43(question, now, since, until)
            try:
                self._load(question if ctx is None else ctx.query)
                self._fit_note(ctx)
            finally:
                self._end43(ctx)
            return self._finish43(ctx, self.last_limbo.render())

    # ------------------------------------------------- vB4.3: no_match and date_search (glue only)
    _last_match: Any = None
    _last_period: Any = None
    _days_cache: Any = None

    def _begin43(self, question: str, now: Any, since: Any, until: Any):
        """None when both switches are off (the vB4.2 path), else the state of this recall:
        the question to search with and the period / match decision. Call under `_guard`."""
        s = self._s
        if s["date_search"] == "off" and (since is not None or until is not None):
            raise SettingError("since/until need date_search = 'boost' or 'filter' (it is off)")
        if s["no_match"] == "off" and s["date_search"] == "off":
            self._last_match = self._last_period = None
            return None
        from archive import datesearch as DS
        from archive import nomatch as NM

        ctx = SimpleNamespace(question=question, query=question, period=None, scope=None, undo=[], match=None,
                              empty=False)
        try:
            if s["date_search"] != "off":
                period = DS.resolve(question, now, since, until, s["date_search"])
                if period is not None:
                    key = self.system.store.content_key()
                    if self._days_cache is None or self._days_cache[0] != key:
                        self._days_cache = (key, DS.day_index(self.system.store))
                    ctx.period, ctx.query = period, period.query
                    ctx.scope = DS.Scope(period, self._days_cache[1])
                    ctx.undo = ctx.scope.install([self.system.limbo])
            if s["no_match"] != "off":
                ctx.match = NM.judge(self.system.limbo, ctx.query, self._level_settings(),
                                     None if ctx.scope is None else ctx.scope.memory_count(self.system.store))
        except BaseException:
            self._end43(ctx)
            raise
        self._last_period = None if ctx.period is None else ctx.period.as_dict()
        return ctx

    def _fit_note(self, ctx, has_files: bool = False) -> None:
        """When the no_match note and the loaded text together pass Limbo's budget, load again with
        room for the note. Call after `_load`, before `_end43`."""
        m = None if ctx is None else ctx.match
        if m is None or m.decision != "no_match" or m.mode == "empty" or has_files:
            return
        from archive import nomatch as NM

        lim, count = self.last_limbo, self.system.counter.count
        text, note = lim.render(), NM.NOTE + "\n"
        target = lim._last_budget - count(note)
        if not text or target <= 0 or count(note + text) <= lim._last_budget:  # fits, or never can
            return
        self.system.repack_budget = target
        try:
            self._load(ctx.query)
        finally:
            self.system.repack_budget = None

    def _end43(self, ctx) -> None:
        if ctx is not None and ctx.undo:
            from archive import datesearch as DS

            DS.Scope.uninstall(ctx.undo)
            ctx.undo = []

    def _finish43(self, ctx, text: str, has_files: bool = False) -> str:
        """The answer text with the notes of vB4.3 (nothing changes when ctx is None)."""
        if ctx is None:
            return text
        from archive import datesearch as DS
        from archive import nomatch as NM

        if ctx.scope is not None and ctx.period.mode == "filter" and not text.strip() and not has_files:
            ctx.empty = True
            text = DS.empty_note(ctx.period, ctx.scope.memory_count(self.system.store))
        m = ctx.match
        if m is None:
            self._last_match = None
            return text
        if m.decision == "no_match" and has_files:
            m = NM.Match(m.score, m.threshold, "match", "the memory has file evidence for the question", m.mode)
        elif m.decision == "no_match" and ctx.empty:
            m = NM.Match(m.score, m.threshold, "unknown", "no messages in the requested period", m.mode)
        self._last_match = m
        if m.decision != "no_match":
            return text
        note = NM.NOTE
        if m.mode == "empty":
            return note
        return note + "\n" + text if text else note

    def last_match(self) -> dict[str, Any]:
        """no_match decision of the last recall of this user view: score, threshold, decision
        ("match", "no_match" or "unknown"), reason, mode. Never says the answer is "no"."""
        m = self._last_match
        if m is None:
            why = "no_match is off" if self._s["no_match"] == "off" else "no question asked yet"
            return {"score": None, "threshold": None, "decision": "unknown", "reason": why,
                    "mode": self._s["no_match"]}
        return m.as_dict()

    def last_period(self) -> dict[str, Any] | None:
        """The period date_search used for the last recall (since, until, source, mode, phrase,
        query, lowered), or None when it did not limit the search."""
        return self._last_period

    def tool(self, name: str, arguments: dict | str | None, *, user: str | None = None) -> str:
        """Run one model-facing tool (ltm_search, ltm_node, ...) under the same lock and
        snapshot as recall; references like #3 are those of this user's last recall."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).tool(name, arguments)
        return self.system.tools.call(name, arguments)  # locked (see _lock_tools)

    @property
    def last_limbo(self):
        """The Limbo that answered the last question."""
        return self.system.limbo

    def last_route(self) -> dict[str, Any] | None:
        """What the router did for the last question: preset, reason, rejected presets."""
        r = self._router.last if self._router is not None else None
        return None if r is None else r.as_dict()

    def close(self) -> None:
        """Close this memory. The memory that was opened closes every user view with it; closing
        a view from `for_user` closes only that view."""
        fam = self._family
        workers = []
        if fam.root is self:  # tell them first; wait for them after the lock is free
            workers = [w for w in (fam.timer, fam.warmer) if w is not None]
            fam.timer = fam.warmer = None
            for w in workers:
                w.cancel()
        with fam.lock:
            if fam.root is not self:
                if not getattr(self, "_closed", False):
                    self._closed = True
                    if fam.views.get(self.user) is self:
                        del fam.views[self.user]
                    self._close_view()
                return
            for v in list(fam.views.values()):
                if not getattr(v, "_closed", False):
                    v._closed = True
                    v._close_view()
            fam.views.clear()
        for w in workers:
            w.finish()
        if fam.root is self:
            fam.helper.stop()

    def _close_view(self) -> None:
        """Close the view's store and keep no stored text: a closed view hears of no removal."""
        self.system.limbo.forget_shown()
        self._forget_memos()
        self.system.close()

    def __enter__(self) -> AIOMemory:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # --------------------------------------------------------------- reindex
    def reindex(self, new_path: str | None, **overrides: Any) -> AIOMemory:
        """Build a new memory from the original sessions with other settings (usually
        index-time ones). The current file is not touched. `new_path` must not exist. Every user
        of the file is copied; turn numbers are kept. Deleted turns stay deleted."""
        with self._guard():
            s = self._reindex_settings(new_path, overrides)
            with _undo_new_files(new_path):
                new = AIOMemory.open(new_path, window=self.window, config=s, user=self.user,
                                     lock_timeout=self._family.lock_timeout)
                try:
                    cut = self._can_cut(new)
                    users = self.users()
                    for u in users:
                        src = self.for_user(u)
                        dst = new.for_user(u) if u != new.user else new
                        for row in src._all_rows():
                            dst._create_from_row(row, **({"cache": src._cut_cache(dst, row)} if cut else {}))
                except BaseException:
                    new.close()
                    raise
            return new

    def _reindex_settings(self, new_path: str | None, overrides: dict[str, Any]) -> dict[str, Any]:
        """The settings of the memory `reindex` builds; refuses a target that cannot be used."""
        given = _validate(overrides)
        s = {**self._s, **given}
        if not uses_gemma(s) and SIZE_KEY not in given:
            s[SIZE_KEY] = 768  # a size belongs to gemma: not carried over to another embedder
        if new_path is not None and _file_has_content(new_path):
            raise SettingError(f"reindex: {new_path} already exists; give a new file name")
        if self.path is not None and new_path is not None and Path(new_path).resolve() == Path(self.path).resolve():
            raise SettingError("reindex: the new file must differ from the current one")
        check_combination(s)
        return s

    def _can_cut(self, new: AIOMemory) -> bool:
        """Whether `new`'s vectors are this memory's cut shorter, so reindex needs no model."""
        return shorten.applies(self.system.embedder.embedder_id, new.system.embedder.embedder_id,
                               self._s, new._s)

    def _cut_cache(self, dst: AIOMemory, row: dict[str, Any]) -> dict[str, Any]:
        """{embedded text: vector of `dst`'s size} of the stored nodes of one session."""
        store = self.system.store

        def lookup(nid: str):
            node = store.get_node(nid)
            vec = store.stored_vector(nid)
            return None if node is None or vec is None else (node.label, node.text, vec)

        return shorten.node_cache(dst, row, lookup)

    def _create_from_row(self, row: dict[str, Any], cache: dict[str, Any] | None = None) -> None:
        """`cache`: {embedded text: vector} already known; the rest is embedded."""
        with self._guard():
            items = [(n, w, t) for n, (w, t) in zip(row["nums"], row["turns"], strict=True)]
            with self._tx():
                self._apply_change(row["sid"], date=row["date"], remove=set(), insert=items, create=True,
                                   next_i=row["next_i"], rev=row["rev"], cache=cache)
            self._speakers = None

    # ----------------------------------------------------- forget and edit
    def _resolve(self, ids: Iterable[str]) -> tuple[dict[str, set[int] | None], list[str], int]:
        """Ids -> ({sid: turn numbers, or None for the whole session}, other node ids, unknown)."""
        sessions: dict[str, set[int] | None] = {}
        others: list[str] = []
        unknown = 0
        store = self.system.store
        for i in ids:
            i = str(i)
            if self._row(i) is not None:
                sessions[i] = None
                continue
            m = ID_RE.match(i)
            row = self._row(m["sid"]) if m else None
            if row is not None and int(m["num"]) in row["nums"]:
                cur = sessions.setdefault(m["sid"], set())
                if cur is not None:
                    cur.add(int(m["num"]))
            elif store.get_node(i) is not None:
                others.append(i)
            else:
                unknown += 1
        return sessions, others, unknown

    def find_text(self, text_match: str) -> list[str]:
        """Ids of the stored turns of this user whose text contains `text_match` (case-folded,
        archive.casefold). For a dry run before `forget(text_match=...)`."""
        key = fold(text_match)
        if not key.strip():
            raise ValueError("text_match is empty")
        out = []
        with self._guard():
            for row in self._all_rows():
                for num, (_, text) in zip(row["nums"], row["turns"], strict=True):
                    if key in fold(text):
                        out.append(f"{row['sid']}:{num:05d}")
        return out

    def forget(self, *, sid: str | None = None, ids: Iterable[str] | None = None,
               text_match: str | None = None, user: str | None = None, dry_run: bool = False,
               vacuum: bool = False) -> dict[str, Any]:
        """Delete for good. Selectors (at least one; an empty call raises):
          sid          a whole session (all its turns and the session node);
          ids          turn ids ("s1:00003"; a part id "...#p2" deletes the whole turn), session
                       ids, or ids of nodes that belong to no session;
          text_match   every turn whose text contains it (case-folded); with dry_run=True nothing
                       is deleted and {"dry_run": True, "matches": [ids]} is returned;
          user         with no other selector: everything of that user. With a selector: the
                       user whose data is searched (default: this memory's user).
        Removed: nodes with every version, vectors, text index entries, edges, access records,
        episodes mentioning them, the date cache and the stored original session; the text index is
        merged, freed pages are zeroed and the write-ahead log is
        truncated. A middle turn is cut out of the "next" chain, the turn after it gets a new
        index text (context_index="prev"), numbers are never reused. Returns counts only (never
        text): turns, sessions, nodes, versions, vectors, edges, access, episodes, dates,
        unknown (ids that did not exist), wal_truncated."""
        if sid is None and ids is None and text_match is None and user is None:
            raise ValueError("forget needs a selector: sid, ids, text_match or user")
        if isinstance(ids, str):  # one id, not its characters
            ids = [ids]
        elif isinstance(ids, (bytes, bytearray)):
            raise TypeError("forget: ids must be text or a list of texts")
        who = self.user if user is None else check_user(user)
        if who != self.user:
            whole = sid is None and ids is None and text_match is None
            return self.for_user(who).forget(sid=sid, ids=ids, text_match=text_match, dry_run=dry_run,
                                             vacuum=vacuum, user=who if whole else None)
        with self._guard():
            if text_match is not None:
                matches = self.find_text(text_match)
                if dry_run:
                    return {"dry_run": True, "matches": matches}
            else:
                matches = []
            if dry_run:
                raise ValueError("dry_run is for text_match; give text_match to preview a deletion")
            whole_user = sid is None and ids is None and text_match is None
            want = list(matches) + ([sid] if sid is not None else []) + list(ids or [])
            out = dict.fromkeys(("turns", "sessions", "nodes", "versions", "vectors", "edges", "access",
                                 "episodes", "dates", "unknown"), 0)
            store = self.system.store
            scan_once = getattr(store, "one_log_scan", None)  # not in memory only
            try:
                with self._tx(), scan_once(out) if scan_once else nullcontext():
                    if whole_user:
                        self._forget_user(out)
                    else:
                        sessions, others, out["unknown"] = self._resolve(want)
                        self._forget_plan(sessions, others, out)
            except BaseException:
                self._speakers = None
                raise
            out["wal_truncated"] = self._finish_hard(vacuum)
            return out

    def _add(self, out: dict[str, int], more: dict[str, int]) -> None:
        for k, v in more.items():
            out[k] = out.get(k, 0) + v

    def _forget_user(self, out: dict[str, int]) -> None:
        store = self.system.store
        for row in self._all_rows():
            out["sessions"] += 1
            out["turns"] += len(row["nums"])
        self._add(out, store.purge_user())
        if self.path is None:
            self._rows.clear()
        else:
            store.db.execute("DELETE FROM aio_sessions WHERE user = ?", (self.user,))

    def _forget_plan(self, sessions: dict[str, set[int] | None], others: list[str], out: dict[str, int]) -> None:
        store = self.system.store
        for sid, nums in sorted(sessions.items()):
            row = self._row(sid)
            if nums is not None and set(row["nums"]) <= nums:
                nums = None  # every turn goes: the session goes
            if nums is None:
                out["sessions"] += 1
                out["turns"] += len(row["nums"])
                self._add(out, self._drop_session(sid))
                continue
            out["turns"] += len(nums)
            rev = row["rev"] + 1
            self._apply_change(sid, date=row["date"], remove=set(nums), insert=[], create=False,
                               next_i=row["next_i"], rev=rev, counts=out)
        if others:
            self._add(out, store.purge_nodes(others))

    def edit(self, id: str, text: str, *, user: str | None = None) -> list[str]:
        """Replace the text of one turn for good (the old words are removed from the nodes, their
        versions, the vector, the text index, the date cache, the stored session and the
        neighbouring turn's index text). `id` is a turn id; a part id "...#p2" is refused
        (edit the turn). A node that belongs to no session is edited in place the same way.
        Returns the ids of the turn's nodes."""
        if user is not None and check_user(user) != self.user:
            return self.for_user(user).edit(id, text)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("edit: text is empty; use forget to delete")
        with self._guard():
            m = ID_RE.match(id)
            if m and m["part"] is not None and self._row(m["sid"]) is not None:
                raise ValueError(f"edit: {id!r} is one part of a long turn; edit the turn {m['sid']}:{m['num']}")
            row = self._row(m["sid"]) if m else None
            try:
                with self._tx():
                    if row is not None and int(m["num"]) in row["nums"]:
                        num = int(m["num"])
                        who = row["turns"][row["nums"].index(num)][0]
                        rev = row["rev"] + 1
                        self._apply_change(
                            row["sid"], date=row["date"], remove={num}, insert=[(num, who, text)],
                            create=False, next_i=row["next_i"], rev=rev)
                        new = self._row(row["sid"])
                        ids_out = [sp.node.id for sp in self._specs(new["sid"], new["date"], new["turns"], new["nums"])
                                   if sp.num == num]
                    else:
                        node = self.system.store.get_node(id)
                        if node is None:
                            raise NotFound(id)
                        probe = Node(node.id, node.kind, node.label, text)
                        vec = self.system.embedder.embed([probe.embed_text()])[0]
                        self.system.store.rewrite_node(id, text=text, vector=vec)
                        ids_out = [id]
            except BaseException:
                self._speakers = None
                raise
            self._speakers = None
            self._finish_hard()
            return ids_out

    def _finish_hard(self, vacuum: bool = False) -> bool:
        """After a hard operation: forget what Limbo rendered, merge, truncate the log."""
        for v in list(self._family.views.values()):
            v._wipe_working_state()
        st = self.system.store
        ok = True
        if hasattr(st, "checkpoint"):
            ok = st.checkpoint()
            if vacuum and hasattr(st, "vacuum"):
                st.vacuum()
                ok = st.checkpoint() and ok
        return ok

    def _wipe_working_state(self) -> None:
        lim = self.system.limbo
        lim.clear()
        lim.forget_shown()
        self._forget_memos()


# ------------------------------------------------------------------- CLI
def render_toml(preset: str = "gemma") -> str:
    """The packaged, commented settings file with the preset's values filled in."""
    text = TOML_PATH.read_text(encoding="utf-8")
    for k, v in _layer(preset).items():
        lit = json.dumps(v) if isinstance(v, str) else str(v).lower() if isinstance(v, bool) else repr(v)
        text, n = re.subn(rf"(?m)^{k} = .*$", f"{k} = {lit}", text)
        if n != 1:
            raise SettingError(f"toml template lacks a line for {k}")
    return text


def _parse_assign(item: str) -> tuple[str, Any]:
    key, sep, raw = item.partition("=")
    if not sep:
        raise SettingError(f"--set expects name=value, got {item!r}")
    try:
        return key.strip(), tomllib.loads(f"v = {raw.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        return key.strip(), raw.strip()  # bare word -> text


CLI_CLASS = None  # the memory class the commands open (archive.vb42_cli sets it); None = AIOMemory


def _forget_cli(args) -> None:
    """`forget`: show what would be deleted, ask, then delete (--yes skips the question)."""
    files = getattr(args, "files", None) or []
    if not (args.sid or args.ids or args.text_match or args.user is not None or files):
        raise SettingError("forget needs a selector: --sid, --id, --text-match, --user or --file")
    if files and CLI_CLASS is None:
        raise SettingError("--file needs archive.vb7 (python -m archive.vb7 forget ... --file ID)")
    mem = (CLI_CLASS or AIOMemory).open(args.db, user=args.user or "", window=8192)
    try:
        who = mem.user
        shown: list[str] = []
        if args.text_match:
            shown += mem.find_text(args.text_match)
        shown += list(args.ids or []) + ([args.sid] if args.sid else []) + [f"file {f}" for f in files]
        if shown:
            print(f"user {who!r}: {len(shown)} selected id(s):")
            for i in shown[:50]:
                print(f"  {i}")
            if len(shown) > 50:
                print(f"  ... and {len(shown) - 50} more")
        else:
            rows = mem._all_rows()
            nfiles = len(mem.files()) if hasattr(mem, "files") else 0
            print(f"user {who!r}: ALL data ({len(rows)} sessions, {sum(len(r['nums']) for r in rows)} turns"
                  + (f", {nfiles} files" if nfiles else "") + ")")
        if args.dry_run:
            print("dry run: nothing deleted")
            return
        if not args.yes:
            if not sys.stdin.isatty():
                raise SettingError("forget asks for confirmation; run it in a terminal or pass --yes")
            if input("Delete for good (this cannot be undone)? [y/N] ").strip().lower() not in ("y", "yes"):
                print("cancelled")
                return
        extra = {"file": files} if files else {}
        res = mem.forget(sid=args.sid, ids=args.ids or None, text_match=args.text_match,
                         user=None if (args.sid or args.ids or args.text_match or files) else who, **extra)
        print("deleted: " + ", ".join(f"{k}={v}" for k, v in res.items()))
    finally:
        mem.close()


def main(argv: list[str] | None = None, prog: str = "python -m archive.vb7") -> int:
    import argparse

    p = argparse.ArgumentParser(prog=prog, description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init", help="write the default settings file (commented)")
    a.add_argument("path", nargs="?", default="vb3_aio.toml")
    a.add_argument("--preset", choices=list(PRESETS), default="gemma")
    a.add_argument("--force", action="store_true", help="overwrite an existing file")
    sub.add_parser("presets", help="list the ready-made settings: name, purpose, window")
    b = sub.add_parser("show", help="print the effective settings")
    b.add_argument("--config", help="preset name or .toml file")
    b.add_argument("--db", help="memory file: show the index-time settings saved in it")
    b.add_argument("--window", type=border, default=8192, help="for the vector length used in searches")
    b.add_argument("--set", dest="sets", action="append", default=[], metavar="name=value")
    c = sub.add_parser("reindex", help="build a new memory file with other settings")
    c.add_argument("old")
    c.add_argument("new")
    c.add_argument("--config", help="preset name or .toml file (instead of the old file's settings)")
    c.add_argument("--set", dest="sets", action="append", default=[], metavar="name=value")
    c.add_argument("--window", type=int, default=8192)
    c.add_argument("--files-dir", help="where the old file's originals are (default <old>.files)")
    u = sub.add_parser("users", help="list the users of a memory file with their session and turn counts")
    u.add_argument("db")
    f = sub.add_parser("forget", help="delete turns, a session or a user's data for good")
    f.add_argument("db")
    f.add_argument("--user", help="the user whose data is meant (alone: ALL of that user's data; '' = default user)")
    f.add_argument("--sid", help="a whole session")
    f.add_argument("--id", dest="ids", action="append", metavar="ID", help="a turn id (repeatable)")
    f.add_argument("--text-match", help="every turn that contains this text (case-folded)")
    f.add_argument("--file", dest="files", action="append", metavar="ID", help="a file id (repeatable)")
    f.add_argument("--dry-run", action="store_true", help="list what would be deleted, delete nothing")
    f.add_argument("--yes", action="store_true", help="do not ask")
    args = p.parse_args(argv)
    try:
        over = dict(_parse_assign(x) for x in getattr(args, "sets", []))
        if args.cmd == "init":
            out = Path(args.path)
            if out.exists() and not args.force:
                raise SettingError(f"{out} exists; use --force to overwrite")
            out.write_text(render_toml(args.preset), encoding="utf-8")
            print(f"wrote {out} (preset {args.preset})")
        elif args.cmd == "presets":
            info = {**BASE_INFO, **PRESET_INFO}
            for name in PRESETS:
                i = info.get(name, {})
                print(f"{name}\n  purpose: {i.get('purpose', '')}\n  window:  {i.get('window', '')}")
            print("\nChanging embedder, context_index, split_long_turns, gemma_bits or vector_size requires a reindex.")
        elif args.cmd == "users":
            mem = (CLI_CLASS or AIOMemory).open(args.db)
            try:
                for name in mem.users():
                    rows = mem.for_user(name)._all_rows()
                    print(f"{name!r}: {len(rows)} sessions, {sum(len(r['nums']) for r in rows)} turns")
            finally:
                mem.close()
        elif args.cmd == "forget":
            _forget_cli(args)
        elif args.cmd == "show":
            s, _ = resolve(args.config, over)
            if args.db:
                saved = read_index_meta(args.db)
                if saved is None:
                    raise SettingError(f"{args.db} has no saved AIO settings")
                if gone := removed_parts(saved):
                    raise IndexMismatch(old_file_error(args.db, gone, saved))
                s.update({BITS_KEY: 32, SIZE_KEY: 768, **saved})
                if not uses_gemma(s):
                    del s[BITS_KEY], s[SIZE_KEY]  # no precision to speak of
            width = max(map(len, s))
            for k, v in s.items():
                print(f"{k:{width}s} = {v!r:12}  [{SWITCHES[k].when}]")
            if uses_gemma(s):
                stored = s.get(SIZE_KEY, 768)
                print(f"searches at a window of {args.window} tokens use "
                      f"{search_length(s, args.window, stored)} of the {stored} stored numbers")
        else:
            from archive.vb42 import reindex_file  # loads no model of the old file

            new = reindex_file(args.old, args.new, window=args.window, config=args.config,
                               files_dir=args.files_dir, **over)
            n = sum(len(new.for_user(u)._all_rows()) for u in new.users())
            new.close()
            print(f"reindexed {n} sessions: {args.old} -> {args.new} (old file unchanged)")
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
