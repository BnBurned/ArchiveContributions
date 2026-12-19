"""Archive vB3.AIO ("all in one"): vB3 with every option behind a switch.

    from archive.vb3_aio import AIOMemory
    mem = AIOMemory.open("brain.sqlite3", window=8192)          # defaults = vB3.potion
    mem = AIOMemory.open(None, config="gemma")                  # preset = vB3.gemma
    mem = AIOMemory.open("brain.sqlite3", config="my.toml", bm25=False)   # file, then overrides
    mem.add_session("2023-05-08", [("Ada", "I adopted a cat yesterday."), ("Can", "Name?")])
    print(mem.recall("What pet did Ada adopt?"))
    mem.set(speaker_prior=False, decompose=True)                # instant switches
    mem.settings()                                              # every effective value
    new = mem.reindex("brain-gemma.sqlite3", embedder="gemma")  # index-time switches: new file

Two kinds of switch (full table and defaults: archive/vb3_aio.toml):
  instant   search and selection settings; change on a stored memory at once (`set`).
  reindex   settings applied while writing (embedder, context_index, split_long_turns). They are
            saved in the sqlite file; opening it with other values raises IndexMismatch.
            `reindex` replays the original sessions (kept in the file) into a new file and
            leaves the old one untouched. Vectors of two embedders are never mixed.

Defaults reproduce vB3.potion exactly (archive/vb3_potion.py); preset "gemma" reproduces
vB3.gemma; preset "locomo" = potion + context_index prev + learned ranker (P4). Recall, load, close come from VB2Memory; add_session from VB3Memory (one code
path, no copy). Command line: `python -m archive.vb3_aio --help`.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archive.context.budget import profile_for_window
from archive import aio2
from archive.contracts import LimboConfig
from archive.core import MemorySystem
from archive.embed import get_embedder
from archive.errors import ConfigError, EmbedderMismatch
from archive.ltm import InMemoryLTM
from archive.vb3 import V7, VB3Memory

VERSION = "vB3.AIO"
HERE = Path(__file__).resolve().parent
TOML_PATH = HERE / "vb3_aio.toml"
EMBEDDER_NAMES = {"potion": "model2vec", "gemma": "gemma", "hashing": "hashing",
                  "potion-2m": "potion-2m", "potion-8m": "potion-8m", "potion-32m": "potion-32m"}
SMALL_EMBEDDERS = ("potion-2m", "potion-8m", "potion-32m")  # English, no trained learned ranker
INDEX_KEYS = ("embedder", "context_index", "split_long_turns")
SECOND_KEY = "second_embedder"  # index-time too, but saved only when on (files of AIO.2 stay readable)
SECOND_NAMES = ("gemma",)  # embedders that can be stored beside the first one (autopreset cascade)
NAME_LISTS = ("autopreset_allow", "autopreset_ban")  # preset names: comma-separated text or a list
PRF_WEIGHT = 0.3  # value of prf_weight when the `prf` switch is on (phase 3 setting)


class SettingError(ConfigError, ValueError):
    """Unknown switch, wrong type, value out of range or an incompatible combination."""


class IndexMismatch(SettingError, EmbedderMismatch):
    """A file written with other index-time settings; the message names `reindex`."""


@dataclass(frozen=True)
class Switch:
    name: str
    kind: str  # bool | int | float | choice | str
    default: Any
    when: str  # "instant" | "reindex"
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()
    flip: Any = None  # value used for "other than default" in the switch table (dev only)

    def check(self, value: Any) -> Any:
        n = self.name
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
    _S("embedder", "choice", "potion", "reindex", choices=tuple(EMBEDDER_NAMES), flip="gemma"),
    _S("context_index", "choice", "off", "reindex", choices=("off", "prev"), flip="prev"),
    _S("split_long_turns", "bool", True, "reindex", flip=False),
    _S("second_embedder", "choice", "off", "reindex", choices=("off", *SECOND_NAMES), flip="gemma"),
    # --- instant: text search
    _S("bm25", "bool", True, "instant", flip=False),
    _S("bm25_k1", "float", 1.2, "instant", 0.0, 10.0, flip=2.0),
    _S("bm25_b", "float", 0.75, "instant", 0.0, 1.0, flip=0.4),
    # --- instant: ranking
    _S("speaker_prior", "bool", True, "instant", flip=False),
    _S("speaker_bonus", "float", 0.2, "instant", 0.0, 5.0, flip=0.4),
    _S("speaker_penalty", "float", 0.1, "instant", 0.0, 5.0, flip=0.2),
    _S("learned_ranker", "bool", False, "instant", flip=True),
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
    _S("autopreset", "choice", "off", "instant", choices=("off", "rules", "cascade"), flip="rules"),
    _S("autopreset_allow", "str", "", "instant"),
    _S("autopreset_ban", "str", "", "instant"),
    _S("autopreset_max_heavy", "float", 0.25, "instant", 0.0, 1.0),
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
)}  # fmt: skip
DEFAULTS = {n: s.default for n, s in SWITCHES.items()}
PRESETS: dict[str, dict[str, Any]] = {
    "potion": {  # the defaults: vB3.potion
        "embedder": "potion", "context_index": "off", "split_long_turns": True, "learned_ranker": False,
    },
    # context-enriched index text and the learned ranker on top of potion
    "locomo": {
        "embedder": "potion", "context_index": "prev", "split_long_turns": True, "learned_ranker": True,
    },
    # vB3.AIO.2: potion defaults + compact evidence pack
    "compact": {
        "embedder": "potion", "context_index": "off", "split_long_turns": True, "compact_pack": True,
    },
    # the same + light reranker (MiniLM needed)
    "precise": {
        "embedder": "potion", "context_index": "off", "split_long_turns": True,
        "compact_pack": True, "reranker": "light",
    },
    "gemma": {"embedder": "gemma", "context_index": "off", "learned_ranker": False},  # vB3.gemma
}

from archive.aio_presets import PRESET_INFO, PRESET_SETTINGS  # purpose presets: data only

PRESETS.update({k: v for k, v in PRESET_SETTINGS.items() if k not in PRESETS})
BASE_INFO = {  # purpose and window of the earlier presets (listed by the `presets` command)
    "potion": dict(amac="Varsayılan (vB3.potion).", pencere="her pencere"),
    "gemma": dict(amac="vB3.gemma.", pencere="4096 / 8192"),
    "locomo": dict(amac="Günlük sohbet: bağlamlı indeksleme ve öğrenilmiş sıralayıcı, potion ile.", pencere="her pencere"),
    "compact": dict(amac="Kısa kanıt paketi, reranker yok (vB3.AIO.2). potion için önerilen.", pencere="her pencere"),
    "precise": dict(amac="Kısa kanıt paketi + hafif reranker (vB3.AIO.2).", pencere="her pencere"),
}


# ------------------------------------------------------------------ settings
def _validate(values: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in values.items():
        if k not in SWITCHES:
            near = [n for n in SWITCHES if n.startswith(k[:3])] or list(SWITCHES)
            raise SettingError(f"unknown switch {k!r}; known: {', '.join(near)}")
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


_NOT_PRESET_KEYS = ("autopreset", "max_ram_mb", "max_latency_ms", "second_embedder", "reranker_model",
                    "reranker_light_model", "reranker_heavy_model", "reranker_tiny_model")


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


def ltr_model_for(embedder: str, context_index: str) -> tuple[str, int, str]:
    """(model path, pool, mode) of the learned ranker trained for this embedder and index mode."""
    name = f"{embedder}_{'prev' if context_index == 'prev' else 'noctx'}.json"
    path = HERE / "ltr_models" / name
    if not path.is_file():
        raise SettingError(
            f"learned_ranker: no trained model for embedder={embedder!r}, "
            f"context_index={context_index!r}; turn learned_ranker off or reindex"
        )
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    trained = meta["embedder"].removeprefix("cache:")
    want = EMBEDDER_NAMES[embedder]
    if trained not in (want, embedder) or (meta["ctx"] == "prev") != (context_index == "prev"):
        raise SettingError(f"learned_ranker: {path.name} was trained for another setup ({meta})")
    return str(path), int(meta["N"]), str(meta["mode"])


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
    if s["learned_ranker"] and aio2.level_of(s) != "off":
        raise SettingError(
            "learned_ranker and reranker are both on: both reorder the same candidate pool "
            "(the reranker first, then the learned ranker on its output), which was never "
            "measured. Turn one off."
        )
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
    if s["second_embedder"] != "off" and s["second_embedder"] == s["embedder"]:
        raise SettingError("second_embedder must differ from embedder (it is a second index beside the first)")
    if s["learned_ranker"] and s["embedder"] in SMALL_EMBEDDERS:
        raise SettingError(
            f"learned_ranker has no trained model for embedder={s['embedder']!r} (it exists only "
            "for potion and gemma); turn learned_ranker off."
        )
    if s["learned_ranker"]:
        ltr_model_for(s["embedder"], s["context_index"])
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
    if s["learned_ranker"]:
        path, pool, mode = ltr_model_for(s["embedder"], s["context_index"])
        kw.update(ltr_pool=pool, ltr_mode=mode, ltr_model=path)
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


def store_options(s: dict[str, Any]) -> dict[str, Any]:
    if s["bm25"]:
        return {"text_rank": "bm25", "bm25_k1": s["bm25_k1"], "bm25_b": s["bm25_b"]}
    return {"text_rank": "tfidf"}


# ------------------------------------------------------------- persistence
def _file_has_content(path: str) -> bool:
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


def read_index_meta(path: str) -> dict[str, Any] | None:
    """The index-time settings saved in a memory file; None if it is not an AIO file."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = db.execute("SELECT value FROM meta WHERE key = 'aio_index'").fetchone()
    except sqlite3.DatabaseError:
        return None
    finally:
        db.close()
    return None if row is None else json.loads(row[0])


class AIOMemory(VB3Memory):
    """VB3Memory whose settings come from `SWITCHES` (see the module doc)."""

    def __init__(self, system: MemorySystem, settings: dict[str, Any], window: int, path: str | None):
        super().__init__(system)
        self._s = dict(settings)
        self.window = window
        self.path = path
        self.ctx_index = settings["context_index"]
        self.split_long_turns = settings["split_long_turns"]
        self._xr: dict[str, Any] = {}
        self._mem_sessions: list[tuple[str, str, list[tuple[str, str]]]] = []
        self._pinned: dict[str, Any] = {}  # values the user gave (open overrides, set): they win over a routed preset
        self._base_name: str | None = None  # preset the memory was opened with
        self._second: AIOMemory | None = None  # second index (second_embedder), autopreset cascade
        self._router = None  # archive.autopreset.Router when autopreset != "off"
        self._active = None  # Limbo that answered the last question when it was not the main one
        self.picked: tuple[str, str, dict[str, str]] | None = None
        self._speakers: set[str] | None = set() if path is None or not _file_has_content(path) else None
        self._attach_cross_encoder()

    # ----------------------------------------------------------------- open
    @classmethod
    def open(
        cls, path: str | None = None, *, window: int = 8192, config: Any = None, **overrides: Any
    ) -> AIOMemory:
        """`config`: preset name ("potion", "gemma"), path of a .toml file, or a dict of
        switches; `overrides` (keyword switches) win over it. For an existing file the
        index-time settings come from the file; giving different ones raises IndexMismatch.
        config="auto" (or autopreset on without a config): a new memory gets the best preset
        this machine and the limits allow (`picked` says which and why)."""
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
            for k in INDEX_KEYS + (SECOND_KEY,):
                have = saved.get(k, DEFAULTS[k])
                if k in explicit and s[k] != have:
                    raise IndexMismatch(
                        f"{path} was indexed with {k}={have!r}, not {s[k]!r}. Index-time "
                        f"settings cannot change in place: build a new file with "
                        f"reindex(new_path, {k}={s[k]!r}) (the old file stays)."
                    )
            s.update({k: saved.get(k, DEFAULTS[k]) for k in INDEX_KEYS + (SECOND_KEY,)})
        check_combination(s)
        emb = get_embedder(EMBEDDER_NAMES[s["embedder"]])
        opts = store_options(s)
        if path is None:
            store = InMemoryLTM(emb.embedder_id, **opts)
        else:
            from archive.ltm.sqlite_store import SQLiteLTM

            try:
                store = SQLiteLTM(path, emb.embedder_id, **opts)
            except EmbedderMismatch as exc:
                raise IndexMismatch(f"{exc}; use reindex to build a file for another embedder") from exc
            with store._db:  # autocommit connection; own table + meta row, same file
                store._db.execute(
                    "CREATE TABLE IF NOT EXISTS aio_sessions (seq INTEGER PRIMARY KEY AUTOINCREMENT,"
                    " sid TEXT UNIQUE NOT NULL, date TEXT NOT NULL, turns TEXT NOT NULL)"
                )
                meta = {k: s[k] for k in INDEX_KEYS}
                if s[SECOND_KEY] != "off":
                    meta[SECOND_KEY] = s[SECOND_KEY]
                store._db.execute("INSERT OR IGNORE INTO meta VALUES ('aio_index', ?)", (json.dumps(meta),))
        system = MemorySystem(
            store, emb, profile_for_window(window), limbo_config=build_config(s), archive_tasks=False
        )
        system.limbo.compact_cfg = compact_config(s)
        mem = cls(system, s, window, path)
        mem._pinned, mem._base_name = _pinned_and_base(config, overrides, s)
        mem.picked = picked  # (preset, reason, {rejected: reason}) when the machine decided, else None
        try:
            mem._open_second(s)
            mem._sync_auto()
        except Exception:
            mem.close()
            raise
        return mem

    # --------------------------------------------------------------- writing
    def add_session(self, date: str, turns, *, sid: str | None = None) -> list[str]:
        """As VB3Memory.add_session; the original turns are kept so `reindex` can rebuild."""
        turns = [(who, text) for who, text in turns if text and text.strip()]
        if not turns:
            return []
        import uuid

        sid = sid or f"s{uuid.uuid4().hex[:12]}"
        ids = super().add_session(date, turns, sid=sid)
        if self._speakers is not None:
            self._speakers.update(who for who, _ in turns)
        if self._second is not None:  # the second index gets the same sessions under the same ids
            self._second.add_session(date, turns, sid=sid)
        if self.path is None:
            self._mem_sessions.append((sid, date, turns))
        else:
            self.system.store._db.execute(
                "INSERT INTO aio_sessions (sid, date, turns) VALUES (?, ?, ?)",
                (sid, date, json.dumps(turns, ensure_ascii=False)),
            )
        return ids

    def set_window(self, window: int) -> None:
        """Context window of the answering model (tokens); takes effect on the next recall."""
        self.window = window
        self.system.profile = profile_for_window(window)
        if self._second is not None:
            self._second.set_window(window)

    def _sessions(self) -> list[tuple[str, str, list[tuple[str, str]]]]:
        if self.path is None:
            return list(self._mem_sessions)
        rows = self.system.store._db.execute("SELECT sid, date, turns FROM aio_sessions ORDER BY seq")
        return [(sid, date, [tuple(t) for t in json.loads(turns)]) for sid, date, turns in rows]

    # -------------------------------------------------------------- settings
    def settings(self) -> dict[str, Any]:
        """Every effective switch value."""
        return dict(self._s)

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
        merged = {**self._s, **new}
        check_combination(merged)
        if merged["autopreset"] != "off":
            from archive.autopreset import Router

            Router.precheck(self, merged, {**self._pinned, **new})
        cfg = build_config(merged)
        cross = self._cross_encoder_for(merged) if aio2.level_of(merged) != "off" else None
        self._s = merged
        self.system.limbo.config = cfg
        self.system.limbo.compact_cfg = compact_config(merged)
        self.system.limbo.cross_encoder = cross
        store = self.system.store
        opts = store_options(merged)
        store.text_rank = opts["text_rank"]
        store.bm25_k1 = opts.get("bm25_k1", store.bm25_k1)
        store.bm25_b = opts.get("bm25_b", store.bm25_b)
        self._pinned.update(new)
        self._sync_auto()
        return self.settings()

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
    def _open_second(self, s: dict[str, Any]) -> None:
        """The second index (second_embedder): same sessions, other embedder, own store beside the file."""
        if s[SECOND_KEY] == "off":
            return
        from archive import resources as R

        if s["autopreset"] == "cascade" and not R._present(s[SECOND_KEY]):
            raise SettingError(
                f"second_embedder={s[SECOND_KEY]!r}: its model files are not on this machine "
                f"(download with: python -m archive.models download {s[SECOND_KEY]})"
            )
        second_path = None if self.path is None else f"{self.path}.second.sqlite3"
        cfg = {**DEFAULTS, "embedder": s[SECOND_KEY], "context_index": s["context_index"],
               "split_long_turns": s["split_long_turns"], "bm25": s["bm25"], "bm25_k1": s["bm25_k1"], "bm25_b": s["bm25_b"]}
        self._second = AIOMemory.open(second_path, window=self.window, config=cfg)

    def _sync_auto(self) -> None:
        """Attach, refresh or detach the router after open/set (autopreset keys are instant)."""
        on = self._s["autopreset"] != "off"
        if not on:
            self._router = None
            self._active = None
            return
        from archive.autopreset import Router

        if self._router is None:
            self._router = Router(self)
        else:
            self._router.refresh()

    def speakers(self) -> set[str]:
        if self._speakers is None:
            self._speakers = {who for _, _, turns in self._sessions() for who, _ in turns}
        return self._speakers

    def load(self, question: str) -> tuple[str, ...]:
        if self._router is None:
            return super().load(question)
        return self._router.load(question)

    def recall(self, question: str) -> str:
        if self._router is None:
            return super().recall(question)
        self.load(question)
        return self.last_limbo.render()

    @property
    def last_limbo(self):
        """The Limbo that answered the last question (the second index's after an escalation)."""
        return self._active or self.system.limbo

    def last_route(self) -> dict[str, Any] | None:
        """What the router did for the last question: preset, reason, rejected presets, escalation."""
        r = self._router.last if self._router is not None else None
        return None if r is None else r.as_dict()

    def close(self) -> None:
        if self._second is not None:
            self._second.close()
        super().close()

    # --------------------------------------------------------------- reindex
    def reindex(self, new_path: str | None, **overrides: Any) -> AIOMemory:
        """Build a new memory from the original sessions with other settings (usually
        index-time ones). The current file is not touched. `new_path` must not exist."""
        s = {**self._s, **_validate(overrides)}
        if new_path is not None and _file_has_content(new_path):
            raise SettingError(f"reindex: {new_path} already exists; give a new file name")
        if self.path is not None and new_path is not None and Path(new_path).resolve() == Path(self.path).resolve():
            raise SettingError("reindex: the new file must differ from the current one")
        check_combination(s)
        new = AIOMemory.open(new_path, window=self.window, config=s)
        for sid, date, turns in self._sessions():
            new.add_session(date, turns, sid=sid)
        return new


# ------------------------------------------------------------------- CLI
def render_toml(preset: str = "potion") -> str:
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


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m archive.vb3_aio", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("init", help="write the default settings file (commented, Turkish)")
    a.add_argument("path", nargs="?", default="vb3_aio.toml")
    a.add_argument("--preset", choices=list(PRESETS), default="potion")
    a.add_argument("--force", action="store_true", help="overwrite an existing file")
    sub.add_parser("presets", help="list the ready-made settings: name, purpose, window")
    b = sub.add_parser("show", help="print the effective settings")
    b.add_argument("--config", help="preset name or .toml file")
    b.add_argument("--db", help="memory file: show the index-time settings saved in it")
    b.add_argument("--set", dest="sets", action="append", default=[], metavar="name=value")
    c = sub.add_parser("reindex", help="build a new memory file with other settings")
    c.add_argument("old")
    c.add_argument("new")
    c.add_argument("--config", help="preset name or .toml file (instead of the old file's settings)")
    c.add_argument("--set", dest="sets", action="append", default=[], metavar="name=value")
    c.add_argument("--window", type=int, default=8192)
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
                print(f"{name}\n  amaç:    {i.get('amac', '')}\n  pencere: {i.get('pencere', '')}")
            print("\npotion, gemma, locomo ve küçük model ayarları arasında geçmek reindex ister.")
        elif args.cmd == "show":
            s, _ = resolve(args.config, over)
            if args.db:
                saved = read_index_meta(args.db)
                if saved is None:
                    raise SettingError(f"{args.db} has no saved AIO settings")
                s.update(saved)
            width = max(map(len, s))
            for k, v in s.items():
                print(f"{k:{width}s} = {v!r:12}  [{SWITCHES[k].when}]")
        else:
            old = AIOMemory.open(args.old, window=args.window)
            if args.config:  # settings from the file/preset replace "same as the old file"
                over = {**_layer(args.config), **_validate(over)}
            new = old.reindex(args.new, **over)
            n = len(new._sessions())
            old.close()
            new.close()
            print(f"reindexed {n} sessions: {args.old} -> {args.new} (old file unchanged)")
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
