"""Autopreset (off by default): pick the settings preset per question, within what the machine allows.

    mem = Archive.open("brain.sqlite3", config="compact", autopreset="rules")
    mem.recall("When did Ada adopt the cat?")      # the router chose a preset for this question
    mem.last_route()                                # which one, why, what was rejected

    python -m archive.autopreset status            # resources, cost of every preset, what is allowed
    python -m archive.autopreset calibrate         # measure RAM and time of the presets on this machine
    python -m archive.autopreset explain "When did Ada adopt the cat?"

Modes (setting `autopreset`): "off" (default; nothing here runs), "rules" (a preset per question
from simple rules).

Selection order (identical in code, `explain` and the documentation):
  1. presets in autopreset_ban are removed; if autopreset_allow is not empty only those stay;
  2. presets whose model files are not on the machine are removed (nothing is downloaded);
  3. presets that exceed max_ram_mb, max_latency_ms or the free RAM are removed (resources.py);
  4. presets that do not fit the memory's index (embedder, context_index, split_long_turns:
     these are written into the file and cannot change per question) are removed, and so are
     settings combinations that are refused;
  5. among the rest the rules pick by window, temporal wording, inference wording and the number
     of speakers; if no rule fires or its presets are gone the memory's own preset is used if it
     is still allowed, else the cheapest allowed one. If nothing is left, AutopresetError.
A banned preset is never used: not by a rule, not as the fallback.

It works with users (every user view has its own router), threads and atomic writes. Switching is
instant: the router swaps the prepared search configuration of the chosen preset in for the
duration of one question and puts the memory's own back (also on errors). No index is rebuilt, no
model is reloaded (a reranker model is loaded once, on first use, and kept).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from typing import Any

from archive import aio2, datelang, resources as R
from archive import modelhome as mh
from archive.vb3_aio import (
    DEFAULTS,
    INDEX_KEYS,
    FILE_PRESETS,
    PRESETS,
    SWITCHES,
    SettingError,
    build_config,
    check_combination,
    compact_config,
)

class AutopresetError(SettingError):
    """No preset is allowed (bans, missing models, limits) or the setting is unusable."""


# ----------------------------------------------------------------- the question
# Question wording is matched in English. In another language only the date words count (from
# archive/datelang.py); without them no rule about wording fires and the neutral choice is made.
TEMPORAL = re.compile(
    r"\b(when|what\s+(?:day|date|time|year|month)|how\s+long|how\s+many\s+(?:days|weeks|months|years)|"
    r"before|after|earlier|later|ago|yesterday|tomorrow|since|until|during|first\s+time|last\s+time|"
    r"(?:last|next|this)\s+(?:week|month|year|weekend|summer|winter|spring|autumn|fall)|"
    r"(?:on|in|by)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|"
    r"april|may|june|july|august|september|october|november|december)|(?:19|20)\d\d)\b", re.I)
INFERENCE = re.compile(
    r"\b(would|might|likely|probably|could|should|infer|suggest|consider|interested\s+in|enjoy|"
    r"why\s+(?:did|does|do|is|would)|what\s+(?:kind|type)\s+of\s+(?:person|personality)|"
    r"(?:is|are)\s+\w+\s+(?:more|likely))\b", re.I)


@dataclass(frozen=True)
class Features:
    window: int
    temporal: bool
    inference: bool
    speakers: int | None  # distinct speakers in the memory (None: not known)
    roles: bool  # the speakers are exactly user/assistant

    def words(self) -> str:
        bits = [f"window {self.window}"]
        bits += ["time word present"] if self.temporal else []
        bits += ["inference word present"] if self.inference else []
        if self.speakers is not None:
            bits.append("roles: user/assistant" if self.roles else f"{self.speakers} speakers")
        return ", ".join(bits)


def features(question: str, window: int, speakers: set[str] | None) -> Features:
    low = {s.lower() for s in speakers} if speakers is not None else None
    return Features(
        window=window,
        temporal=bool(TEMPORAL.search(question)) or datelang.mentions(question),
        inference=bool(INFERENCE.search(question)),
        speakers=None if speakers is None else len(speakers),
        roles=bool(low) and low <= {"user", "assistant"},
    )


# ------------------------------------------------------------------- the rules
@dataclass(frozen=True)
class Rule:
    name: str
    when: Any  # Features -> bool
    prefer: tuple[str, ...]  # presets in order; the first allowed one wins
    text: str  # reason shown to the user (English)
    keep_own: Any = None  # Candidate -> bool: the memory's own preset already does what the rule wants


def _long(f: Features) -> bool:
    return f.window >= 16384


RULES: tuple[Rule, ...] = (
    Rule("time-large", lambda f: f.temporal and _long(f), ("temporal", "compact"),
         "time word and large window"),
    Rule("time", lambda f: f.temporal, ("compact", "max_recall"),
         "time word present: resolve relative dates",
         lambda c: bool(c.settings["resolve_dates"] or c.settings["compact_pack"])),
    Rule("large-window", _long, ("max_recall_16k",),
         "16k window: speaker priority off preset"),
    Rule("inference", lambda f: f.inference, ("inference",), "inference word present"),
    Rule("group", lambda f: f.speakers is not None and f.speakers > 2, ("group_chat",),
         "more than two speakers"),
)


# ------------------------------------------------------------ the candidates
@dataclass
class Candidate:
    name: str
    settings: dict[str, Any]
    need: R.Need
    config: Any = None  # prepared LimboConfig, compact config, store options (filled on first use)
    compact: Any = None
    level: str = "off"


@dataclass
class Limits:
    max_ram_mb: float = 0.0  # 0 = no manual limit
    max_latency_ms: float = 0.0
    allow: tuple[str, ...] = ()
    ban: tuple[str, ...] = ()


OWN = "(own settings)"  # the memory's own settings when they are no preset (e.g. a TOML file)


def names(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in str(text).replace(";", ",").split(",") if x.strip())


def preset_settings(name: str, pinned: dict[str, Any]) -> dict[str, Any]:
    """Settings of preset `name` for a memory: defaults, the preset, then the values the user
    gave (open overrides and set(...)), which always win. Index-time values are the memory's own
    and are compared with the preset's, so they are not taken from `pinned`."""
    return {**DEFAULTS, **PRESETS[name],
            **{k: v for k, v in pinned.items() if SWITCHES[k].when != "reindex" or k in ("gemma_bits", "vector_size")}}


def _present(model: str) -> bool:
    return R._present(model)


def evaluate(index: dict[str, Any], pinned: dict[str, Any], limits: Limits, res: R.Resources, *,
             loaded_embedder: str | None = None, calibration: dict | None = None,
             probe_models: bool = True, own: dict[str, Any] | None = None) -> tuple[dict[str, Candidate], dict[str, str]]:
    """The selection order, steps 1-4. Returns (allowed candidates, {rejected name: reason})."""
    allowed: dict[str, Candidate] = {}
    rejected: dict[str, str] = {}
    budget = res.ram_budget_mb()
    for name in [*(n for n in PRESETS if n not in FILE_PRESETS), *([OWN] if own is not None else [])]:
        if name in limits.ban:
            rejected[name] = "banned (autopreset_ban)"
            continue
        if limits.allow and name not in limits.allow:
            rejected[name] = "not in the allow list (autopreset_allow)"
            continue
        s = dict(own) if name == OWN else preset_settings(name, pinned)
        if "gemma_bits" in index:  # the memory's precision: it decides which model files are needed
            s["gemma_bits"] = index["gemma_bits"]
        if "vector_size" in index:
            s["vector_size"] = index["vector_size"]
        level = aio2.level_of(s)
        level = "off" if level == "custom" else level
        dates = bool(s["resolve_dates"] or s["compact_pack"])  # the compact pack resolves dates always
        profile = R.profile(s["embedder"], s["gemma_bits"])
        need = R.need_for(profile, level, dates=dates, calibration=calibration)
        if probe_models:
            miss = [m for m in R.model_names(s["embedder"], level, bits=s["gemma_bits"]) if not _present(m)]
            if miss:
                rejected[name] = f"model missing: {', '.join(miss)} (to download: {mh.download_hint(miss[0])})"
                continue
        # an embedder that is already loaded costs nothing more; a reranker adds its increment
        extra = need.ram_mb
        if loaded_embedder == s["embedder"]:
            extra = max(0.0, need.ram_mb - R.need_for(profile, "off", calibration=calibration).ram_mb)
        tag = f" [{need.source}]"
        if limits.max_ram_mb and need.ram_mb > limits.max_ram_mb:
            rejected[name] = f"RAM limit: need {need.ram_mb:.0f} MB > max_ram_mb {limits.max_ram_mb:.0f}{tag}"
            continue
        if limits.max_latency_ms and need.latency_ms > limits.max_latency_ms:
            rejected[name] = f"time limit: {need.latency_ms:.0f} ms > max_latency_ms {limits.max_latency_ms:.0f}{tag}"
            continue
        if budget is not None and extra > budget:
            rejected[name] = f"not enough free RAM: need {extra:.0f} MB > free {budget:.0f} MB{tag}"
            continue
        if budget is None and not limits.max_ram_mb and extra > R.UNKNOWN_RAM_OK_MB:
            rejected[name] = (f"RAM unknown: {extra:.0f} MB need could not be checked; it is checked if max_ram_mb is given{tag}")
            continue
        bad = [k for k in INDEX_KEYS if k in index and s[k] != index[k]]
        if bad:
            rejected[name] = "index mismatch: " + ", ".join(f"{k}={s[k]!r} (memory {index[k]!r})" for k in bad)
            continue
        s = {**s, **{k: index[k] for k in INDEX_KEYS if k in index}}
        try:
            check_combination(s, probe_reranker=False)
        except SettingError as exc:
            rejected[name] = f"invalid setting combination: {str(exc)[:90]}"
            continue
        allowed[name] = Candidate(name, s, need, level=level)
    return allowed, rejected


def choose(f: Features, allowed: dict[str, Candidate], own: str | None) -> tuple[str, str]:
    """Steps 5: (preset, reason). `own`: the preset the memory was opened with."""
    if not allowed:
        raise AutopresetError("no preset is usable (banned, missing model or limit); "
                              "`python -m archive.autopreset status` shows the reasons")
    for rule in RULES:
        if rule.when(f):
            if rule.keep_own and own in allowed and rule.keep_own(allowed[own]):
                return own, f"{rule.text}: the memory's own settings already do this (rule: {rule.name})"
            for p in rule.prefer:
                if p in allowed:
                    return p, f"{rule.text} (rule: {rule.name})"
    if own in allowed:
        return own, "no rule fired: the memory's own settings" + (" (not a preset, used as it is)" if own == OWN else "")
    cheapest = min(allowed.values(), key=lambda c: (c.need.latency_ms, c.need.ram_mb, c.name))
    return cheapest.name, "no rule, and the memory's own settings are not usable: cheapest allowed setting"


# Order for a NEW memory, strongest first.
AUTO_ORDER = ("gemma", "compact")


def pick_for_machine(s: dict[str, Any], pinned: dict[str, Any], path: str | None = None,
                     res: R.Resources | None = None) -> tuple[str, str, dict[str, str]]:
    """(preset, reason, rejected) for a new memory: the first of AUTO_ORDER that is not banned, has its
    model files here and fits the limits and the free RAM. Runs before any model is loaded."""
    from pathlib import Path

    keep = {k: v for k, v in pinned.items() if k not in INDEX_KEYS}
    if res is None:
        folder = None if path is None else Path(path).resolve().parent
        res = R.detect(folder if folder is not None and folder.is_dir() else None)
    allowed, rejected = evaluate({}, keep, Router.limits_of(s), res)
    for name in AUTO_ORDER + tuple(n for n in allowed if n not in AUTO_ORDER):
        if name in allowed:
            n = allowed[name].need
            return name, f"first setting that fits this machine and the limits ({n.ram_mb:.0f} MB, {n.latency_ms:.0f} ms, {n.source})", rejected
    raise AutopresetError("no suitable preset for a new memory: " + "; ".join(f"{k}: {v}" for k, v in rejected.items()))


@dataclass
class Route:
    preset: str
    reason: str
    rejected: dict[str, str]
    features: Features | None = None
    route_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"preset": self.preset, "reason": self.reason, "rejected": dict(self.rejected),
                "features": self.features.words() if self.features else "",
                "route_ms": round(self.route_ms, 3)}


# -------------------------------------------------------------------- router
class Router:
    """Attached to an AIOMemory by `autopreset` != "off" (archive/vb3_aio.py)."""

    def __init__(self, mem) -> None:
        self.mem = mem
        self.res = R.detect()
        self.allowed: dict[str, Candidate] = {}
        self.rejected: dict[str, str] = {}
        self.last: Route | None = None
        self.refresh()

    # ------------------------------------------------------ configuration
    @staticmethod
    def limits_of(s: dict[str, Any]) -> Limits:
        return Limits(float(s["max_ram_mb"]), float(s["max_latency_ms"]), names(s["autopreset_allow"]), names(s["autopreset_ban"]))

    @staticmethod
    def index_of(s: dict[str, Any]) -> dict[str, Any]:
        return {k: s[k] for k in (*INDEX_KEYS, "gemma_bits", "vector_size")}

    @staticmethod
    def compute(mem, s: dict[str, Any], pinned: dict[str, Any], res: R.Resources):
        """(allowed, rejected) for settings `s`; AutopresetError if no preset is allowed. Touches
        nothing."""
        lim = Router.limits_of(s)
        unknown = [n for n in lim.allow + lim.ban if n not in PRESETS]
        if unknown:
            raise AutopresetError(f"autopreset_allow/autopreset_ban: unknown preset(s) {unknown}; known: {', '.join(PRESETS)}")
        allowed, rejected = evaluate(Router.index_of(s), pinned, lim, res, loaded_embedder=s["embedder"],
                                     own=s if mem._base_name is None else None)
        if not allowed:
            raise AutopresetError("no preset is usable: " + "; ".join(f"{k}: {v}" for k, v in rejected.items()))
        return allowed, rejected

    @staticmethod
    def precheck(mem, s: dict[str, Any], pinned: dict[str, Any]) -> None:
        """Raise AutopresetError if the settings would leave no usable preset (used by set())."""
        if s["autopreset"] != "off":
            Router.compute(mem, s, pinned, mem._router.res if mem._router else R.detect())

    def refresh(self, res: R.Resources | None = None) -> None:
        """Recompute which presets are allowed (after set(...), calibration or new resources)."""
        self.res = res or self.res
        self.allowed, self.rejected = self.compute(
            self.mem, self.mem._s, self.mem._pinned, self.res)

    def _prepare(self, c: Candidate) -> Candidate:
        if c.config is None:
            c.config = build_config(c.settings)
            c.compact = compact_config(c.settings)
        return c

    # ------------------------------------------------------------ routing
    def route(self, question: str) -> tuple[Route, Candidate]:
        t0 = time.perf_counter()
        f = features(question, self.mem.window, self.mem.speakers())
        name, why = choose(f, self.allowed, self.mem._base_name or OWN)
        rt = Route(name, why, dict(self.rejected), f)
        rt.route_ms = (time.perf_counter() - t0) * 1000
        return rt, self._prepare(self.allowed[name])

    def load(self, question: str) -> tuple[str, ...]:
        mem = self.mem
        rt, cand = self.route(question)
        ids = self._run(mem, cand, question)
        self.last = rt
        return ids

    def _run(self, mem, cand: Candidate, question: str) -> tuple[str, ...]:
        """Run one question with the candidate's prepared settings; put the memory's own back."""
        lim = mem.system.limbo
        keep = (lim.config, lim.compact_cfg, lim.cross_encoder)
        try:
            lim.config, lim.compact_cfg = cand.config, cand.compact
            lim.cross_encoder = mem._cross_encoder_for(cand.settings) if cand.level != "off" else None
            mem.system.start_task(question)
            return lim.node_ids
        finally:
            lim.config, lim.compact_cfg, lim.cross_encoder = keep


# ---------------------------------------------------------------------- CLI
def _limits_from(args) -> Limits:
    return Limits(args.max_ram_mb or 0.0, args.max_latency_ms or 0.0, names(args.allow or ""), names(args.ban or ""))


def _index_for(args) -> dict[str, Any]:
    keys = (*INDEX_KEYS, "gemma_bits", "vector_size")
    if args.db:
        from archive.vb3_aio import old_file_error, read_index_meta, removed_parts

        meta = read_index_meta(args.db)
        if meta is None:
            raise SettingError(f"{args.db}: no saved AIO setting")
        if gone := removed_parts(meta):
            raise SettingError(old_file_error(args.db, gone, meta))
        return {k: {**DEFAULTS, "gemma_bits": 32, **meta}[k] for k in keys}
    base = {**DEFAULTS, **PRESETS.get(args.config or "", {}), **({"embedder": args.embedder} if args.embedder else {})}
    return {k: base[k] for k in keys}


def _add_common(p) -> None:
    p.add_argument("--db", help="memory file: index settings are read from the file")
    p.add_argument("--config", help="preset name (selects the memory's index; default gemma)")
    p.add_argument("--embedder", help="embedding model of the memory (gemma; hashing for tests only)")
    p.add_argument("--max-ram-mb", type=float)
    p.add_argument("--max-latency-ms", type=float)
    p.add_argument("--allow", help="comma-separated allowed presets")
    p.add_argument("--ban", help="comma-separated banned presets")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m archive.autopreset", description="Preset selection per question")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="resources, cost of each preset, the allowed ones")
    _add_common(st)
    ca = sub.add_parser("calibrate", help="measure RAM and time on this machine, save them")
    ca.add_argument("--only", nargs="*", help="only these profiles (e.g. gemma|off or an embedder name)")
    ex = sub.add_parser("explain", help="show which preset would be chosen for a question, and why")
    ex.add_argument("question")
    ex.add_argument("--window", type=int, default=8192)
    ex.add_argument("--speakers", type=int, help="number of speakers in the memory")
    ex.add_argument("--roles", action="store_true", help="speakers are user/assistant")
    _add_common(ex)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "calibrate":
            R.calibrate(only=args.only)
            return 0
        res = R.detect()
        lim = _limits_from(args)
        index = _index_for(args)
        allowed, rejected = evaluate(index, {}, lim, res)
        if args.cmd == "status":
            _status(res, index, lim, allowed, rejected)
        else:
            sp = {"user", "assistant"} if args.roles else ({f"k{i}" for i in range(args.speakers)} if args.speakers else None)
            f = features(args.question, args.window, sp)
            print(f"Question features: {f.words()}")
            try:
                name, why = choose(f, allowed, args.config or None)
            except AutopresetError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            print(f"Chosen: {name}\nWhy:    {why}")
            print("Eliminated:")
            for k, v in rejected.items():
                print(f"  {k}: {v}")
    except SettingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _status(res, index, lim, allowed, rejected) -> None:
    print(f"Machine: {res.machine}")
    f = lambda v, u="MB": "unknown" if v is None else f"{v:,.0f} {u}".replace(",", ".")  # noqa: E731
    print(f"RAM total {f(res.total_mb)}, free {f(res.available_mb)}; cores {res.cores}; free disk {f(res.disk_free_mb)}")
    for n in res.notes:
        print(f"  note: {n}")
    cal = R.calibration_path()
    print(f"Calibration: {cal} ({'present' if cal.is_file() else 'missing: python -m archive.autopreset calibrate'})")
    print(f"Memory index: {index}")
    print(f"Limits: max_ram_mb={lim.max_ram_mb or '-'} max_latency_ms={lim.max_latency_ms or '-'} "
          f"allow={list(lim.allow) or 'all'} ban={list(lim.ban) or '-'}")
    print(f"\n{'preset':16s} {'RAM MB':>8s} {'ms/question':>8s}  source")
    for name in (n for n in PRESETS if n not in FILE_PRESETS):
        s = {**DEFAULTS, **PRESETS[name]}
        lv = aio2.level_of(s)
        n = R.need_for(R.profile(s["embedder"], s["gemma_bits"]), "off" if lv == "custom" else lv, dates=bool(s["resolve_dates"] or s["compact_pack"]))
        ok = "allowed" if name in allowed else f"eliminated: {rejected.get(name, '?')}"
        print(f"{name:16s} {n.ram_mb:8.0f} {n.latency_ms:8.1f}  {n.source:22s} {ok}")


if __name__ == "__main__":
    raise SystemExit(main())
