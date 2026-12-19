"""vB3.AIO.autopreset (experimental, off by default): pick the settings preset per question, within what the machine allows.

    mem = AIOMemory.open("brain.sqlite3", config="compact", autopreset="rules")
    mem.recall("When did Ada adopt the cat?")      # the router chose a preset for this question
    mem.last_route()                                # which one, why, what was rejected, escalated?

    python -m archive.autopreset status            # resources, cost of every preset, what is allowed
    python -m archive.autopreset calibrate         # measure RAM and time of the presets on this machine
    python -m archive.autopreset explain "When did Ada adopt the cat?"

Modes (setting `autopreset`): "off" (default; nothing here runs, results are those of vB3.AIO.2),
"rules" (a preset per question from simple rules), "cascade" (rules, and when the fast search is
unsure the question is answered with a second, stronger embedder stored beside the first one;
experimental).

Selection order (identical in code, `explain` and the documentation):
  1. presets in autopreset_ban are removed; if autopreset_allow is not empty only those stay;
  2. presets whose model files are not on the machine are removed (nothing is downloaded);
  3. presets that exceed max_ram_mb, max_latency_ms or the free RAM are removed (resources.py);
  4. presets that do not fit the memory's index (embedder, context_index, split_long_turns:
     these are written into the file and cannot change per question) are removed, and so are
     settings combinations that are refused (e.g. reranker together with learned_ranker);
  5. among the rest the rules pick by window, temporal wording, inference wording and the number
     of speakers; if no rule fires or its presets are gone the memory's own preset is used if it
     is still allowed, else the cheapest allowed one. If nothing is left, AutopresetError.
A banned preset is never used: not by a rule, not as the fallback, not by the cascade.

vB4.1: it works with users (every user view has its own router), threads, atomic writes and the
second index. The preset "vb2" belongs to its own index (base="vB2"): it is never chosen for a vB3
memory, and base="vB2" refuses autopreset.

Switching is instant: the router swaps the prepared search configuration of the chosen preset in
for the duration of one question and puts the memory's own back (also on errors). No index is
rebuilt, no model is reloaded (a reranker model is loaded once, on first use, and kept).
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from archive import aio2, resources as R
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
    store_options,
)

CASCADE_WINDOW = 20  # questions over which autopreset_max_heavy is counted
# Cascade thresholds (experimental).
STRONG_RATIO = 0.8  # a candidate is "strong" when its score is at least this share of the best
MARGIN_MAX = 0.05  # with strong candidates left out: unsure when the gap at the budget edge is below this
OVERLAP_MAX = 0.2  # unsure when vector and text search share less than this of their top-10 hits (0 or 1 of 10)
TOP_N = 10


class AutopresetError(SettingError):
    """No preset is allowed (bans, missing models, limits) or the setting is unusable."""


# ----------------------------------------------------------------- the question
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
        bits = [f"pencere {self.window}"]
        bits += ["zaman sözcüğü var"] if self.temporal else []
        bits += ["çıkarım sözcüğü var"] if self.inference else []
        if self.speakers is not None:
            bits.append("rol: user/assistant" if self.roles else f"{self.speakers} konuşmacı")
        return ", ".join(bits)


def features(question: str, window: int, speakers: set[str] | None) -> Features:
    low = {s.lower() for s in speakers} if speakers is not None else None
    return Features(
        window=window,
        temporal=bool(TEMPORAL.search(question)),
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
    text: str  # reason shown to the user (Turkish)
    keep_own: Any = None  # Candidate -> bool: the memory's own preset already does what the rule wants


def _long(f: Features) -> bool:
    return f.window >= 16384


RULES: tuple[Rule, ...] = (
    Rule("zaman", lambda f: f.temporal and _long(f), ("temporal", "compact", "potion"),
         "zaman sözcüğü ve büyük pencere"),
    Rule("zaman-tarih", lambda f: f.temporal, ("compact", "potion", "max_recall"),
         "zaman sözcüğü var: göreli tarihler çözülsün",
         lambda c: bool(c.settings["resolve_dates"] or c.settings["compact_pack"])),
    Rule("büyük-pencere", _long, ("max_recall_16k",),
         "16k pencere: BM25 ve konuşmacı önceliği kapalı hazır ayar"),
    Rule("rol", lambda f: f.roles, ("assistant_chat",), "konuşmacılar user/assistant"),
    Rule("çıkarım", lambda f: f.inference, ("inference",), "çıkarım sözcüğü var"),
    Rule("grup", lambda f: f.speakers is not None and f.speakers > 2, ("group_chat",),
         "ikiden çok konuşmacı"),
)


# ------------------------------------------------------------ the candidates
@dataclass
class Candidate:
    name: str
    settings: dict[str, Any]
    need: R.Need
    config: Any = None  # prepared LimboConfig, compact config, store options (filled on first use)
    compact: Any = None
    store_opts: dict | None = None
    level: str = "off"


@dataclass
class Limits:
    max_ram_mb: float = 0.0  # 0 = no manual limit
    max_latency_ms: float = 0.0
    allow: tuple[str, ...] = ()
    ban: tuple[str, ...] = ()


OWN = "(kendi ayarı)"  # the memory's own settings when they are no preset (e.g. a TOML file)


def names(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in str(text).replace(";", ",").split(",") if x.strip())


def preset_settings(name: str, pinned: dict[str, Any]) -> dict[str, Any]:
    """Settings of preset `name` for a memory: defaults, the preset, then the values the user
    gave (open overrides and set(...)), which always win. Index-time values are the memory's own
    and are compared with the preset's, so they are not taken from `pinned`."""
    return {**DEFAULTS, **PRESETS[name], **{k: v for k, v in pinned.items() if SWITCHES[k].when != "reindex"}}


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
            rejected[name] = "yasaklı (autopreset_ban)"
            continue
        if limits.allow and name not in limits.allow:
            rejected[name] = "izin listesinde değil (autopreset_allow)"
            continue
        s = dict(own) if name == OWN else preset_settings(name, pinned)
        level = aio2.level_of(s)
        level = "off" if level == "custom" else level
        dates = bool(s["resolve_dates"] or s["compact_pack"])  # the compact pack resolves dates always
        need = R.need_for(s["embedder"], level, dates=dates, calibration=calibration)
        if probe_models:
            miss = [m for m in R.model_names(s["embedder"], level) if not _present(m)]
            if miss:
                rejected[name] = f"model yok: {', '.join(miss)} (indirmek için: python -m archive.models download {miss[0]})"
                continue
        # an embedder that is already loaded costs nothing more; a reranker adds its increment
        extra = need.ram_mb
        if loaded_embedder == s["embedder"]:
            extra = max(0.0, need.ram_mb - R.need_for(s["embedder"], "off", calibration=calibration).ram_mb)
        tag = f" [{need.source}]"
        if limits.max_ram_mb and need.ram_mb > limits.max_ram_mb:
            rejected[name] = f"RAM sınırı: ihtiyaç {need.ram_mb:.0f} MB > max_ram_mb {limits.max_ram_mb:.0f}{tag}"
            continue
        if limits.max_latency_ms and need.latency_ms > limits.max_latency_ms:
            rejected[name] = f"süre sınırı: {need.latency_ms:.0f} ms > max_latency_ms {limits.max_latency_ms:.0f}{tag}"
            continue
        if budget is not None and extra > budget:
            rejected[name] = f"boş RAM yetmiyor: ihtiyaç {extra:.0f} MB > boş {budget:.0f} MB{tag}"
            continue
        if budget is None and not limits.max_ram_mb and extra > R.UNKNOWN_RAM_OK_MB:
            rejected[name] = (f"RAM bilinmiyor: {extra:.0f} MB ihtiyaç denetlenemedi; max_ram_mb verilirse denetlenir{tag}")
            continue
        bad = [k for k in INDEX_KEYS if k in index and s[k] != index[k]]
        if bad:
            rejected[name] = "indeks uyuşmuyor: " + ", ".join(f"{k}={s[k]!r} (hafıza {index[k]!r})" for k in bad)
            continue
        s = {**s, **{k: index[k] for k in INDEX_KEYS if k in index}}
        try:
            check_combination(s, probe_reranker=False)
        except SettingError as exc:
            rejected[name] = f"geçersiz ayar birleşimi: {str(exc)[:90]}"
            continue
        allowed[name] = Candidate(name, s, need, level=level)
    return allowed, rejected


def choose(f: Features, allowed: dict[str, Candidate], own: str | None) -> tuple[str, str]:
    """Steps 5: (preset, reason). `own`: the preset the memory was opened with."""
    if not allowed:
        raise AutopresetError("hiçbir hazır ayar kullanılamıyor (yasak, eksik model veya sınır); "
                              "`python -m archive.autopreset status` nedenleri gösterir")
    for rule in RULES:
        if rule.when(f):
            if rule.keep_own and own in allowed and rule.keep_own(allowed[own]):
                return own, f"{rule.text}: hafızanın kendi ayarı bunu zaten yapıyor (kural: {rule.name})"
            for p in rule.prefer:
                if p in allowed:
                    return p, f"{rule.text} (kural: {rule.name})"
    if own in allowed:
        return own, "hiçbir kural işlemedi: hafızanın kendi ayarı" + (" (hazır ayar değil, olduğu gibi kullanıldı)" if own == OWN else "")
    cheapest = min(allowed.values(), key=lambda c: (c.need.latency_ms, c.need.ram_mb, c.name))
    return cheapest.name, "kural yok ve hafızanın kendi ayarı kullanılamıyor: en ucuz izinli ayar"


# Order for a NEW memory, strongest first. "medium" is not validated yet, so it comes after the other
# small models.
AUTO_ORDER = ("gemma", "compact", "fast", "small", "micro", "medium", "nano")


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
            return name, f"bu makineye ve sınırlara uyan ilk ayar ({n.ram_mb:.0f} MB, {n.latency_ms:.0f} ms, {n.source})", rejected
    raise AutopresetError("yeni hafıza için uygun hazır ayar yok: " + "; ".join(f"{k}: {v}" for k, v in rejected.items()))


# --------------------------------------------------------------- cascade signals
def signals(limbo, packed: set[str]) -> dict[str, Any]:
    """Uncertainty signals of the search that just ran (cheap; no extra search):
    margin  gap between the lowest packed and the best left-out scored candidate / best score
    overlap share of the top vector hits that are also top text hits (None without text search)
    strong_fit  every candidate scoring at least STRONG_RATIO of the best was packed"""
    sc = limbo._last_sc
    tot = {n: limbo._total(sc, n) for n in sc.act}
    if not tot:
        return {"margin": None, "overlap": None, "strong_fit": True, "strong": 0, "top_miss": 0}
    best = max(tot.values()) or 1.0
    out = sorted((n for n in tot), key=lambda n: (-tot[n], n))
    left = [n for n in out if n not in packed]
    inside = [n for n in out if n in packed]
    margin = None
    if left and inside:
        margin = (tot[inside[-1]] - tot[left[0]]) / best
    strong = [n for n in out if tot[n] >= STRONG_RATIO * tot[out[0]]]
    fit = all(n in packed for n in strong)
    top_miss = sum(1 for n in out[:TOP_N] if n not in packed)
    overlap = None
    if sc.txt and sc.sim:
        v = {n for n, _ in sorted(sc.sim.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]}
        t = {n for n, _ in sorted(sc.txt.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_N]}
        overlap = len(v & t) / TOP_N
    return {"margin": margin, "overlap": overlap, "strong_fit": fit, "strong": len(strong), "top_miss": top_miss}


def unsure(sig: dict[str, Any]) -> tuple[bool, str]:
    """The cascade decision from the signals. Unsure when the vector and the text search barely
    share top hits (overlap < OVERLAP_MAX), or when strong candidates did not all fit and the
    gap at the budget edge is small."""
    why = []
    if sig["overlap"] is not None and sig["overlap"] < OVERLAP_MAX:
        why.append(f"vektör ve metin araması az örtüşüyor ({sig['overlap']:.1f} < {OVERLAP_MAX})")
    if not sig["strong_fit"] and sig["margin"] is not None and sig["margin"] < MARGIN_MAX:
        why.append(f"güçlü adaylar sığmadı ve bütçe sınırında fark küçük ({sig['margin']:.3f} < {MARGIN_MAX})")
    if why:
        return True, "; ".join(why)
    return False, ("arama sonuçları örtüşüyor" if sig["overlap"] is not None else "metin araması kapalı") + (
        "; güçlü adayların hepsi sığdı" if sig["strong_fit"] else "")


@dataclass
class Route:
    preset: str
    reason: str
    rejected: dict[str, str]
    features: Features | None = None
    escalated: bool = False
    escalation: str = ""
    signals: dict[str, Any] = field(default_factory=dict)
    route_ms: float = 0.0
    second_preset: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"preset": self.preset, "neden": self.reason, "elenenler": dict(self.rejected),
                "yükseltildi": self.escalated, "yükseltme": self.escalation, "sinyaller": dict(self.signals),
                "özellikler": self.features.words() if self.features else "", "yönlendirme_ms": round(self.route_ms, 3),
                "ikinci_preset": self.second_preset}


# -------------------------------------------------------------------- router
class Router:
    """Attached to an AIOMemory by `autopreset` != "off" (archive/vb3_aio.py)."""

    def __init__(self, mem) -> None:
        self.mem = mem
        self.res = R.detect()
        self.allowed: dict[str, Candidate] = {}
        self.rejected: dict[str, str] = {}
        self.last: Route | None = None
        self.window: deque[bool] = deque(maxlen=CASCADE_WINDOW)
        self.refresh()

    # ------------------------------------------------------ configuration
    @property
    def mode(self) -> str:
        return self.mem._s["autopreset"]

    @staticmethod
    def limits_of(s: dict[str, Any]) -> Limits:
        return Limits(float(s["max_ram_mb"]), float(s["max_latency_ms"]), names(s["autopreset_allow"]), names(s["autopreset_ban"]))

    @staticmethod
    def index_of(s: dict[str, Any]) -> dict[str, Any]:
        return {k: s[k] for k in INDEX_KEYS}

    @staticmethod
    def compute(mem, s: dict[str, Any], pinned: dict[str, Any], res: R.Resources):
        """(allowed, rejected, second allowed, second rejected) for settings `s`; AutopresetError
        if no preset is allowed. Touches nothing."""
        lim = Router.limits_of(s)
        unknown = [n for n in lim.allow + lim.ban if n not in PRESETS]
        if unknown:
            raise AutopresetError(f"autopreset_allow/autopreset_ban: unknown preset(s) {unknown}; known: {', '.join(PRESETS)}")
        allowed, rejected = evaluate(Router.index_of(s), pinned, lim, res, loaded_embedder=s["embedder"],
                                     own=s if mem._base_name is None else None)
        if not allowed:
            raise AutopresetError("hiçbir hazır ayar kullanılamıyor: " + "; ".join(f"{k}: {v}" for k, v in rejected.items()))
        sec_ok: dict[str, Candidate] = {}
        sec_rej: dict[str, str] = {}
        sec = mem._second
        if sec is not None:
            sec_ok, sec_rej = evaluate(Router.index_of(sec._s), pinned, lim, res, loaded_embedder=sec._s["embedder"])
            # both models sit in one process: the hard RAM limit covers their sum
            if lim.max_ram_mb:
                mine = R.need_for(s["embedder"], "off").ram_mb
                for n, c in list(sec_ok.items()):
                    tot = mine + c.need.ram_mb - R.ESTIMATE_EMBED["hashing"][0]
                    if tot > lim.max_ram_mb:
                        sec_rej[n] = f"RAM sınırı: iki indeks birlikte ~{tot:.0f} MB > max_ram_mb {lim.max_ram_mb:.0f} [bileşik]"
                        del sec_ok[n]
        return allowed, rejected, sec_ok, sec_rej

    @staticmethod
    def precheck(mem, s: dict[str, Any], pinned: dict[str, Any]) -> None:
        """Raise AutopresetError if the settings would leave no usable preset (used by set())."""
        if s["autopreset"] != "off":
            Router.compute(mem, s, pinned, mem._router.res if mem._router else R.detect())

    def refresh(self, res: R.Resources | None = None) -> None:
        """Recompute which presets are allowed (after set(...), calibration or new resources)."""
        self.res = res or self.res
        self.allowed, self.rejected, self.second_allowed, self.second_rejected = self.compute(
            self.mem, self.mem._s, self.mem._pinned, self.res)

    def _prepare(self, c: Candidate) -> Candidate:
        if c.config is None:
            c.config = build_config(c.settings)
            c.compact = compact_config(c.settings)
            c.store_opts = store_options(c.settings)
        return c

    # ------------------------------------------------------------ routing
    def route(self, question: str) -> tuple[Route, Candidate]:
        t0 = time.perf_counter()
        f = features(question, self.mem.window, self.mem.speakers())
        name, why = choose(f, self.allowed, self.mem._base_name or OWN)
        rt = Route(name, why, dict(self.rejected), f)
        rt.route_ms = (time.perf_counter() - t0) * 1000
        return rt, self._prepare(self.allowed[name])

    def heavy_allowed(self) -> bool:
        """autopreset_max_heavy over the last CASCADE_WINDOW questions."""
        cap = float(self.mem._s["autopreset_max_heavy"])
        return (sum(self.window) + 1) <= cap * (len(self.window) + 1)

    def load(self, question: str) -> tuple[str, ...]:
        mem = self.mem
        rt, cand = self.route(question)
        ids = self._run(mem, cand, question)
        mem._active = mem.system.limbo
        if self.mode == "cascade":
            ids = self._cascade(question, rt, ids)
        else:
            self.window.append(False)
        if self.mode == "cascade" and mem._second is None:
            rt.escalation = "ikinci indeks yok (second_embedder kapalı): yalnız kurallar çalıştı"
        self.last = rt
        return ids

    def _run(self, mem, cand: Candidate, question: str, system=None) -> tuple[str, ...]:
        """Run one question with the candidate's prepared settings; put the memory's own back."""
        system = system or mem.system
        lim, store = system.limbo, system.store
        keep = (lim.config, lim.compact_cfg, lim.cross_encoder, store.text_rank, store.bm25_k1, store.bm25_b)
        try:
            lim.config, lim.compact_cfg = cand.config, cand.compact
            lim.cross_encoder = mem._cross_encoder_for(cand.settings) if cand.level != "off" else None
            o = cand.store_opts
            store.text_rank = o["text_rank"]
            store.bm25_k1 = o.get("bm25_k1", keep[4])
            store.bm25_b = o.get("bm25_b", keep[5])
            system.start_task(question)
            return lim.node_ids
        finally:
            lim.config, lim.compact_cfg, lim.cross_encoder = keep[0], keep[1], keep[2]
            store.text_rank, store.bm25_k1, store.bm25_b = keep[3:]

    def _cascade(self, question: str, rt: Route, ids: tuple[str, ...]) -> tuple[str, ...]:
        mem, sec = self.mem, self.mem._second
        if sec is None:
            self.window.append(False)
            return ids
        sig = signals(mem.system.limbo, set(ids))
        rt.signals = sig
        bad, why = unsure(sig)
        go = False
        if not bad:
            rt.escalation = f"yükseltilmedi: {why}"
        elif not self.second_allowed:
            rt.escalation = "yükseltilmedi: ikinci (ağır) ayar kullanılamıyor: " + "; ".join(
                f"{k}: {v}" for k, v in self.second_rejected.items())
        elif not self.heavy_allowed():
            rt.escalation = f"yükseltilmedi: ağır ayar payı doldu (autopreset_max_heavy={mem._s['autopreset_max_heavy']})"
        else:
            go = True
        self.window.append(go)
        if not go:
            return ids
        f = rt.features
        name, why2 = choose(f, self.second_allowed, None)
        cand = self._prepare(self.second_allowed[name])
        ids2 = self._run(mem, cand, question, system=sec.system)
        mem._active = sec.system.limbo
        rt.escalated, rt.second_preset = True, name
        rt.escalation = f"ağır ayara geçildi ({name}): {why}"
        return ids2


# ---------------------------------------------------------------------- CLI
def _limits_from(args) -> Limits:
    return Limits(args.max_ram_mb or 0.0, args.max_latency_ms or 0.0, names(args.allow or ""), names(args.ban or ""))


def _index_for(args) -> dict[str, Any]:
    if args.db:
        from archive.vb3_aio import read_index_meta

        meta = read_index_meta(args.db)
        if meta is None:
            raise SettingError(f"{args.db}: kayıtlı AIO ayarı yok")
        return {k: meta.get(k, DEFAULTS[k]) for k in INDEX_KEYS if k != "second_embedder"}
    base = {**DEFAULTS, **PRESETS.get(args.config or "", {}), **({"embedder": args.embedder} if args.embedder else {})}
    return {k: base[k] for k in INDEX_KEYS if k != "second_embedder"}


def _add_common(p) -> None:
    p.add_argument("--db", help="hafıza dosyası: indeks ayarları dosyadan okunur")
    p.add_argument("--config", help="hazır ayar adı (hafızanın indeksini seçer; varsayılan potion)")
    p.add_argument("--embedder", help="hafızanın gömme modeli (potion, gemma, potion-2m, hashing ...)")
    p.add_argument("--max-ram-mb", type=float)
    p.add_argument("--max-latency-ms", type=float)
    p.add_argument("--allow", help="virgülle ayrılmış izinli hazır ayarlar")
    p.add_argument("--ban", help="virgülle ayrılmış yasaklı hazır ayarlar")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m archive.autopreset", description="Soruya göre hazır ayar seçimi")
    sub = ap.add_subparsers(dest="cmd", required=True)
    st = sub.add_parser("status", help="kaynaklar, her hazır ayarın maliyeti, izinli olanlar")
    _add_common(st)
    ca = sub.add_parser("calibrate", help="bu makinede RAM ve süreyi ölç, kaydet")
    ca.add_argument("--only", nargs="*", help="yalnız bu profiller (ör. potion-2m|off ya da embedder adı)")
    ex = sub.add_parser("explain", help="bir soru için hangi hazır ayarın neden seçileceğini göster")
    ex.add_argument("question")
    ex.add_argument("--window", type=int, default=8192)
    ex.add_argument("--speakers", type=int, help="hafızadaki konuşmacı sayısı")
    ex.add_argument("--roles", action="store_true", help="konuşmacılar user/assistant")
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
            print(f"Soru özellikleri: {f.words()}")
            try:
                name, why = choose(f, allowed, args.config or None)
            except AutopresetError as exc:
                print(f"hata: {exc}", file=sys.stderr)
                return 2
            print(f"Seçilen: {name}\nNeden:   {why}")
            print("Elenenler:")
            for k, v in rejected.items():
                print(f"  {k}: {v}")
    except SettingError as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 2
    return 0


def _status(res, index, lim, allowed, rejected) -> None:
    print(f"Makine: {res.machine}")
    f = lambda v, u="MB": "bilinmiyor" if v is None else f"{v:,.0f} {u}".replace(",", ".")  # noqa: E731
    print(f"RAM toplam {f(res.total_mb)}, boş {f(res.available_mb)}; çekirdek {res.cores}; boş disk {f(res.disk_free_mb)}")
    for n in res.notes:
        print(f"  not: {n}")
    cal = R.calibration_path()
    print(f"Kalibrasyon: {cal} ({'var' if cal.is_file() else 'yok: python -m archive.autopreset calibrate'})")
    print(f"Hafıza indeksi: {index}")
    print(f"Sınırlar: max_ram_mb={lim.max_ram_mb or '-'} max_latency_ms={lim.max_latency_ms or '-'} "
          f"izin={list(lim.allow) or 'hepsi'} yasak={list(lim.ban) or '-'}")
    print(f"\n{'hazır ayar':16s} {'RAM MB':>8s} {'ms/soru':>8s}  kaynak")
    for name in (n for n in PRESETS if n not in FILE_PRESETS):
        s = {**DEFAULTS, **PRESETS[name]}
        lv = aio2.level_of(s)
        n = R.need_for(s["embedder"], "off" if lv == "custom" else lv, dates=bool(s["resolve_dates"] or s["compact_pack"]))
        ok = "izinli" if name in allowed else f"elendi: {rejected.get(name, '?')}"
        print(f"{name:16s} {n.ram_mb:8.0f} {n.latency_ms:8.1f}  {n.source:22s} {ok}")


if __name__ == "__main__":
    raise SystemExit(main())
