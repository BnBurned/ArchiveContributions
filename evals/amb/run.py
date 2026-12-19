"""Run AMB's CLI with Archive registered as the `archive` memory provider.

    OMB_ANSWER_LLM=nvidia OMB_ANSWER_MODEL=... OMB_JUDGE_LLM=nvidia OMB_JUDGE_MODEL=... \
    python -m evals.amb.run run --dataset locomo --split locomo10 --memory archive \
        --category conv-41

Same arguments as AMB's `amb` command (see evals/amb/README.md). Additions:
  * memory provider `archive` (evals/amb/provider.py)
  * LLMs `openrouter`, `nvidia` and `rewind`: AMB's OpenAI client pointed at that
    OpenAI-compatible endpoint with temperature 0, matching AMB's GeminiLLM
    (temperature=0.0). Select per role with OMB_ANSWER_LLM / OMB_JUDGE_LLM and
    the model ids in OMB_ANSWER_MODEL / OMB_JUDGE_MODEL. The leaderboard pair
    (google/gemini-3.1-pro-preview answers, google/gemini-2.5-flash-lite judges)
    is reachable through `openrouter`.
  * LLM `claude`: the Claude Agent SDK, authenticated by your `claude login` or
    ANTHROPIC_API_KEY (evals/amb/claude_llm.py), e.g. OMB_ANSWER_MODEL=claude-opus-5-5.
AMB's registry imports every provider eagerly; providers whose packages are not
installed (qdrant, sentence-transformers, mem0) get import stubs so a slim
install loads. Selecting one of those providers then fails, by design.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

_OPTIONAL = {
    "qdrant_client": ("QdrantClient", "models"),
    "sentence_transformers": ("SentenceTransformer",),
    "mem0": ("Memory",),
}


class _Missing:
    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str):  # annotations touch attributes at import time
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Missing(f"{self._name}.{attr}")

    def __call__(self, *a, **kw):
        raise ImportError(f"{self._name} is not installed in this environment")


def stub_optional() -> None:
    """Stub AMB's eagerly imported optional packages that are not installed."""
    for mod, names in _OPTIONAL.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            stub = types.ModuleType(mod)
            for n in names:
                setattr(stub, n, _Missing(f"{mod}.{n}"))
            sys.modules[mod] = stub


ENDPOINTS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "nvidia": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
    "rewind": ("https://api.rewind.ai/v1", "REWIND_API_KEY"),
}


# Endpoints whose models may ignore `response_format` on long prompts (Rewind's
# DeepSeek V4 Flash answers LoCoMo prompts in prose): the schema also goes into the
# prompt, the reply is parsed leniently, and malformed replies are retried.
LENIENT = {"rewind", "nvidia"}
# 500 counts too: NIM answers "Inference connection error" with a 500 under load
# (2026-12-16), and one such reply used to end a whole run.
_TRANSIENT = (
    "429", "rate", "500", "502", "503", "504", "timeout", "overloaded", "quota", "connection",
    "internal server error",
)  # fmt: skip

# Requests per minute the endpoint allows (NIM: 20). Enforced before each call, so
# threads queue instead of hitting 429s. NIM limits each model separately, so the
# throttle is per model: OMB_RPM is the default and OMB_RPM_MODELS="model=rpm,..."
# overrides it. With OMB_RPM_DIR set, the slots live in one small file per model,
# shared by every process on the machine (flock), so parallel runs share the quota
# instead of each taking it whole.
_RPM_LOCK = threading.Lock()
_NEXT_SLOT: dict[str, float] = {}


def _model_rpm(model: str, rpm: float) -> float:
    for item in os.environ.get("OMB_RPM_MODELS", "").split(","):
        name, _, value = item.rpartition("=")
        if name and name == model:
            return float(value)
    return rpm


def _slot_file(model: str) -> str | None:
    shared = os.environ.get("OMB_RPM_DIR")
    if not shared:
        return None
    import hashlib

    os.makedirs(shared, exist_ok=True)
    return os.path.join(shared, hashlib.sha1(model.encode()).hexdigest()[:16])


def _slots(model: str, rpm: float, update) -> tuple[float, float]:
    """Read and update (next_slot, interval, last_widened) for `model` under a lock,
    shared by every process when OMB_RPM_DIR is set. `update(state, floor)` returns the
    new state; the result is (next_slot, interval) as they were before it."""
    floor = 60.0 / _model_rpm(model, rpm)
    path = _slot_file(model)
    if path is None:
        with _RPM_LOCK:
            cur = _NEXT_SLOT.get(model) or (0.0, floor, 0.0)
            _NEXT_SLOT[model] = update(cur, floor)
        return cur[0], cur[1]
    import fcntl

    with _RPM_LOCK, open(path, "a+", encoding="ascii") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        try:
            vals = [float(x) for x in fh.read().split()]
            cur = (vals[0], max(vals[1], floor), vals[2] if len(vals) > 2 else 0.0)
        except (ValueError, IndexError):
            cur = (0.0, floor, 0.0)
        new = update(cur, floor)
        fh.seek(0)
        fh.truncate()
        fh.write(" ".join(repr(x) for x in new))
    return cur[0], cur[1]


def _throttle(rpm: float, model: str = "") -> None:
    """Wait for this model's next request slot. The spacing adapts: a 429 widens it by
    half (at most once per current interval, so a burst of in-flight failures counts
    once), each success narrows it by 10% down to the OMB_RPM floor. A run settles at
    whatever rate the endpoint really allows instead of burning retries."""
    now = time.time()
    nxt, _ = _slots(model, rpm, lambda c, f: (max(time.time(), c[0]) + c[1], c[1], c[2]))
    start = max(now, nxt)
    if start > now:
        time.sleep(start - now)


def _widen(c, f):
    now = time.time()
    if now - c[2] < c[1]:
        return c
    return (c[0], min(c[1] * 1.5, 60.0), now)


def _rate_feedback(rpm: float, model: str, limited: bool) -> None:
    # OMB_RPM_ADAPT=0 keeps the spacing fixed. Use it when the endpoint's 429s come from
    # its own load rather than from this client's rate (NIM, Dec 15: 429s even at one
    # request a minute), where slowing down only lowers throughput.
    if os.environ.get("OMB_RPM_ADAPT", "1") == "0":
        return
    if limited:
        _slots(model, rpm, _widen)
    else:
        _slots(model, rpm, lambda c, f: (c[0], max(f, c[1] * 0.9), c[2]))


# OMB_REPLY_CACHE=<sqlite file>: every valid parsed reply is stored under a hash of
# (model, reasoning settings, messages). A run killed mid-unit (AMB saves per unit)
# replays its earlier replies from disk on restart instead of calling the API again.
_CACHE_LOCK = threading.Lock()
_CACHE: list = []


def reply_key(model: str, extra: dict, messages: list) -> str:
    import hashlib

    blob = json.dumps([model, extra, messages], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _cache_db():
    path = os.environ.get("OMB_REPLY_CACHE")
    if not path:
        return None
    if not _CACHE:
        import sqlite3

        db = sqlite3.connect(path, check_same_thread=False)
        db.execute("CREATE TABLE IF NOT EXISTS reply (key TEXT PRIMARY KEY, data TEXT NOT NULL)")
        db.commit()
        _CACHE.append(db)
    return _CACHE[0]


def _cache_get(key: str) -> dict | None:
    with _CACHE_LOCK:
        db = _cache_db()
        row = db.execute("SELECT data FROM reply WHERE key = ?", (key,)).fetchone() if db else None
    return json.loads(row[0]) if row else None


def _cache_put(key: str, data: dict) -> None:
    with _CACHE_LOCK:
        db = _cache_db()
        if db:
            db.execute("INSERT OR REPLACE INTO reply VALUES (?, ?)", (key, json.dumps(data)))
            db.commit()


def lenient_generate(client, model: str, prompt: str, schema, attempts: int | None = None) -> dict:
    from evals.amb.claude_llm import parse_reply, schema_instruction

    rpm = float(os.environ.get("OMB_RPM", "20"))
    # OMB_REASONING_EFFORT="model=low,other/model=medium": per-model reasoning effort
    efforts = dict(
        item.split("=", 1) for item in os.environ.get("OMB_REASONING_EFFORT", "").split(",") if item
    )
    extra = {"reasoning_effort": efforts[model]} if model in efforts else {}

    body = {
        "type": "json_schema",
        "json_schema": {
            "name": "response",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": schema.properties,
                "required": schema.required,
                "additionalProperties": False,
            },
        },
    }
    messages = [{"role": "user", "content": prompt + schema_instruction(schema)}]
    key = reply_key(model, extra, messages)
    if (hit := _cache_get(key)) is not None:
        return hit
    delay, last = 5.0, None
    # OMB_ATTEMPTS (default 20): one question throttled through 8 tries used to end the
    # whole run under sustained NVIDIA 429s (2026-12-14); backoff is capped at 300 s.
    attempts = attempts or int(os.environ.get("OMB_ATTEMPTS", "20"))
    for attempt in range(attempts):
        _throttle(rpm, model)
        try:
            r = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=4096,
                response_format=body,
                extra_body=extra or None,
            )
            _rate_feedback(rpm, model, False)
            data = parse_reply(r.choices[0].message.content or "")
            if isinstance(data, dict) and all(k in data for k in schema.required):
                _cache_put(key, data)
                return data
            last = ValueError(f"reply does not match schema: {str(data)[:200]}")
            if log := os.environ.get("AMB_BAD_JSON_LOG"):
                with open(log, "a", encoding="utf-8") as f:
                    text = r.choices[0].message.content or ""
                    row = {"model": model, "finish": r.choices[0].finish_reason, "head": text[:300]}
                    f.write(json.dumps(row) + "\n")
        except Exception as e:  # classify below, re-raise the rest
            last = e
            if not any(t in str(e).lower() for t in _TRANSIENT):
                # keep the provider's reason: one unexplained 400 stopped a whole run
                if log := os.environ.get("AMB_ERROR_LOG"):
                    with open(log, "a", encoding="utf-8") as f:
                        resp = getattr(e, "response", None)
                        row = {
                            "model": model,
                            "error": str(e)[:2000],
                            "chars": len(prompt),
                            "body": (resp.text if resp is not None else "")[:2000],
                            "prompt_head": prompt[:300],
                            "prompt_tail": prompt[-600:],
                        }
                        f.write(json.dumps(row) + "\n")
                status = getattr(e, "status_code", None)
                if status == 400 and attempt < 2:  # NIM returns sporadic 400s under load
                    time.sleep(delay)
                    continue
                raise
            if "429" in str(e) or "rate" in str(e).lower():
                _rate_feedback(rpm, model, True)
            resp = getattr(e, "response", None)
            wait = resp.headers.get("retry-after") if resp is not None else None
            time.sleep(min(float(wait), 3600.0) if wait and wait.isdigit() else delay)
            delay = min(delay * 2, 300.0)
    raise RuntimeError(f"{model}: failed after {attempts} attempts: {last}")


DEFERRED = "DEFERRED"


class DeferredJudgeLLM:
    """OMB_JUDGE_LLM=defer: answer now, grade later (ADR-0018).

    Every verdict is `correct=False, reason="DEFERRED"`; `python -m evals.amb.rejudge`
    with REJUDGE_ONLY_DEFERRED=1 grades exactly those rows with the real judge. This
    lets answer runs use an answer model's whole rate limit while the judge, limited
    separately, catches up from the stored answers.
    """

    def __init__(self, model: str | None = None) -> None:
        self._model = model or "deferred"

    @property
    def model_id(self) -> str:
        return "defer:deferred"

    def generate(self, prompt, schema):
        return {"correct": False, "reason": DEFERRED}


def _compat_llm(name: str):
    from memory_bench.llm.openai import OpenAILLM

    base_url, key_var = ENDPOINTS[name]

    class _Temp0:
        def __init__(self, create) -> None:
            self._create = create

        def create(self, **kw):
            kw.setdefault("temperature", 0.0)
            return self._create(**kw)

    class CompatLLM(OpenAILLM):
        def __init__(self, model: str | None = None) -> None:
            from openai import OpenAI

            if not model:
                raise ValueError(f"{name}: set OMB_ANSWER_MODEL / OMB_JUDGE_MODEL to a model id")

            # a proxy may inject the real key; the client only needs a non-empty one
            # max_retries=0: every retry goes through lenient_generate's throttle; the
            # client's own retries would bypass it and turn each 429 into a burst
            self._client = OpenAI(
                base_url=base_url,
                api_key=os.environ.get(key_var, "injected"),
                max_retries=0 if name in LENIENT else 2,
            )
            self._client.chat.completions = _Temp0(self._client.chat.completions.create)
            self._model = model

        @property
        def model_id(self) -> str:
            efforts = os.environ.get("OMB_REASONING_EFFORT", "")
            effort = dict(i.split("=", 1) for i in efforts.split(",") if i).get(self._model)
            return f"{name}:{self._model}" + (f"@{effort}" if effort else "")

        if name in LENIENT:

            def generate(self, prompt, schema):
                return lenient_generate(self._client, self._model, prompt, schema)

    CompatLLM.__name__ = f"{name.capitalize()}LLM"
    return CompatLLM


class _WideExecutorPolicy(asyncio.DefaultEventLoopPolicy):
    """AMB runs every answer and judge call through asyncio.to_thread. The default
    executor has cpu + 4 threads (8 here); under NVIDIA rate limiting each answer call
    sleeps in retry backoff for minutes while holding a thread, and judge calls queued
    behind them for an hour (2026-12-13). Request pacing is set by `_throttle`, not by
    the thread count, so a wider pool changes scheduling only."""

    def new_event_loop(self):
        loop = super().new_event_loop()
        workers = int(os.environ.get("OMB_THREADS", "64"))
        loop.set_default_executor(ThreadPoolExecutor(workers, thread_name_prefix="amb"))
        return loop


def main() -> None:
    stub_optional()
    asyncio.set_event_loop_policy(_WideExecutorPolicy())
    roles = (os.environ.get("OMB_ANSWER_LLM", "groq"), os.environ.get("OMB_JUDGE_LLM", "gemini"))
    if "gemini" not in roles:
        # AMB's `run` insists on a Gemini key even when no Gemini client is created.
        os.environ.setdefault("GEMINI_API_KEY", "unused-no-gemini-llm-selected")
    from memory_bench import llm as amb_llm
    from memory_bench.memory import REGISTRY as MEMORY

    from evals.amb.provider import ArchiveMemoryProvider

    MEMORY["archive"] = ArchiveMemoryProvider
    from evals.amb.baselines import UnitSafeBM25, UnitSafeHybridSearch

    # stock scoring, safe with OMB_UNIT_CONCURRENCY > 1 (evals/amb/baselines.py)
    MEMORY["bm25"], MEMORY["qdrant"] = UnitSafeBM25, UnitSafeHybridSearch
    if n := os.environ.get("OMB_CONCURRENCY"):
        # Queries in flight per provider (AMB default 4). Slow reasoning models need
        # more in flight for the OMB_RPM throttle, not latency, to set the pace.
        for cls in MEMORY.values():
            cls.concurrency = int(n)
    if n := os.environ.get("OMB_UNIT_CONCURRENCY"):
        # Isolation units in flight (AMB default 1). LongMemEval has one unit per
        # question, so without this only one question waits on the LLM at a time.
        for cls in MEMORY.values():
            cls.unit_concurrency = int(n)
    for name in ENDPOINTS:
        amb_llm.REGISTRY[name] = _compat_llm(name)
    from evals.amb.claude_llm import ClaudeAgentLLM

    amb_llm.REGISTRY["claude"] = ClaudeAgentLLM
    amb_llm.REGISTRY["defer"] = DeferredJudgeLLM
    from memory_bench.cli import app

    app(prog_name="python -m evals.amb.run")


if __name__ == "__main__":
    main()
