"""The LimboConfig of the frozen vB3 (evals/configs/vb3.json), as the AMB provider uses it:
v7 (value-per-token packing, resolved dates, slot in time order) plus the speaker prior.
Its text search is BM25 (evals/bm25.py)."""

from archive.contracts import LimboConfig

CONFIG = LimboConfig(
    expand_decay=0.1, backfill_k=200, seed_tokens=250, relations="auto", ids="short",
    cost_alpha=0.75, resolve_dates=True, order="time", speaker_bonus=0.2, speaker_penalty=0.1,
)
