"""Context-enriched index text (change C, opt-in, default off).

Only the text used for word indexing and for the embedding changes; the rendered
node (label + text) that the model sees is untouched, so token budgets are identical.

  prev    embed "[speaker, date] <previous turn, <=25 words> || <text>"
          word index gains the previous-turn words (label stays doubled as before)
  noprev  embed "[speaker, date] <text>"; word index unchanged
"""

from __future__ import annotations

from archive.casefold import spaceless_cut
from archive.contracts import NodeKind

MODES = ("prev", "noprev")
PREV_WORDS = 25
PREV_SPACELESS = 60  # characters of scripts without spaces: split() sees a whole sentence as one word


def _head(text: str, n: int = PREV_WORDS) -> str:
    return spaceless_cut(" ".join(text.split()[:n]), PREV_SPACELESS)


def index_plan(world, mode: str) -> dict[str, tuple[str, str]]:
    """node id -> (embed text, extra index words). Nodes absent keep the default."""
    if mode not in MODES:
        raise ValueError(f"ctx index mode must be one of {MODES}, not {mode!r}")
    prev = {e.dst: e.src for e in world.edges if e.relation == "next"}
    by_id = {n.id: n for n in world.nodes}
    out: dict[str, tuple[str, str]] = {}
    for n in world.nodes:
        if n.kind != NodeKind.MEMORY:
            continue
        who, _, when = n.label.partition(" @ ")
        head = f"[{who}, {when}] " if when else f"[{n.label}] "
        p = by_id.get(prev.get(n.id, ""))
        if mode == "prev" and p is not None and p.kind == NodeKind.MEMORY:
            ctx = _head(p.text)
            out[n.id] = (f"{head}{ctx} || {n.text}", ctx)
        else:
            out[n.id] = (f"{head}{n.text}", "")
    return out
