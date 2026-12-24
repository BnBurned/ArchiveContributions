"""Compact evidence pack (vB3.AIO.2 `compact_pack`) and neighbour turns (`neighbour_turns`).

Used by Limbo._pack when Limbo.compact_cfg is set (AIO switch compact_pack); the default rendering path never
reaches this module. The packer takes the same ranked candidate order as the default path
(pins, then score / value-per-token, cross-encoder re-order, backfill) and
renders it differently:

    # 2023-05-08                       one header per session (date), chronological
    Ada: I adopted a cat yesterday [2023-05-07].
    Can: What is its name?             one short line per turn: speaker and text
    # undated                          memory nodes without attrs["at"] (first)
    # other                            non-memory nodes, "[kind] label: text" (last)

No per-turn date or label, no relation lines. Consecutive loaded parts of a split turn are
joined into one line. A short reference "(#3)"-style alias is still committed for every
loaded node (tools resolve it through Limbo.resolve) but is printed ("#3 Ada: ...") only
when CompactConfig.refs is on. The budget is counted on this text: every line plus
a header the first time its session appears, and the finished text is counted once more;
if it is over (a non-additive counter), the lowest-priority additions are dropped, so
the rendered text never exceeds the budget.

Order of filling (neighbour_turns = n > 0, neighbour_top = K):
  1. pins, then the first K ranked candidates that fit (the "anchors"), exactly as ranked.
  2. for each distance d = 1..n, for each anchor in rank order: its previous turn, then its
     next turn (same session, over the "next" edge), if still free and the budget allows.
  3. the rest of the ranked list, first fit.
So neighbours never displace the anchors; they can only displace candidates ranked after
the K-th. A neighbour never loads without its anchor. n = 0: one pass over the ranked list.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from archive.context.render import BREAKS, FRAME, KINDS, one_line, quote_lines
from archive.contracts import AccessReason, LimboEntry, NodeKind, PreloadReport
from archive.limbo.limbo import _time_order, _time_parts
from archive.tokens import CharTokenCounter

PART_RE = re.compile(r"^(.*)#p(\d+)$")
PART_LABEL_RE = re.compile(r"\(part (\d+)/(\d+)\)\s*$")
HEADERS = {"undated": "# undated", "other": "# other"}
# lines of a message that would pass for a header or a line of the pack
LAYOUT_RE = re.compile(rf" {{0,2}}(?:# (?:\d{{4}}-\d{{2}}-\d{{2}}|undated|other)\s*$|\[(?:{KINDS})\] .*: |{FRAME})")
SAID_RE = re.compile(r" {0,2}(?:#\d+ )?([^:]{1,80}?)(?: \(part \d+/\d+\))?: ")


@dataclass(frozen=True)
class CompactConfig:
    """Settings of the compact pack, kept apart from LimboConfig on purpose (that dataclass
    is frozen test data). Set `Limbo.compact_cfg`; None = the ordinary rendering path."""

    refs: bool = False  # print the short reference ("#3") on each line
    neighbour_turns: int = 0  # n previous and n next turns of the first `neighbour_top` anchors
    neighbour_top: int = 5


@dataclass
class _Item:
    nid: str
    text: str  # speaker prefix + text, no reference
    prefix: str  # the part of `text` before the body ("Ada: ")
    ref: str | None
    gkey: str
    gday: str  # "YYYY-MM-DD", "" if undated
    at: str
    base: str  # turn id without "#pK"
    part: int  # 1 for an unsplit turn or the first part
    cont: str  # prefix of a line that starts at a later part ("(part 2/3)")
    pinned: bool
    score: float
    hops: int
    reasons: tuple[str, ...]
    order: tuple  # archive.limbo.limbo.time_key


def _speaker(label: str) -> str:
    who, sep, tail = label.rpartition(" @ ")
    return who if sep and re.match(r"\d{4}-\d{2}-\d{2}", tail) else label


def _session_of(store, nid: str) -> str | None:
    for e in store.edges_of(nid, "out"):
        if e.relation == "in session":
            return e.dst
    return None


def _neighbour(store, nid: str, forward: bool) -> str | None:
    for e in store.edges_of(nid, "both"):
        if e.relation == "next":
            if forward and e.src == nid:
                return e.dst
            if not forward and e.dst == nid:
                return e.src
    return None


def _layout_names(body: str) -> list[str]:
    """Names before a colon on the later lines of `body` that are not layout lines anyway:
    such a line is quoted only if the store has a speaker of that name."""
    later = BREAKS.split(body)[2::2]
    return [m.group(1) for p in later if not LAYOUT_RE.match(p) and (m := SAID_RE.match(p))]


def pack(lim, stm, budget: int, order: list[str], kept: dict, pins: list[str], cands: list,
         refocus: bool, t0: float) -> PreloadReport:
    c, store, counter = lim.config, lim.store, lim.counter
    if c.stale_mode != "off":
        raise ValueError("compact_pack cannot mark stale facts: set stale_mode to 'off'")
    cc = lim.compact_cfg
    if cc.neighbour_turns < 0 or cc.neighbour_top < 1:
        raise ValueError("neighbour_turns must be >= 0 and neighbour_top >= 1")
    show_refs = cc.refs and c.ids == "short"
    before = lim.node_ids
    pinset = set(pins)
    items: dict[str, _Item] = {}
    chosen: list[str] = []
    started: set[str] = set()
    used = 0
    sessions: dict = {}
    said: set[str] | None = None  # speaker names of the store
    current = lim._current(order)

    def header(it: _Item) -> str:
        return HEADERS.get(it.gkey) or f"# {it.gday}"

    def forged(line: str) -> bool:
        if LAYOUT_RE.match(line):
            return True
        m = SAID_RE.match(line)
        if m is None:
            return False
        return m.group(1) in speakers()  # only looked up for a line shaped like "Name: "

    def speakers() -> set[str]:
        nonlocal said
        if said is None:
            lim._speakers()
            said = set(lim._spk.values())
        return said

    def prepare(node) -> tuple:
        """What an item takes from the node alone. The text of a message with a line shaped like
        "Name: " also depends on the speakers: its last field holds the latest (answers, text)."""
        at = str(node.attrs.get("at") or "") if node.attrs else ""
        m = PART_RE.match(node.id)
        pm = PART_LABEL_RE.search(node.label)
        parts = _time_parts(node)
        if lim.updates is not None and node.kind != NodeKind.MEMORY:  # forged note in a name or file note (vB4.3 part C)
            from archive.updates import clean_node

            node = clean_node(node)
        if node.kind != NodeKind.MEMORY:
            prefix, cont = f"[{node.kind}] {one_line(node.label)}: ", ""
        else:
            node = lim._dated_node(node)
            if lim.updates is not None:  # after the date cache: user text cannot imitate the note
                from archive.updates import clean_node

                node = clean_node(node)
            who = one_line(_speaker(node.label))
            cont = f"{who} (part {pm.group(1)}/{pm.group(2)}): " if pm else ""
            prefix = f"{who}: "
        names = _layout_names(node.text)
        text = None if names else prefix + quote_lines(node.text, forged)
        return (node.kind == NodeKind.MEMORY, prefix, cont, text, at, m.group(1) if m else node.id,
                int(m.group(2)) if m else 1, parts, names, node.text, [None, ""])

    def look(nid: str) -> tuple | None:
        """(prepared node, its text as of now)."""
        # the update notes change what `prepare` does: nothing is kept then
        prep = lim._prepared("compact", nid, current if lim.updates is None else None, prepare)
        if prep is None:
            return None
        prefix, text, names, body, last = prep[1], prep[3], prep[8], prep[9], prep[10]
        if text is None:
            answers = [n in speakers() for n in names]
            if last[0] != answers:
                last[0], last[1] = answers, prefix + quote_lines(body, forged)
            text = last[1]
        return prep, text

    def item(nid: str, prep: tuple, text: str, ref: str | None, reason: tuple[str, ...] | None) -> _Item:
        memory, prefix, cont, _, at, turn, part, parts = prep[:8]
        base = kept.get(nid)
        reasons = reason or (("pin",) if nid in pinset else ()) + (base.reasons if base else ())
        if base is None and nid not in pinset and reason is None:
            reasons = ("backfill",)
        if not memory:
            gkey, gday = "other", ""
        else:
            gday = at[:10]
            gkey = "undated" if not at else ""  # session id resolved lazily
        return _Item(nid, text, prefix, ref, gkey, gday, at, turn, part, cont, nid in pinset,
                     base.score if base else 0.0, base.hops if base else 0, reasons,
                     _time_order(store, parts, sessions))

    def build(nid: str, *, reason: tuple[str, ...] | None = None) -> _Item | None:
        found = look(nid)
        return None if found is None else item(nid, *found, lim._ref(nid), reason)

    def line_of(it: _Item) -> str:
        return (f"{it.ref} " if show_refs and it.ref else "") + it.text

    def try_add(nid: str, reason: tuple[str, ...] | None = None) -> bool:
        nonlocal used
        if nid in items:
            return False
        found = look(nid)
        if found is None:
            return False
        ref = lim._ref(nid)
        text = found[1]
        cost = counter.count((f"{ref} {text}" if show_refs and ref else text) + "\n")
        if used + cost > budget:  # most candidates end here: no item is built for them
            return False
        it = item(nid, *found, ref, reason)
        if not it.gkey:  # session of a dated memory node
            it.gkey = _session_of(store, nid) or f"day:{it.gday}"
        extra = 0 if it.gkey in started else counter.count(header(it) + "\n")
        if used + cost + extra > budget:
            return False
        items[nid] = it
        chosen.append(nid)
        started.add(it.gkey)
        used += cost + extra
        if it.ref is not None and nid not in lim._aliases:  # commit the alias
            lim._aliases[nid] = it.ref
            lim._by_alias[it.ref] = nid
        return True

    n_nb = cc.neighbour_turns
    pos = 0
    anchors: list[str] = []
    if n_nb > 0:
        while pos < len(order) and len(anchors) < cc.neighbour_top:
            nid = order[pos]
            pos += 1
            if try_add(nid) and nid not in pinset:
                anchors.append(nid)
        alive = {(a, fwd): a for a in anchors for fwd in (False, True)}
        for _ in range(n_nb):
            for a in anchors:
                for fwd in (False, True):
                    cur = alive.get((a, fwd))
                    if cur is None:
                        continue
                    nxt = _neighbour(store, cur, fwd)
                    nb = store.get_node(nxt) if nxt is not None else None
                    if nb is None or nb.kind != NodeKind.MEMORY or (lim.scope is not None and not lim.scope.allows(nxt)):
                        alive[(a, fwd)] = None
                        continue
                    if nxt in items or try_add(nxt, ("neighbour",)):
                        alive[(a, fwd)] = nxt
                    else:
                        alive[(a, fwd)] = None
    # once the budget is nearly full, most of the ranked list is only counted and rejected
    skip = type(counter) is CharTokenCounter and current is not None and lim.updates is None and not show_refs
    while pos < len(order):
        if skip:  # 3: the text of a prepared node; 1: the newline
            pos = lim._skip_unfit("compact", order, pos, current, 3, 1, budget - used)
            if pos == len(order):
                break
        try_add(order[pos])
        pos += 1

    tags: dict[str, str] = {}  # vB4.3 part C: note appended to the line of an outdated turn

    def make_item(nid: str) -> _Item | None:
        """An item for a turn that was not ranked (the newer turn of an outdated one); the alias is committed."""
        it = build(nid, reason=("update",))
        if it is None or it.gkey == "other":
            return None
        if not it.gkey:
            it.gkey = _session_of(store, nid) or f"day:{it.gday}"
        items[nid] = it
        if it.ref is not None and nid not in lim._aliases:
            lim._aliases[nid] = it.ref
            lim._by_alias[it.ref] = nid
        return it

    def assemble(ids: list[str]):
        """(entries, text) for the chosen ids in render order."""
        by_group: dict[str, list[_Item]] = {}
        for nid in ids:
            by_group.setdefault(items[nid].gkey, []).append(items[nid])

        def gorder(k: str):
            first = min(i.order for i in by_group[k])
            return (0 if k == "undated" else 2 if k == "other" else 1, first, k)

        blocks: list[tuple[str, str]] = []  # (nid, text of this entry incl. header/line)
        lines: list[str] = []
        line_tags: dict[int, list[str]] = {}  # line index -> notes (vB4.3 part C), put after the whole line
        for k in sorted(by_group, key=gorder):
            members = sorted(by_group[k], key=lambda i: (i.order, i.nid))
            day = min((i.gday for i in members if i.gday), default="")
            head = HEADERS.get(k) or f"# {day}"
            lines.append(head)
            prev: _Item | None = None
            for it in members:
                ref = f"{it.ref} " if show_refs and it.ref else ""
                if (prev is not None and k != "other" and it.base == prev.base
                        and it.part == prev.part + 1):  # next part of the same turn: same line
                    body = " " + it.text[len(it.prefix):]
                    lines[-1] += body
                    blocks.append((it.nid, body))
                else:
                    start = it.cont if it.part > 1 and it.cont else it.prefix
                    ln = ref + start + it.text[len(it.prefix):]
                    blocks.append((it.nid, (head + "\n" if prev is None else "") + ln))
                    lines.append(ln)
                tg = tags.get(it.nid)
                if tg:
                    line_tags.setdefault(len(lines) - 1, []).append(tg)
                    blocks[-1] = (blocks[-1][0], blocks[-1][1] + " " + tg)
                prev = it
        if line_tags:
            lines = [ln + "".join(" " + t for t in line_tags.get(i, ())) for i, ln in enumerate(lines)]
        return blocks, "\n".join(lines)

    if lim.updates is not None:  # vB4.3 part C
        from archive.updates import compact_pass

        chosen = compact_pass(lim, chosen, items, tags, make_item, assemble, budget, pinset)
    blocks, text = assemble(chosen)
    while chosen and counter.count(text) > budget:  # non-additive counter: drop the last additions
        drop = next((n for n in reversed(chosen) if n not in pinset), None)
        if drop is None:
            break
        chosen.remove(drop)
        blocks, text = assemble(chosen)

    entries: list[LimboEntry] = []
    lim._blocks = {}
    for nid, blk in blocks:
        it = items[nid]
        tokens = counter.count(blk + "\n")
        entries.append(LimboEntry(nid, it.score, tokens, it.reasons, it.hops))
        lim._blocks[nid] = blk
    lim._entries = entries
    lim._compact = text
    lim._last_stm, lim._last_budget = stm, budget
    loaded = lim.node_ids
    new = [n for n in loaded if n not in before] if refocus else list(loaded)
    if new:
        store.log_access(new, AccessReason.PRELOAD, stm.task.id)
    return PreloadReport(
        task_id=stm.task.id,
        budget_tokens=budget,
        used_tokens=sum(e.tokens for e in entries),
        loaded=loaded,
        candidates=len(cands),
        evicted=tuple(n for n in before if n not in loaded) if refocus else (),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
