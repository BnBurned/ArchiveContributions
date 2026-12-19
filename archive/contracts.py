"""Shared data types and protocols for the three-tier memory system.

Frozen contract (RULES R1): change only through an ADR. Every module codes
against these names and shapes; tests in tests/contract/ enforce them.

Three tiers:
  * Short-term memory (STM): the current task, its plan, ordered steps,
    reasoning chain, notes. Always loaded into the context window in full.
  * Limbo: a task-scoped swap space. Cleared on task change, then preloaded
    with long-term nodes relevant to the new task (embedding neighbourhood +
    graph expansion), packed into a token budget derived from the active
    model's context window.
  * Long-term memory (LTM): everything, kept forever. A graph of nodes and
    word-labelled edges, one embedding per node, raw episodes (chats), node
    versions and an access log (every time a node was read).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

import numpy as np

Vector = np.ndarray  # 1-D float32, L2-normalised by the embedder
Clock = Callable[[], datetime]


def utcnow() -> datetime:
    return datetime.now(UTC)


# --------------------------------------------------------------------------
# Long-term memory: graph
# --------------------------------------------------------------------------


class NodeKind(StrEnum):
    ENTITY = "entity"  # person, org, place, thing, project
    CONCEPT = "concept"  # a term or idea
    SKILL = "skill"  # how to do something; text holds the procedure
    FACT = "fact"  # a statement worth keeping on its own
    MEMORY = "memory"  # an important moment / episodic summary
    TASK = "task"  # a past task, kept for history


@dataclass(frozen=True, slots=True)
class Node:
    """A long-term graph node. Identity (`id`) is stable across versions."""

    id: str
    kind: NodeKind
    label: str  # short name, e.g. "pytest" or "Ayşe Yılmaz"
    text: str = ""  # meaning / description / procedure; embedded with label
    lang: str = "und"  # "tr" | "en" | "mixed" | "und"
    attrs: dict[str, Any] = field(default_factory=dict)  # JSON-serialisable
    version: int = 1
    valid_from: datetime | None = None  # set by the store on write
    valid_to: datetime | None = None  # None = current version

    def embed_text(self) -> str:
        """The text the embedder sees for this node."""
        return f"{self.label}: {self.text}" if self.text else self.label


@dataclass(frozen=True, slots=True)
class Edge:
    """A directed, word-labelled relation: src --relation--> dst."""

    id: str
    src: str
    dst: str
    relation: str  # a word or short phrase: "uses", "part of", "kullanır"
    weight: float = 1.0  # 0 < weight <= 1, used by spreading activation
    attrs: dict[str, Any] = field(default_factory=dict)
    valid_from: datetime | None = None
    valid_to: datetime | None = None  # None = current


# --------------------------------------------------------------------------
# Long-term memory: evidence and history
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Episode:
    """One raw, append-only piece of evidence: a chat message, a tool result."""

    id: str
    role: str  # "user" | "assistant" | "tool" | "system"
    content: str
    task_id: str | None = None
    occurred_at: datetime | None = None  # set by the store if None
    mentions: tuple[str, ...] = ()  # node ids this episode is about
    attrs: dict[str, Any] = field(default_factory=dict)


class AccessReason(StrEnum):
    PRELOAD = "preload"  # loaded into Limbo by preload/refocus
    SEARCH = "search"  # returned by an LTM search tool call
    READ = "read"  # read directly (get_node by the agent / user)
    FOCUS = "focus"  # the node a step is currently working on


@dataclass(frozen=True, slots=True)
class AccessEvent:
    node_id: str
    at: datetime
    reason: AccessReason
    task_id: str | None = None


@dataclass(frozen=True, slots=True)
class ScoredId:
    """A search hit: node id plus a score where higher is better."""

    id: str
    score: float


@runtime_checkable
class LongTermStore(Protocol):
    """Persistent long-term memory. Never overwrites: versions and closes.

    Implementations: archive.ltm.memory_store.InMemoryLTM (reference, tests)
    and archive.ltm.sqlite_store.SQLiteLTM (persistent). Both must pass
    tests/contract/test_ltm_contract.py.
    """

    embedder_id: str

    # graph: nodes
    def add_node(self, node: Node, vector: Vector | None = None) -> Node: ...
    def get_node(self, node_id: str, as_of: datetime | None = None) -> Node | None: ...
    def get_nodes(self, node_ids: Iterable[str]) -> list[Node]: ...
    def update_node(
        self,
        node_id: str,
        *,
        label: str | None = None,
        text: str | None = None,
        attrs: dict[str, Any] | None = None,
        vector: Vector | None = None,
    ) -> Node: ...
    def node_history(self, node_id: str) -> list[Node]: ...
    def node_ids(self, kinds: Iterable[NodeKind] | None = None) -> list[str]: ...
    def count_nodes(self) -> int: ...

    # graph: edges
    def add_edge(self, edge: Edge) -> Edge: ...
    def close_edge(self, edge_id: str) -> None: ...
    def edges_of(self, node_id: str, direction: str = "both") -> list[Edge]: ...
    def degree(self, node_id: str) -> int: ...

    # embeddings and search
    def get_vector(self, node_id: str) -> Vector | None: ...
    def knn(
        self,
        vector: Vector,
        k: int,
        kinds: Iterable[NodeKind] | None = None,
        exclude: Iterable[str] = (),
    ) -> list[ScoredId]: ...
    def text_search(
        self, query: str, k: int, kinds: Iterable[NodeKind] | None = None
    ) -> list[ScoredId]: ...

    # evidence and history
    def add_episode(self, episode: Episode) -> Episode: ...
    def episodes(
        self,
        task_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> list[Episode]: ...
    def get_episode(self, episode_id: str) -> Episode | None: ...
    def episode_search(self, query: str, k: int) -> list[ScoredId]: ...
    def log_access(
        self, node_ids: Iterable[str], reason: AccessReason, task_id: str | None = None
    ) -> None: ...
    def access_history(self, node_id: str) -> list[AccessEvent]: ...

    def close(self) -> None: ...


# --------------------------------------------------------------------------
# Embeddings and tokens
# --------------------------------------------------------------------------


@runtime_checkable
class Embedder(Protocol):
    """Archive's own embedder (independent of the reasoning model)."""

    embedder_id: str  # "<name>@<revision>:<dim>", recorded with every vector
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return float32 array (len(texts), dim), each row L2-normalised."""
        ...


@runtime_checkable
class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


# --------------------------------------------------------------------------
# Short-term memory
# --------------------------------------------------------------------------


class StepStatus(StrEnum):
    TODO = "todo"
    DOING = "doing"
    DONE = "done"
    BLOCKED = "blocked"


@dataclass(slots=True)
class Step:
    """One ordered to-do / plan step of the current task."""

    id: str
    text: str
    status: StepStatus = StepStatus.TODO
    refs: tuple[str, ...] = ()  # node ids this step explicitly needs


@dataclass(slots=True)
class Task:
    """The current task: what should be done and when."""

    id: str
    title: str
    instruction: str = ""
    refs: tuple[str, ...] = ()  # node ids the task explicitly mentions
    created_at: datetime | None = None


# --------------------------------------------------------------------------
# Limbo
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LimboEntry:
    node_id: str
    score: float
    tokens: int  # tokens of this entry's rendered block
    reasons: tuple[str, ...]  # e.g. ("knn:task", "edge:uses<-n12", "ref")
    hops: int  # graph distance from the nearest seed (0 = seed)


@dataclass(frozen=True, slots=True)
class LimboConfig:
    """Preload parameters. Defaults are the paper's reference setting."""

    seed_k: int = 8  # kNN seeds per query vector
    text_seed_k: int = 5  # full-text seeds from the task text
    max_hops: int = 2  # spreading-activation depth over edges
    hop_decay: float = 0.6  # activation multiplier per hop
    expand_top: int = 6  # top-activated nodes whose embedding neighbours join
    expand_k: int = 4  # neighbours per expanded node
    expand_decay: float = 0.5
    w_sim: float = 1.0  # weight of max cosine similarity to the queries
    w_graph: float = 1.0  # weight of spreading activation
    w_text: float = 0.3  # weight of normalised full-text score
    focus_boost: float = 1.5  # multiplier for the focused step's query
    min_score: float = 0.05  # entries below this are never loaded
    use_graph: bool = True  # ablation switches
    use_expand: bool = True
    use_text: bool = True
    # v2 (ADR-0011): after every scored candidate, fill leftover budget with the
    # top `backfill_k` hybrid-search hits (RRF of kNN per query + full text).
    # 0 = v1 behaviour. Backfill never displaces a v1 entry.
    backfill_k: int = 0
    # v2 (ADR-0011): when > 0, kNN seeds per query = max(seed_k, budget // seed_tokens),
    # so the candidate pool grows with the window. 0 = v1 behaviour.
    seed_tokens: int = 0
    # ADR-0013: relation lines in rendered blocks. "auto": pack nodes without them,
    # then add them back in load order while the budget lasts (links only if room).
    # "always": every block carries its relations while packing (v1/v2 behaviour,
    # "force links"). "never": header and text only.
    relations: str = "auto"
    # ADR-0014: node references in rendered headers. "short": "(#3)", a per-task
    # alias that tools resolve back to the node id. "full": "(id=<node id>)" (v1-v3).
    ids: str = "short"
    # Experiment (T-117, Unal 2026-12-01): 0 = fill the budget (default). > 0 = load
    # only candidates scoring at least relevance_floor x the best candidate's score,
    # and no backfill, so the memory used follows relevance, not the window.
    relevance_floor: float = 0.0
    # Research (T-117): maximal marginal relevance when ordering candidates for packing.
    # Each next candidate maximises score - mmr_lambda * (max cosine to those already
    # ordered), so near-duplicates sink and the budget covers more distinct facts.
    # 0 = off (v1-v5 behaviour).
    mmr_lambda: float = 0.0
    # Experiment (T-125): > 0 gates the graph bonus of nodes reached only over edges
    # (hops > 0) by their own query similarity: the bonus is scaled by
    # min(1, sim / (graph_gate x best sim)). 0 = off (v1-v6 behaviour).
    graph_gate: float = 0.0
    # Experiment (T-125): > 0 packs by value per token: candidates are ordered by
    # score / max(1, est_tokens / 100) ** cost_alpha, so a long node must score
    # higher to take its room. 0 = off (pack by score, v1-v6 behaviour).
    cost_alpha: float = 0.0
    # T-125: answer-side rendering of memory nodes that carry attrs["at"] (when said).
    # resolve_dates: relative dates in the text get their resolution in brackets,
    # "yesterday [2023-05-07]" (archive.dates), counted against the budget.
    # order: "score" renders the slot in load order (v1-v6); "time" renders it in
    # chronological order (packing is unchanged; undated nodes first).
    resolve_dates: bool = False
    order: str = "score"
    # Phase 2 (E): cross-encoder reranking of the packing order. xr_pool > 0 re-orders the
    # first xr_pool unpinned candidates (scored, then backfill) with Limbo.cross_encoder
    # (archive.rerank.CrossEncoder); the rest follow in their old order. xr_mode "pure"
    # sorts by cross-encoder score, "rrf" fuses it with the old rank. xr_cut (logit) drops
    # pool members scoring below it and, when set, everything after the pool.
    xr_pool: int = 0
    xr_mode: str = "pure"
    xr_cut: float | None = None
    # Phase 4 (S): speaker prior. When the task title names exactly one speaker of the
    # store (full or first name), that speaker's turns get + speaker_bonus in the total
    # score and every other speaker's turns - speaker_penalty. 0/0 = off (old behaviour).
    speaker_bonus: float = 0.0
    speaker_penalty: float = 0.0
    # Phase 4 (D): learned feature scorer (replaces the cross-encoder, no network). The first
    # ltr_pool unpinned candidates are re-ordered by a logistic model (weights in the JSON
    # file ltr_model) over cheap features. ltr_mode: "pure" sorts by the learned score,
    # "rrf" fuses it with the old rank, "log" only records the features (training).
    ltr_pool: int = 0
    ltr_mode: str = "pure"
    ltr_model: str = ""
    # Phase 2 (F): stale facts, no LLM. Among loaded nodes with an attrs["at"] date, a pair
    # whose vectors have cosine >= stale_sim is a "near-duplicate in topic"; the older one
    # is stale. "order": the older node is rendered after the newer one. "mark": also adds
    # a line "(older; newer version: #k)" to the older block when the budget has room.
    # Nothing is ever dropped. "off" = old behaviour.
    stale_mode: str = "off"
    stale_sim: float = 0.7
    # Phase 3 (B), no LLM, opt-in. decompose: the question is also split into sub-queries
    # (clauses on and/or/commas/wh-words, plus one query per named entity when there are
    # several); each is seeded by kNN and BM25 and fused with the main query by max.
    # prf_weight > 0: pseudo-relevance second hop: high-idf terms of the top `prf_docs`
    # seeds that are not in the query feed one extra text search, whose hits join the
    # seeds with that weight. Both off = old behaviour.
    decompose: bool = False
    prf_weight: float = 0.0
    prf_docs: int = 3
    prf_terms: int = 8


@dataclass(frozen=True, slots=True)
class PreloadReport:
    task_id: str
    budget_tokens: int
    used_tokens: int
    loaded: tuple[str, ...]  # node ids in render order
    candidates: int  # nodes scored before packing
    evicted: tuple[str, ...] = ()  # refocus only: ids swapped out
    elapsed_ms: float = 0.0


# --------------------------------------------------------------------------
# Context window
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """The active reasoning model's window. Limbo's budget derives from it."""

    name: str
    context_window: int  # total tokens the model accepts
    output_reserve: int = 1024  # tokens kept free for the answer
    system_tokens: int = 400  # system prompt
    tool_tokens: int = 300  # tool schemas (LTM search tools)
    dialogue_share: float = 0.25  # share of the remainder kept for live turns


@dataclass(frozen=True, slots=True)
class ContextBudget:
    window: int
    available: int  # window - output - system - tools
    stm_tokens: int
    dialogue_reserve: int
    limbo_tokens: int  # what Limbo may fill


@dataclass(frozen=True, slots=True)
class ContextPack:
    """What the model gets: STM + Limbo, rendered deterministically."""

    text: str
    stm_text: str
    limbo_text: str
    budget: ContextBudget
    limbo_ids: tuple[str, ...]
    tokens: int
