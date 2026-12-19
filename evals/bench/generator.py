"""TaskWorld: a deterministic, bilingual (TR/EN), task-switching benchmark.

Structure per project (a cluster):
    project --requires--> skill --uses--> tool --configured by--> config fact
                          skill --maintained by--> person --based in--> place
    project --works on-- person (team), tool --has--> changelog (step-only gold)
Skills come from a paraphrase bank and recur across projects with different
tools, so vector search finds every copy and only the graph tells which copy
belongs to the task's project. Decoys share name tokens with gold nodes; hub
concepts link to many nodes; filler pads the graph to the suite size.

A task names its project and paraphrases one of its skills. Gold:
    project (direct), skill (semantic, skill), tool, config fact, maintainer
    (multihop: >= 2 edges from the project, no shared word with the task).
Properties are checked at generation (`_check_task`) and in tests.

evals/README.md §3.1 is the spec.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from archive.casefold import tokens
from archive.contracts import Edge, Episode, Node, NodeKind, Step, Task
from evals.bench import paraphrases
from evals.bench.world import (
    TAG_CROSSLINGUAL,
    TAG_DIRECT,
    TAG_MULTIHOP,
    TAG_SEMANTIC,
    TAG_SKILL,
    BenchTask,
    World,
)

SUITES = {
    #        projects, filler, tasks, episodes
    "smoke": (6, 150, 6, 120),
    "dev": (40, 2200, 30, 1500),
    "test": (40, 2200, 30, 1500),
}
SUITE_SEEDS = {"smoke": [0], "dev": [0, 1, 2, 3, 4], "test": list(range(100, 110))}
START = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)

_SYL = [
    "bro", "nix", "kal", "dor", "vex", "mar", "tun", "zel", "qui", "lon", "sar", "fen",
    "ora", "pel", "gri", "vas", "tem", "yur", "kos", "dal", "mir", "zan", "hep", "rul",
]  # fmt: skip
_FIRST = [
    "Ayla", "Deniz", "Mert", "Selin", "Kaan", "Ece", "Baran", "Nehir", "Liam", "Maya",
    "Owen", "Nora", "Ezra", "Iris", "Felix", "Lena", "Arda", "Defne", "Rhea", "Tobin",
]  # fmt: skip
_PLACES = ["Port Velin", "Karasu Vadisi", "Ostmere", "Gölbaşı Tepesi", "Lindqvist Bay",
           "Yeşilköy Durağı", "North Harrow", "Taşlıburun"]  # fmt: skip
_HUBS = [("Python", "en"), ("Documentation", "en"), ("Weekly meeting", "en"),
         ("Takvim", "tr"), ("Toplantı notları", "tr"), ("Git", "en")]  # fmt: skip
_FILLER_TOPICS = [
    ("en", "Note about {a}", "{a} mentioned a {b} idea during the {c} review."),
    ("en", "{a} reading list", "Articles on {b} and {c} saved for later."),
    ("tr", "{a} notu", "{a}, {b} konusunda {c} için bir fikir paylaştı."),
    ("tr", "{a} okuma listesi", "{b} ve {c} üzerine kaydedilen yazılar."),
]  # fmt: skip
_FILLER_WORDS = [
    "garden", "chess", "violin", "kebap", "football", "tiyatro", "origami",
    "bisiklet", "astronomy", "çay", "pottery", "sinema", "hiking", "drone",
]  # fmt: skip


@dataclass
class _Cluster:
    pid: str
    lang: str
    name: str
    project: str
    people: list[str] = field(default_factory=list)
    skills: list[tuple[str, int, str, str, str, str]] = field(default_factory=list)
    # (skill id, bank index, tool id, fact id, maintainer id, changelog id)


class _Builder:
    def __init__(self, seed: int, suite: str) -> None:
        self.rng = random.Random(seed)
        self.seed, self.suite = seed, suite
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.adj: dict[str, set[str]] = {}
        self.names: set[str] = set()

    # ------------------------------------------------------------ helpers
    def name(self, parts: int = 2) -> str:
        for _ in range(1000):
            n = "".join(self.rng.choice(_SYL) for _ in range(parts)).capitalize()
            if n not in self.names and len(n) >= 5:
                self.names.add(n)
                return n
        raise RuntimeError("name pool exhausted")

    def node(self, nid, kind, label, text, lang) -> str:
        assert nid not in self.nodes, nid
        self.nodes[nid] = Node(nid, kind, label, text, lang)
        self.adj.setdefault(nid, set())
        return nid

    def edge(self, src, rel, dst, w=1.0) -> None:
        self.edges.append(Edge(f"e{len(self.edges):05d}", src, dst, rel, w))
        self.adj[src].add(dst)
        self.adj[dst].add(src)

    # ------------------------------------------------------------ clusters
    def cluster(self, i: int) -> _Cluster:
        lang = self.rng.choice(["tr", "en"])
        name = self.name()
        pid = f"p{i:02d}"
        label = f"Project {name}" if lang == "en" else f"{name} projesi"
        text = (
            f"{name} is a team project with a fixed launch date."
            if lang == "en"
            else f"{name}, teslim tarihi belli olan bir takım projesi."
        )
        c = _Cluster(pid, lang, name, self.node(pid, NodeKind.ENTITY, label, text, lang))
        for k in range(3):
            first, last = self.rng.choice(_FIRST), self.name(2)
            per = self.node(
                f"{pid}.person{k}", NodeKind.ENTITY, f"{first} {last}",
                "Team member." if lang == "en" else "Takım üyesi.", lang,
            )  # fmt: skip
            c.people.append(per)
            self.edge(per, "works on" if lang == "en" else "üzerinde çalışır", pid)
            place = self.rng.choice(_PLACES)
            pl_id = f"place:{place}"
            if pl_id not in self.nodes:
                self.node(pl_id, NodeKind.ENTITY, place, "A town.", "en")
            self.edge(per, "based in" if lang == "en" else "yaşar", pl_id, 0.5)
        bank = sorted(self.rng.sample(range(len(paraphrases.EN)), 3))
        for k, b in enumerate(bank):
            c.skills.append(self.skill_chain(c, k, b))
        # decoys sharing a token with the project name
        self.node(f"{pid}.decoy0", NodeKind.CONCEPT, f"{name} newsletter",
                  "A fan newsletter, unrelated to the project.", "en")  # fmt: skip
        self.node(f"{pid}.decoy1", NodeKind.CONCEPT, f"{name} kafe",
                  "Aynı adı taşıyan bir kafe.", "tr")  # fmt: skip
        return c

    def skill_chain(self, c: _Cluster, k: int, b: int) -> tuple[str, int, str, str, str, str]:
        pid, lang = c.pid, c.lang
        tool = self.name(3)
        tid = self.node(
            f"{pid}.tool{k}", NodeKind.ENTITY, tool,
            f"{tool} is an internal service." if lang == "en" else f"{tool} bir iç servis.", lang,
        )  # fmt: skip
        port = self.rng.randint(2000, 9999)
        fid = self.node(
            f"{pid}.fact{k}", NodeKind.FACT, f"{tool} settings",
            f"{tool} listens on port {port} behind gateway {self.name(2)}."
            if lang == "en"
            else f"{tool} {port} numaralı kapıda, {self.name(2)} geçidinin arkasında çalışır.",
            lang,
        )  # fmt: skip
        log = self.node(
            f"{pid}.log{k}", NodeKind.MEMORY, f"{tool} changelog",
            f"Version {self.rng.randint(2, 9)}.{self.rng.randint(0, 20)} fixed a crash.", "en",
        )  # fmt: skip
        maint = self.rng.choice(c.people)
        # skill text language: the project's, or the other one (cross-lingual) 40% of the time
        slang = lang if self.rng.random() < 0.6 else ("en" if lang == "tr" else "tr")
        pair = (paraphrases.EN if slang == "en" else paraphrases.TR)[b]
        sid = self.node(
            f"{pid}.skill{k}", NodeKind.SKILL, pair.skill_label,
            pair.skill_text.format(tool=tool), slang,
        )  # fmt: skip
        en = lang == "en"
        self.edge(pid, "requires" if en else "gerektirir", sid)
        self.edge(sid, "uses" if en else "kullanır", tid)
        self.edge(tid, "configured by" if en else "ayarları", fid)
        self.edge(sid, "maintained by" if en else "sorumlusu", maint)
        self.edge(tid, "has" if en else "içerir", log, 0.5)
        # a lexical decoy of the tool in no particular project
        self.node(f"{pid}.tooldecoy{k}", NodeKind.ENTITY, f"{tool} Lite",
                  "A discontinued fork.", "en")  # fmt: skip
        return (sid, b, tid, fid, maint, log)

    def hubs_and_filler(self, n_filler: int) -> None:
        hub_ids = []
        for i, (label, lang) in enumerate(_HUBS):
            hub_ids.append(self.node(f"hub{i}", NodeKind.CONCEPT, label, "", lang))
        core = sorted(n for n in self.nodes if not n.startswith("hub"))
        for n in core:
            for h in hub_ids:
                if self.rng.random() < 0.25:
                    self.edge(n, "related to", h, 0.5)
        people = sorted(n for n in self.nodes if ".person" in n)
        for i in range(n_filler):
            lang, lt, tt = self.rng.choice(_FILLER_TOPICS)
            who = self.nodes[self.rng.choice(people)].label.split()[0]
            b, c = self.rng.sample(_FILLER_WORDS, 2)
            fid = self.node(f"f{i:05d}", NodeKind.MEMORY, lt.format(a=who),
                            tt.format(a=who, b=b, c=c), lang)  # fmt: skip
            if self.rng.random() < 0.6:
                self.edge(fid, "mentions" if lang == "en" else "bahseder",
                          self.rng.choice(people), 0.5)  # fmt: skip
            if self.rng.random() < 0.3:
                self.edge(fid, "related to", self.rng.choice(hub_ids), 0.5)

    # --------------------------------------------------------------- tasks
    def hops_from(self, src: str, limit: int = 3) -> dict[str, int]:
        dist, frontier = {src: 0}, [src]
        for h in range(1, limit + 1):
            nxt = []
            for u in frontier:
                for v in sorted(self.adj[u]):
                    if v not in dist:
                        dist[v] = h
                        nxt.append(v)
            frontier = nxt
        return dist

    def task(self, idx: int, c: _Cluster, skill_slot: int) -> BenchTask:
        sid, b, tid, fid, maint, log = c.skills[skill_slot]
        en = c.lang == "en"
        pair = (paraphrases.EN if en else paraphrases.TR)[b]
        title = f"{pair.goal} for {self.nodes[c.project].label}" if en else (
            f"{self.nodes[c.project].label} için {pair.goal}")  # fmt: skip
        instruction = "Plan it and do it today." if en else "Planla ve bugün bitir."
        tool_label = self.nodes[tid].label
        maint_label = self.nodes[maint].label
        steps = [
            Step("s1", f"Check the {tool_label} configuration" if en
                 else f"{tool_label} yapılandırmasını kontrol et"),
            Step("s2", f"Ask {maint_label} to review" if en
                 else f"{maint_label} gözden geçirsin"),
            Step("s3", "Apply the procedure and verify" if en else "Prosedürü uygula ve doğrula"),
        ]  # fmt: skip
        n_steps = self.rng.randint(2, 3)
        steps = steps[:n_steps]
        gold = frozenset({c.project, sid, tid, fid, maint})
        step_gold = {"s1": frozenset({tid, fid, log}), "s2": frozenset({maint}),
                     "s3": frozenset({sid, tid})}  # fmt: skip
        step_gold = {s.id: step_gold[s.id] for s in steps}
        text = f"{title} {instruction}"
        dist = self.hops_from(c.project)
        tags: dict[str, frozenset[str]] = {}
        for g in gold | frozenset().union(*step_gold.values()):
            t = set()
            node = self.nodes[g]
            if g == c.project:
                t.add(TAG_DIRECT)
            if g == sid:
                t |= {TAG_SEMANTIC, TAG_SKILL}
            if g in (tid, fid, maint, log) and dist.get(g, 99) >= 2:
                t.add(TAG_MULTIHOP)
            if node.lang not in (c.lang, "und"):
                t.add(TAG_CROSSLINGUAL)
            tags[g] = frozenset(t)
        bt = BenchTask(
            task=Task(f"task{idx:03d}", title, instruction),
            steps=tuple(steps),
            gold=gold,
            step_gold=step_gold,
            gold_tags=tags,
            lang=c.lang,
            meta={"project": c.pid, "skill": sid, "bank": b},
        )
        _check_task(bt, text, self.nodes, dist)
        return bt

    def episodes(self, clusters: list[_Cluster], focus: list[str], n: int) -> list[Episode]:
        out = []
        t = START
        by_id = {c.pid: c for c in clusters}
        for i in range(n):
            late = i > 0.7 * n
            pid = self.rng.choice(focus) if late and self.rng.random() < 0.6 else (
                self.rng.choice(clusters).pid)  # fmt: skip
            c = by_id[pid]
            sid, _, tid, fid, maint, _log = self.rng.choice(c.skills)
            who = self.nodes[maint].label
            kind = self.rng.random()
            if kind < 0.4:
                content, mentions = self.nodes[fid].text, (fid, tid)
            elif kind < 0.7:
                content = f"{who}: {self.nodes[sid].label} done for {c.name}."
                mentions = (maint, sid, c.project)
            else:
                content = f"{who} asked about {self.nodes[tid].label}."
                mentions = (maint, tid)
            t += timedelta(minutes=self.rng.randint(5, 240))
            role = "user" if self.rng.random() < 0.6 else "assistant"
            out.append(Episode(f"ep{i:05d}", role, content, None, t, mentions))
        return out


def _words(text: str) -> set[str]:
    return {w for w in tokens(text) if len(w) >= 4}


def _check_task(bt: BenchTask, text: str, nodes: dict[str, Node], dist: dict[str, int]) -> None:
    tw = _words(text)
    for g, tags in bt.gold_tags.items():
        nw = _words(f"{nodes[g].label} {nodes[g].text}")
        if TAG_MULTIHOP in tags and g in bt.gold:
            assert dist.get(g, 99) >= 2, (bt.task.id, g, "multihop too close")
            assert not (nw & tw), (bt.task.id, g, "multihop shares words", nw & tw)
        if TAG_SEMANTIC in tags:
            assert len(nw & tw) <= 1, (bt.task.id, g, "semantic overlap", nw & tw)
    assert 4 <= len(bt.gold) <= 12


def generate(seed: int, suite: str) -> World:
    if suite not in SUITES:
        raise ValueError(f"unknown TaskWorld suite {suite!r}")
    n_proj, n_filler, n_tasks, n_eps = SUITES[suite]
    b = _Builder(seed, suite)
    clusters = [b.cluster(i) for i in range(n_proj)]
    b.hubs_and_filler(n_filler)

    plan: list[tuple[_Cluster, int]] = []
    for _ in range(n_tasks):
        if plan and b.rng.random() < 1 / 3:
            prev, slot = plan[-1]
            plan.append((prev, (slot + 1) % len(prev.skills)))  # same project, other skill
        else:
            choices = [c for c in clusters if not plan or c is not plan[-1][0]]
            plan.append((b.rng.choice(choices), b.rng.randrange(3)))
    tasks = [b.task(i, c, slot) for i, (c, slot) in enumerate(plan)]
    focus = sorted({c.pid for c, _ in plan})
    eps = b.episodes(clusters, focus, n_eps)
    return World(
        seed=seed,
        suite=suite,
        nodes=tuple(b.nodes[k] for k in sorted(b.nodes)),
        edges=tuple(b.edges),
        episodes=tuple(eps),
        tasks=tuple(tasks),
        meta={"projects": n_proj, "filler": n_filler, "generator": "taskworld@v1"},
    )
