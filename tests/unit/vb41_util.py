"""Shared helpers of the vB4.1 tests (hashing embedder: no model files needed)."""
import glob
import os
import random
import sys
from pathlib import Path

from archive.vb7 import Archive

ROOT = Path(__file__).resolve().parents[2]
NANO = {"embedder": "hashing", "resolve_dates": False}
OLD_CODE = Path(os.environ.get("ARCHIVE_OLD_CODE", ROOT.parent / "kod"))


def mk(path=None, config=NANO, **kw):
    return Archive.open(None if path is None else str(path), config=config, **kw)


def turns(n=6, seed=1, words=12):
    r = random.Random(seed)
    names = ["Ada", "Can", "Mira"]
    vocab = "cat bakery harbour piano mountain river lamp bicycle garden soup train window coffee".split()
    return [(names[i % 3], " ".join(r.choice(vocab) for _ in range(words)) + f" item{seed}x{i}.") for i in range(n)]


def raw_has(path, needle: str) -> bool:
    """Is the text in any file of the memory (main, -wal, -shm)?"""
    b = needle.encode()
    for f in glob.glob(str(path) + "*"):
        if b in Path(f).read_bytes():
            return True
    return False


def dump(mem):
    """Everything observable about a memory view: nodes, edges, vectors, text index."""
    st = mem.system.store
    nodes = {i: (n.kind.value, n.label, n.text, n.lang, dict(n.attrs)) for i in st.node_ids() if (n := st.get_node(i))}
    edges = sorted((e.id, e.src, e.dst, e.relation, e.weight) for i in st.node_ids() for e in st.edges_of(i, "out"))
    vecs = {i: st.get_vector(i).tobytes() for i in st.node_ids() if st.get_vector(i) is not None}
    return nodes, edges, vecs


def questions(tr):
    return [t[1].split()[0] + " " + t[1].split()[3] for t in tr[:4]]
