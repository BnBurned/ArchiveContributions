"""vB6: one model (EmbeddingGemma), no BM25; old files are converted."""

import contextlib
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from archive import modelhome, quantize
from archive import vb3_aio as A
from archive.embed.hashing import HashingEmbedder
from archive.vb7 import Archive, reindex


def test_gemma_license_texts_ship_with_the_package():
    for name in modelhome.LICENSE_FILES:
        assert (quantize.LICENSES / name).stat().st_size > 1000
    assert "gemma.ai/resources/prohibited-use/\n" in quantize._notice()


# ------------------------------------------------------------ files of earlier versions
ROOT = Path(__file__).resolve().parents[2]
VB51 = Path(os.environ.get("ARCHIVE_VB51_CODE", ROOT.parent / "kod-vb51"))

MAKE_OLD = r"""
import json, sys
from archive.vb5 import Archive
path, config, doc = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
m = Archive.open(path, config=config, window=4096)
m.add_session("2023-05-08", [("Ada", "I adopted a cat named Pamuk yesterday."), ("Can", "This line is deleted later."),
                             ("Ada", "She sleeps on the piano.")], sid="s1")
m.add_session("2023-05-20", [("Can", "I will visit the bakery next week.")], sid="s2")
m.for_user("bob").add_session("2023-06-01", [("Bob", "My zither lesson is on Friday.")], sid="s1")
m.forget(ids=["s1:00001"])
if m.settings().get("files"):
    m.add_file(doc, sid="s2", note="syllabus")
m.close()
"""


def old_file(tmp_path, config) -> Path:
    """A memory written by vB5.1 itself, in its own process."""
    if not (VB51 / "archive" / "vb5.py").is_file():
        pytest.skip("no vB5.1 code next to the clone")
    doc = tmp_path / "syllabus.txt"
    doc.write_text("The okapi seminar meets in room nine.", encoding="utf-8")
    path = tmp_path / "old.db"
    r = subprocess.run([sys.executable, "-c", MAKE_OLD, str(path), json.dumps(config), str(doc)],
                       capture_output=True, text=True, cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(VB51)})
    if r.returncode and "potion" in r.stderr and config.get("embedder", "potion") == "potion":
        pytest.skip("no potion model on this machine")
    assert r.returncode == 0, r.stderr[-800:]
    return path


def digest(folder: Path) -> dict:
    old = [p for p in folder.glob("old.db*") if p.is_file() and not p.name.endswith("-shm")]
    old += [p for p in folder.glob("old.db*/**/*") if p.is_file()]
    old = [p for p in old if not (p.name.endswith("-wal") and not p.stat().st_size)]  # made by any reader
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(old)}


def check_converted(mem) -> None:
    assert [s[0] for s in mem.sessions()] == ["s1", "s2"] and mem.users() == ["", "bob"]
    assert [t[1] for t in mem.sessions()[0][2]] == ["I adopted a cat named Pamuk yesterday.",
                                                    "She sleeps on the piano."]
    assert mem.system.store.get_node("s1:00001") is None and mem.system.store.get_node("s1:00002") is not None
    assert "[2023-05-07]" in mem.recall("What is the name of Ada's cat?")
    assert "zither" in mem.for_user("bob").recall("zither lesson") and "zither" not in mem.recall("zither lesson")


OLD_KINDS = {
    "potion": {"files": True, "files_text": True},
    "hashing": {"embedder": "hashing", "context_index": "prev", "files": True, "files_text": True},
    "vB2": {"preset": "vb2"},
}


@pytest.mark.parametrize("kind", list(OLD_KINDS))
def test_a_file_of_vb51_is_converted_and_left_alone(tmp_path, kind):
    path = old_file(tmp_path, OLD_KINDS[kind])
    before = digest(tmp_path)
    if kind == "hashing":
        Archive.open(str(path), window=4096).close()  # an embedder that still exists: opens as it is
        before = digest(tmp_path)
    else:
        with pytest.raises(A.IndexMismatch) as e:
            Archive.open(str(path), window=4096)
        said = str(e.value)
        assert "python -m archive.vb7 reindex" in said and "from archive.vb7 import reindex" in said, said
        assert "embedder=gemma" not in said  # only for a file whose main index is hashing
        assert digest(tmp_path) == before
    new = reindex(path, tmp_path / "new.db", embedder="hashing", window=4096, files=True, files_text=True)
    check_converted(new)
    if OLD_KINDS[kind].get("files"):
        assert [r["note"] for r in new.files()] == ["syllabus"] and "okapi" in new.recall("the file about okapi")
        assert str(tmp_path / "new.db.files") in new.file_path(new.files()[0]["id"])
    if kind == "hashing":
        assert new.settings()["context_index"] == "prev"
    new.close()
    again = Archive.open(str(tmp_path / "new.db"), window=4096)  # nothing to say: the file knows
    check_converted(again)
    again.close()
    assert digest(tmp_path) == before, "the old file was written to"
    with pytest.raises(A.SettingError, match="already exists"):
        reindex(path, tmp_path / "new.db", embedder="hashing")


def test_a_file_with_a_second_index_is_converted(tmp_path):
    path = old_file(tmp_path, {"embedder": "hashing"})
    edit_saved(path, second_embedder="gemma")  # what vB5.1 saved for a second index
    with pytest.raises(A.IndexMismatch, match="second_embedder") as e:
        Archive.open(str(path), window=4096)
    assert "--set embedder=gemma" in str(e.value) and "embedder='gemma')" in str(e.value)
    new = reindex(path, tmp_path / "new.db", window=4096)
    check_converted(new)
    assert "second_embedder" not in saved(tmp_path / "new.db")
    new.close()


def test_reindex_command_converts_an_old_file(tmp_path):
    path = old_file(tmp_path, {"embedder": "potion"})
    before = digest(tmp_path)
    r = subprocess.run([sys.executable, "-m", "archive.vb7", "reindex", str(path), str(tmp_path / "cli.db"),
                        "--set", "embedder=hashing"], capture_output=True, text=True, cwd=ROOT,
                       env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert r.returncode == 0, r.stdout + r.stderr
    mem = Archive.open(str(tmp_path / "cli.db"), window=4096)
    check_converted(mem)
    mem.close()
    assert digest(tmp_path) == before


# ------------------------------------------------------------ gemma precision
def saved(path) -> dict:
    return A.read_index_meta(str(path))


def edit_saved(path, **changes) -> None:
    db = sqlite3.connect(path)
    meta = json.loads(db.execute("SELECT value FROM meta WHERE key='aio_index'").fetchone()[0])
    meta.update(changes)
    meta = {k: v for k, v in meta.items() if v is not None}
    db.execute("UPDATE meta SET value=? WHERE key='aio_index'", (json.dumps(meta),))
    db.commit()
    db.close()


@pytest.fixture
def stand_in(monkeypatch):
    """gemma = a hashing embedder (no model needed)."""
    real, asked = A.get_embedder, []

    def get(name, **kw):
        if name != "gemma":
            return real(name, **kw)
        asked.append(kw.get("bits"))
        return HashingEmbedder()

    monkeypatch.setattr(A, "get_embedder", get)
    return asked


def test_new_gemma_files_are_8_bit_and_say_so(tmp_path, stand_in):
    path = tmp_path / "m.db"
    Archive.open(str(path)).close()
    assert saved(path)["embedder"] == "gemma" and saved(path)["gemma_bits"] == 8
    Archive.open(str(path)).close()
    assert stand_in == [8, 8]


def test_a_file_without_a_saved_precision_is_32_bit(tmp_path, stand_in):
    path = tmp_path / "m.db"
    Archive.open(str(path), gemma_bits=32).close()
    assert saved(path)["gemma_bits"] == 32
    edit_saved(path, gemma_bits=None)  # as vB5.1 wrote its 32-bit files
    mem = Archive.open(str(path))
    assert mem.settings()["gemma_bits"] == 32 and stand_in[-1] == 32
    mem.close()
    with pytest.raises(A.IndexMismatch, match="gemma_bits=32, not 8"):
        Archive.open(str(path), gemma_bits=8)


def test_a_missing_32_bit_model_names_both_ways_out(tmp_path, monkeypatch):
    path = tmp_path / "m.db"
    real = A.get_embedder
    monkeypatch.setattr(A, "get_embedder", lambda name, **kw: HashingEmbedder())
    Archive.open(str(path), gemma_bits=32).close()
    monkeypatch.setattr(A, "get_embedder", real)
    edit_saved(path, gemma_bits=None)
    monkeypatch.setenv("ARCHIVE_MODELS_DIR", str(tmp_path / "none"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("ARCHIVE_MODEL_GEMMA_DIR", raising=False)
    with pytest.raises(A.SettingError) as e:
        Archive.open(str(path))
    assert "python -m archive.models download gemma" in str(e.value) and "gemma_bits=8" in str(e.value)


def test_no_match_thresholds_hold_on_the_shipped_8_bit_model():
    from archive import resources as R
    from test_vb43a import BAD, DATES, TOPICS

    if not R._present("gemma-8"):
        pytest.skip("no 8 bit gemma on this machine")
    for cfg in ({}, {"compact_pack": True}):
        mem = Archive.open(None, config={**cfg, "no_match": "flag"})
        assert mem.system.embedder.embedder_id.split(":")[0].endswith("-q8")
        for i, d in enumerate(DATES):
            mem.add_session(d, TOPICS[2 * i: 2 * i + 2] * 2, sid=f"s{i}")  # 24 messages
        assert "Pamuk" in mem.recall("What does Pamuk the cat eat?")
        assert mem.last_match()["decision"] == "match", mem.last_match()
        assert mem.recall(BAD).startswith("Note:") and mem.last_match()["decision"] == "no_match", mem.last_match()
        mem.close()


def test_show_of_a_hashing_file_names_no_gemma_precision(tmp_path):
    path = str(tmp_path / "h.sqlite3")
    Archive.open(path, embedder="hashing").close()
    with contextlib.redirect_stdout(io.StringIO()) as out:
        assert A.main(["show", "--db", path]) == 0
    assert "embedder" in out.getvalue() and "gemma_bits" not in out.getvalue()
