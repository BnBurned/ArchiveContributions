from dataclasses import asdict

from archive.vb2 import CONFIG, VB2Memory, index_text
from evals.conditions import make


def test_config_is_the_measured_one():
    sd = make("limbo_v4", speaker_bonus=0.2, speaker_penalty=0.1, ltr_pool=100, ltr_mode="rrf",
              ltr_model="evals/configs/SD_ltr_model.json").config
    a, b = asdict(CONFIG), asdict(sd)
    a.pop("ltr_model"), b.pop("ltr_model")
    assert a == b


def test_index_text():
    assert index_text("Ada", "2023-05-08", "Yes!", "a b") == ("[Ada, 2023-05-08] a b || Yes!", "a b")
    assert index_text("Ada", "2023-05-08", "Yes!") == ("[Ada, 2023-05-08] Yes!", "")


def test_round_trip_and_persistence(tmp_path):
    path = str(tmp_path / "m.sqlite3")
    mem = VB2Memory.open(path, embedder="hashing")
    ids = mem.add_session("2023-05-08", [("Ada", "I adopted a cat."), ("Can", "Nice name?")])
    assert ids[0] in mem.load("What pet did Ada adopt?")
    mem.close()
    mem = VB2Memory.open(path, embedder="hashing")
    out = mem.recall("What pet did Ada adopt?")
    assert "I adopted a cat." in out
    mem.close()
