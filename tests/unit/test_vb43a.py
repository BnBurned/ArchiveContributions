"""vB4.3 A and B: no_match (archive/nomatch.py) and date_search (archive/datesearch.py).

Hashing embedder everywhere except the tests that name potion (they need the model files)."""
import os
import sys
from datetime import UTC, date, datetime

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import archive.vb3_aio as A  # noqa: E402
from archive import datesearch as DS  # noqa: E402
from archive import nomatch as NM  # noqa: E402
from archive.vb42 import Archive  # noqa: E402

NOW = datetime(2023, 5, 17, 12, 0, tzinfo=UTC)  # a Wednesday
TOPICS = [
    ("Ada", "I adopted a cat named Pamuk from the shelter."),
    ("Can", "Pamuk sounds lovely, what does she eat?"),
    ("Ada", "She eats salmon and chicken, and she hates dry food."),
    ("Can", "My sister plays the violin in an orchestra in Berlin."),
    ("Ada", "We hiked in the mountains near Bursa last summer."),
    ("Can", "The hiking trail was steep and the weather was hot."),
    ("Ada", "I started learning to bake sourdough bread at home."),
    ("Can", "Sourdough needs a good starter and a lot of patience."),
    ("Ada", "My bicycle has a flat tire and the brakes squeak."),
    ("Can", "A bicycle shop in Kadikoy fixed mine in one afternoon."),
    ("Ada", "The tax declaration is due at the end of the month."),
    ("Can", "Remember to collect the receipts from the accountant."),
]
BAD = "Explain quantum chromodynamics lattice confinement"
DATES = ["2023-05-02", "2023-05-03", "2023-05-09", "2023-05-10", "2023-05-16", "2023-04-28"]


def mem(path=None, **cfg):
    m = Archive.open(path, config={"embedder": "hashing", **cfg})
    for i, d in enumerate(DATES):
        m.add_session(d, TOPICS[2 * i: 2 * i + 2], sid=f"s{i}")
    return m


@pytest.fixture
def th(monkeypatch):
    monkeypatch.setitem(NM.THRESHOLDS, ("hashing", "off"), 0.33)
    monkeypatch.setitem(NM.THRESHOLDS, ("hashing", "prev"), 0.33)
    monkeypatch.setattr(NM, "MIN_MESSAGES", 8)


# ------------------------------------------------------------------ switches
def test_switches_default_off_and_validated():
    s, _ = A.resolve(None)
    assert s["no_match"] == "off" and s["date_search"] == "off"
    for bad in ({"no_match": "maybe"}, {"date_search": True}, {"no_match": 1}):
        with pytest.raises(A.SettingError):
            A.resolve(None, bad)
    m = Archive.open(None, config={"embedder": "hashing"})
    with pytest.raises(A.SettingError, match="since/until"):
        m.recall("anything", since="2023-05-01")  # date_search is off


def test_off_is_the_old_path(th):
    """Both switches off: recall is exactly the text Limbo rendered (the vB4.2 path), now/other args or not."""
    m = mem()
    for q in ("What did Ada adopt?", "What happened last week?", "When did Ada adopt the cat?"):
        m._load(q)
        want = m.last_limbo.render()
        assert m.recall(q) == want == m.recall(q, now="2020-01-01")
    assert m.last_match()["decision"] == "unknown" and m.last_period() is None


# ------------------------------------------------------------------ no_match
def test_no_threshold_for_other_embedders_is_a_clear_error():
    for emb in ("potion-32m",):  # no model on the machine, never measured
        with pytest.raises(A.SettingError) as e:
            A.check_combination({**A.DEFAULTS, "embedder": emb, "no_match": "flag"}, probe_reranker=False)
        assert emb in str(e.value) and "threshold" in str(e.value)
    m = Archive.open(None, config={"embedder": "hashing"})
    m.set(no_match="flag")  # hashing has a measured threshold


def test_thresholds_exist_for_measured_embedders():
    for key in (("potion", "off"), ("potion", "prev"), ("potion", "vB2"), ("gemma", "off"), ("gemma", "prev"),
                ("potion-2m", "off"), ("potion-8m", "prev"), ("hashing", "off"), ("hashing", "prev")):
        assert 0.0 < NM.threshold_for(*key) < 1.0


def test_unrelated_question_is_flagged_related_is_not(th):
    m = mem(no_match="flag")
    base = mem()
    good = m.recall("What does Pamuk the cat eat?")
    assert good == base.recall("What does Pamuk the cat eat?")  # nothing added
    assert m.last_match()["decision"] == "match"
    bad_q = BAD
    out = m.recall(bad_q)
    lm = m.last_match()
    assert lm["decision"] == "no_match" and lm["score"] < lm["threshold"] and lm["reason"]
    assert out.startswith("Note:") and out.endswith(base.recall(bad_q))
    first = out.splitlines()[0]
    assert "may not contain" in first and "does not mean the answer is" in first
    assert set(lm) == {"score", "threshold", "decision", "reason", "mode"}


def test_empty_mode_returns_only_the_note(th):
    m = mem(no_match="empty")
    out = m.recall(BAD)
    assert out.startswith("Note:") and "\n" not in out
    assert m.recall("What does Pamuk the cat eat?").startswith("[")  # a match: the usual text


def test_turkish_question_gets_a_turkish_note(th):
    m = mem(no_match="flag")
    out = m.recall("Kara delik buharlaşmasının termodinamiği nasıl açıklanır, ayrıntılı anlat")
    assert out.startswith("Not:") and "olmayabilir" in out and "değil" not in out.splitlines()[0].replace("anlamına gelmez", "")


def test_rare_name_in_the_memory_prevents_the_flag(th):
    m = mem(no_match="flag")
    q = "Explain Kadikoy quantum chromodynamics lattice confinement"
    m.recall(q)
    lm = m.last_match()
    assert lm["decision"] == "match" and "Kadikoy" in lm["reason"]
    # without the rare word the same question is flagged
    m.recall("Explain quantum chromodynamics lattice confinement")
    assert m.last_match()["decision"] == "no_match"


def test_empty_and_tiny_memories(th):
    m = Archive.open(None, config={"embedder": "hashing", "no_match": "flag"})
    out = m.recall("What is my dog's name?")
    lm = m.last_match()
    assert lm["decision"] == "no_match" and "no messages" in lm["reason"] and out.startswith("Note:")
    m.add_session("2023-05-02", TOPICS[:2], sid="x")  # 2 messages: too few to judge
    out = m.recall(BAD)
    assert m.last_match()["decision"] == "unknown" and not out.startswith("Note:")


def test_users_never_share_scores_or_decisions(th):
    m = mem(no_match="flag")
    other = m.for_user("bob")
    q = "What does Pamuk the cat eat?"
    assert m.recall(q) and m.last_match()["decision"] == "match"
    out = other.recall(q)  # bob has no messages at all
    assert other.last_match()["decision"] == "no_match" and out.startswith("Note:")
    assert m.last_match()["decision"] == "match"  # alice's view is untouched
    assert m.recall(q, user="bob").startswith("Note:")


def test_no_match_with_compact_pack_autopreset_and_files(th, tmp_path):
    q_bad = BAD
    m = mem(compact_pack=True, no_match="flag")
    assert m.recall(q_bad).startswith("Note:")
    assert m.last_match()["decision"] == "no_match"
    m = mem(autopreset="rules", no_match="flag")
    assert m.recall("What does Pamuk the cat eat?")[0] != "N"
    assert m.last_match()["decision"] == "match"
    # a file about the topic is evidence: the question is not flagged
    f = Archive.open(None, config={"embedder": "hashing", "preset": "documents", "no_match": "flag"},
                     files_dir=str(tmp_path / "f"))
    for i, d in enumerate(DATES):
        f.add_session(d, TOPICS[2 * i: 2 * i + 2], sid=f"s{i}")
    p = tmp_path / "ders.txt"
    p.write_text("Quantum chromodynamics lattice confinement: the lattice shows quark confinement at low energy.")
    f.add_file(str(p), sid="s0", date="2023-05-02")
    out = f.recall(BAD, now="2023-05-17")
    assert "dosya" in out and f.last_match()["decision"] == "match"
    assert "file evidence" in f.last_match()["reason"]


def test_vb2_base_has_a_measured_threshold():
    assert NM.key_of({"embedder": "potion", "context_index": "prev", "base": "vB2"}) == ("potion", "vB2")
    assert NM.threshold_for("potion", "vB2") > 0
    s = A.apply_base({**A.DEFAULTS, "no_match": "flag", "base": "vB2"}, {})
    A.check_combination(s, probe_reranker=False)


def _potion_or_skip():
    try:
        from archive.embed import get_embedder

        get_embedder("model2vec")
    except Exception as exc:  # no model files on this machine
        pytest.skip(f"potion not available: {exc}")


def test_potion_vb2_base_and_real_thresholds_end_to_end():
    _potion_or_skip()
    for cfg in ({"base": "vB2"}, {"embedder": "potion", "compact_pack": True}):
        m = Archive.open(None, config={**cfg, "no_match": "flag", "date_search": "filter"})
        for i, d in enumerate(DATES):
            m.add_session(d, TOPICS[2 * i: 2 * i + 2] * 2, sid=f"s{i}")  # 24 messages
        out = m.recall("What does Pamuk the cat eat?")
        assert m.last_match()["decision"] == "match" and "Pamuk" in out
        out = m.recall("Explain quantum chromodynamics lattice confinement gauge symmetry breaking")
        assert m.last_match()["decision"] == "no_match" and out.startswith("Note:")
        out = m.recall("What did we say last week?", now="2023-05-17")
        assert {ln.split(" @ ")[1][:10] for ln in lines(out)} <= {"2023-05-09", "2023-05-10"}
        assert m.last_period()["since"] == date(2023, 5, 8)


# ------------------------------------------------------------------ date_search: reading questions
def per(q, now=NOW, **kw):
    return DS.resolve(q, now, mode=kw.pop("mode", "filter"), **kw)


@pytest.mark.parametrize("q,since,until", [
    ("What did we discuss last week?", "2023-05-08", "2023-05-14"),
    ("Geçen hafta ne konuştuk?", "2023-05-08", "2023-05-14"),
    ("What did Ada say in May 2023?", "2023-05-01", "2023-05-31"),
    ("Mayıs ayında ne yaptık?", "2023-05-01", "2023-05-31"),
    ("What happened in April?", "2023-04-01", "2023-04-30"),
    ("What happened in December?", "2022-12-01", "2022-12-31"),  # the last December that has started
    ("What did we do 3 weeks ago?", "2023-04-24", "2023-04-30"),
    ("3 ay önce ne yaptık?", "2023-02-01", "2023-02-28"),
    ("What did we say yesterday?", "2023-05-16", "2023-05-16"),
    ("Dün ne konuştuk?", "2023-05-16", "2023-05-16"),
    ("What happened last Friday?", "2023-05-12", "2023-05-12"),
    ("What did Ada say on Monday?", "2023-05-15", "2023-05-15"),
    ("What did we plan this week?", "2023-05-15", "2023-05-21"),
    ("Anything since last Monday?", "2023-05-15", None),
    ("What was said before March 2023?", None, "2023-02-28"),
    ("What was said after 2023-05-10?", "2023-05-11", None),
    ("Between May 3 and May 10, what did Ada eat?", "2023-05-03", "2023-05-10"),
    ("1 Mayıs ile 10 Mayıs arasında ne oldu?", "2023-05-01", "2023-05-10"),
    ("Mart'tan beri ne değişti?", "2023-03-01", None),
    ("Nisan'a kadar ne oldu?", None, "2023-04-30"),
    ("What did Ada buy in the last 3 weeks?", "2023-04-26", "2023-05-17"),
    ("2022 yılında ne yaptık?", "2022-01-01", "2022-12-31"),
    ("What did we do in 2022?", "2022-01-01", "2022-12-31"),
    ("What did we do last year?", "2022-01-01", "2022-12-31"),
    ("İstanbul'da geçen hafta ne yaptık?", "2023-05-08", "2023-05-14"),  # a dotted capital I must not hide the phrase
    ("Haziran'dan Eylül'e kadar ne yaptık?", "2022-06-01", "2022-09-30"),
    ("What did I do this year in March?", "2023-03-01", "2023-03-31"),
])
def test_period_phrases(q, since, until):
    p = per(q)
    assert p is not None, q
    assert (p.since and p.since.isoformat(), p.until and p.until.isoformat()) == (since, until), q
    assert p.mode == "filter" and p.source == "question"


@pytest.mark.parametrize("q", [
    "When did Ada adopt the cat?", "What did Ada say when she adopted the cat?", "What may Ada adopt?",
    "Ada kediyi ne zaman sahiplendi?", "What does Pamuk eat?", "Who plays the violin?", "March of the penguins is nice",
])
def test_questions_without_a_period_do_not_filter(q):
    assert per(q) is None


@pytest.mark.parametrize("q", [
    "When did we talk about the trip last week?", "Which day in May 2023 did Ada start baking?",
    "Geçen hafta kediyi ne zaman konuştuk?", "How many days ago was the trip, in May?",
])
def test_event_questions_with_a_date_phrase_are_only_boosted(q):
    p = per(q)
    assert p is not None and p.mode == "boost" and p.lowered and p.query != q  # the phrase is cut all the same
    assert per(q, mode="boost").lowered == ""
    assert per("When did we talk about the trip last week?").query == "When did we talk about the trip?"


def test_phrase_is_cut_from_the_query():
    assert per("What did we discuss last week?").query == "What did we discuss?"
    assert per("What did Ada say about the cat in May 2023?").query == "What did Ada say about the cat?"
    assert per("Geçen hafta ne konuştuk?").query == "ne konuştuk?"
    assert per("What was said before March 2023?").query == "What was said?"
    # almost nothing left: the question is kept whole
    assert per("Anything since last Monday?").query == "Anything since last Monday?"


def test_boundaries_of_month_week_year():
    jan = datetime(2024, 1, 3, tzinfo=UTC)  # a Wednesday
    p = per("What did we do last month?", jan)
    assert (p.since, p.until) == (date(2023, 12, 1), date(2023, 12, 31))
    p = per("What did we do last week?", jan)  # the week before Jan 1 2024 (Monday)
    assert (p.since, p.until) == (date(2023, 12, 25), date(2023, 12, 31))
    p = per("Geçen yıl ne yaptık?", jan)
    assert (p.since, p.until) == (date(2023, 1, 1), date(2023, 12, 31))
    p = per("What happened in December?", jan)  # December of last year (this one has not started)
    assert (p.since, p.until) == (date(2023, 12, 1), date(2023, 12, 31))
    p = per("What happened in February 2024?", jan)
    assert (p.since, p.until) == (date(2024, 2, 1), date(2024, 2, 29))  # leap year
    dec = datetime(2023, 12, 20, tzinfo=UTC)
    p = per("What is planned next month?", dec)
    assert (p.since, p.until) == (date(2024, 1, 1), date(2024, 1, 31))
    p = per("What did we say 2 months ago?", datetime(2023, 1, 15, tzinfo=UTC))
    assert (p.since, p.until) == (date(2022, 11, 1), date(2022, 11, 30))
    p = per("What happened on May 3?", datetime(2023, 2, 1, tzinfo=UTC))  # May 3 has not come yet: last year's
    assert (p.since, p.until) == (date(2022, 5, 3), date(2022, 5, 3))


def test_now_is_injectable_and_defaults_to_the_present():
    a = per("What did we discuss last week?", "2023-05-17")
    b = per("What did we discuss last week?", date(2023, 5, 17))
    c = per("What did we discuss last week?", datetime(2023, 5, 17, 23, 0))
    assert (a.since, a.until) == (b.since, b.until) == (c.since, c.until) == (date(2023, 5, 8), date(2023, 5, 14))
    now = DS.resolve("What did we discuss today?", None, mode="filter")
    assert now.since == now.until == datetime.now(UTC).date()
    with pytest.raises(TypeError):
        DS.parse_now(5)


def test_caller_bounds_win_over_the_question():
    p = DS.resolve("What did we discuss last week?", NOW, since="2023-01-01", until=datetime(2023, 1, 31, 8, 0), mode="boost")
    assert (p.since, p.until, p.source, p.mode) == (date(2023, 1, 1), date(2023, 1, 31), "caller", "boost")
    assert p.query == "What did we discuss?"  # the question's own dates are not used, but cut from the search text
    p = DS.resolve("anything in May 2023", NOW, since="2023-05-20", mode="filter")
    assert (p.since, p.until) == (date(2023, 5, 20), None)
    with pytest.raises(ValueError, match="after"):
        DS.resolve("x y z", NOW, since="2023-06-01", until="2023-05-01")
    with pytest.raises(ValueError, match="since"):
        DS.resolve("x y z", NOW, since="not a date")


# ------------------------------------------------------------------ date_search: on a memory
def lines(out):
    return [ln for ln in out.splitlines() if ln.startswith("[memory]")]


def test_filter_keeps_only_the_period_and_cuts_the_phrase():
    m = mem(date_search="filter")
    out = m.recall("What did we discuss last week?", now="2023-05-17")  # 2023-05-08 .. 14: the 9th and 10th
    got = {ln.split(" @ ")[1][:10] for ln in lines(out)}
    assert got == {"2023-05-09", "2023-05-10"}
    assert "2023-05-02" not in out and "2023-04-28" not in out
    lp = m.last_period()
    assert lp["query"] == "What did we discuss?" and lp["phrase"] == "last week" and lp["mode"] == "filter"


def test_filter_with_nothing_in_range_says_so_instead_of_other_dates():
    m = mem(date_search="filter")
    out = m.recall("What did Ada say in March 2022?", now="2023-05-17")
    assert out.startswith("Note:") and "2022-03-01" in out and "no messages" in out and "[memory]" not in out
    out = m.recall("What happened in May 2023 about the hiking?", now="2023-05-17")  # in range: normal text
    assert "[memory]" in out
    tr = m.recall("Mart 2022'de ne yaptık?", now="2023-05-17")
    assert tr.startswith("Not:") and "2022-03-01" in tr


def test_filter_with_a_hard_floor_still_only_shows_the_period():
    m = mem(date_search="filter")
    m.set(relevance_floor=0.99)
    out = m.recall("quantum chromodynamics in May 2023", now="2023-05-17")
    assert out and all(ln.split(" @ ")[1][:7] == "2023-05" for ln in lines(out))
    assert "2023-04-28" not in out


def test_empty_note_when_messages_exist_in_range_but_none_is_loaded():
    sc = DS.Scope(DS.Period(date(2023, 5, 1), date(2023, 5, 31), "caller", "filter", "", "q"), {"a": date(2023, 5, 2)})
    assert "1 messages" in DS.empty_note("anything", sc.period, 1) and "none matched" in DS.empty_note("x", sc.period, 1)
    assert "mesaj var ama" in DS.empty_note("ne yaptık?", sc.period, 4)


def test_filter_never_leaks_days_through_neighbours_or_compact_pack():
    m = mem(date_search="filter", compact_pack=True, neighbour_turns=2)
    out = m.recall("What did Ada say about the cat on May 2?", now="2023-05-17")
    assert "2023-05-02" in out and "2023-05-03" not in out and "2023-04-28" not in out
    assert "# 2023-05-03" not in out


def test_boost_moves_the_period_up_and_keeps_strong_outside_evidence():
    q = "Pamuk the cat and the hiking trail"  # strong evidence on 2023-05-02 and 05-10
    plain = mem(compact_pack=True)
    plain.recall(q)
    base_ids = list(plain.last_limbo.node_ids)
    m = mem(date_search="boost", compact_pack=True)
    out = m.recall(q, since="2023-05-09", until="2023-05-10")
    ids = list(m.last_limbo.node_ids)
    assert set(ids) == set(base_ids)  # budget is large: same evidence, no loss
    assert m.last_period()["source"] == "caller"
    # tight budget: strong evidence outside the period still wins its place
    tight = Archive.open(None, config={"embedder": "hashing", "date_search": "boost", "compact_pack": True}, window=4096)
    for i, d in enumerate(DATES):
        tight.add_session(d, TOPICS[2 * i: 2 * i + 2], sid=f"s{i}")
    tight.recall(q, since="2023-04-28", until="2023-04-28")
    assert any("Pamuk" in tight.last_limbo._blocks.get(n, "") or "Pamuk" in (tight.last_limbo._compact or "")
               for n in tight.last_limbo.node_ids)


def test_boost_reorder_keeps_the_best_three():
    inr = {f"n{i}" for i in range(30, 60)}
    d = {n: date(2023, 5, 1) for n in inr} | {f"n{i}": date(2022, 1, 1) for i in range(30)}
    sc = DS.Scope(DS.Period(date(2023, 5, 1), date(2023, 5, 31), "caller", "boost", "", "q"), d)
    order = [f"n{i}" for i in range(60)]
    new = sc.reorder(order, set())
    assert set(new) == set(order) and len(new) == 60
    pos = {n: i for i, n in enumerate(new)}
    assert pos["n30"] < pos["n20"]  # an in-range candidate passed an out-of-range one
    assert all(pos[f"n{i}"] < pos[f"n{j}"] for i in range(3) for j in range(3, 30))  # strong ones keep precedence
    f = DS.Scope(DS.Period(date(2023, 5, 1), date(2023, 5, 31), "caller", "filter", "", "q"), d)
    assert set(f.reorder(order, {"n5"})) == inr | {"n5"}


def test_manual_since_until_and_off_state():
    m = mem(date_search="filter")
    out = m.recall("what is said", since="2023-05-02", until="2023-05-03", now="2023-05-17")
    assert {ln.split(" @ ")[1][:10] for ln in lines(out)} <= {"2023-05-02", "2023-05-03"}
    m.set(date_search="off")
    with pytest.raises(A.SettingError):
        m.recall("what is said", until="2023-05-03")
    assert m.recall("what is said", now="2023-05-17") == mem().recall("what is said")


def test_date_phrase_does_not_distort_the_search():
    """With the phrase cut, the search text of "...in May 2023" equals the question without it."""
    m = mem(date_search="boost")
    a = m.recall("What did Ada say about the cat in May 2023?", now="2023-05-17")
    b = mem().recall("What did Ada say about the cat?")
    assert lines(a)[:1] == lines(b)[:1]  # same best message


def test_users_have_their_own_dates_and_ranges():
    m = mem(date_search="filter")
    bob = m.for_user("bob")
    bob.add_session("2023-05-12", [("Bob", "I painted the fence green."), ("Eve", "Nice colour for a fence.")], sid="b1")
    q = "What did we discuss last week?"
    a = m.recall(q, now="2023-05-17")
    b = bob.recall(q, now="2023-05-17")
    assert "fence" not in a and "fence" in b
    assert {ln.split(" @ ")[1][:10] for ln in lines(b)} == {"2023-05-12"}
    assert m.last_period() and bob.last_period()
    assert "Pamuk" not in b and "hiking" not in b


def test_date_search_with_autopreset_and_vb2_base():
    m = mem(date_search="filter", autopreset="rules")
    out = m.recall("What did we discuss last week?", now="2023-05-17")
    assert {ln.split(" @ ")[1][:10] for ln in lines(out)} == {"2023-05-09", "2023-05-10"}
