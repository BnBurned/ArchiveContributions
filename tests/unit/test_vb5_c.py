"""vB5: quantities and year-less dates in archive/dates.py, their use in datesearch.py."""

from datetime import date
from types import SimpleNamespace

import pytest

from archive import dates as D
from archive import datesearch as DS

W = date(2023, 1, 10)  # a Tuesday
J = date(2023, 6, 15)


@pytest.mark.parametrize(
    "text,label",
    [
        ("I moved twenty-two years ago", "2001"),
        ("twenty two years ago", "2001"),
        ("thirty-five days ago", "2022-12-06"),
        ("fifteen days ago", "2022-12-26"),
        ("yirmi beş yıl önce", "1998"),
        ("on beş gün önce", "2022-12-26"),
        ("ninety-nine days ago", "2022-10-03"),
        ("a hundred days ago", "2022-10-02"),
        ("one hundred and two days ago", "2022-09-30"),
        ("a hundred and twenty-two days ago", "2022-09-10"),
        ("100 days ago", "2022-10-02"),
        ("seventy years ago", "1953"),
        ("yüz gün önce", "2022-10-02"),
        ("yüz iki gün önce", "2022-09-30"),
        ("iki yüz gün önce", "2022-06-24"),
    ],
)
def test_compound_numbers(text, label):
    assert [r.label() for r in D.find(text, W)] == [label]


@pytest.mark.parametrize(
    "text",
    [
        "1.5 years ago", "1,5 yıl önce", "2-3 weeks ago", "2 to 3 weeks ago", "two or three weeks ago",
        "one-two days ago", "a few hundred years ago", "1,000 years ago", "1 000 years ago", "two thousand years ago",
        "half a year ago", "a quarter of a year ago", "two years and three months ago", "a year and two months ago", "2 yıl 3 ay önce",
        "iki üç gün önce", "2-3 gün önce", "2 veya 3 gün önce", "half a hundred days ago", "2 - 3 days ago",
        "March 3.5", "version 2.5 May", "3-5 May", "last year and a half", "last week or two",
    ],
)  # fmt: skip
def test_no_partial_match(text):
    assert D.annotate(text, W) == text
    assert DS.resolve(f"What happened {text}?", W) is None or "May" in text or "March" in text


@pytest.mark.parametrize(
    "text",
    [
        "I bought one two years ago", "I got one two weeks ago", "moved\u2014two years ago", "in 2019, 5 years ago",
        "Yes,two weeks ago", "room 5 two days ago", "the first one a week ago", "May 3,2023 was fine, a week ago",
        "for two weeks. Three days ago I left", "for a year, two weeks ago I quit",
        "chapter 3 - two weeks ago", "We won 3-1 \u2013 two days ago", "After 3 years, two weeks ago I quit",
        "I've worked here for 5 years and two weeks ago I got promoted",
    ],
)  # fmt: skip
def test_ordinary_text_still_resolves(text):
    assert "[" in D.annotate(text, W)


@pytest.mark.parametrize(
    "text",
    [
        "December 25", "I went there on December 25", "I will go there on December 25", "The show is on March 3",
        "We visited them on 3 January.", "25 Aralık'ta gittim", "3 Ocak'ta gideceğim", "a photo from May 3",
        "a few weeks ago", "several days ago", "a couple of months ago", "birkaç hafta önce",
    ],
)  # fmt: skip
def test_no_date_is_guessed(text):
    assert D.annotate(text, W) == text
    refs = D.find(text, W)
    assert refs and all(r.uncertain for r in refs)  # still found, for searching by it


@pytest.mark.parametrize("text", ["May 3, 2022", "3 May 2022", "2022-05-03", "3 Mayıs 2022"])
def test_a_full_date_is_certain(text):
    assert [(r.day, r.uncertain) for r in D.find(text, W)] == [(date(2022, 5, 3), False)]


def test_date_search_keeps_the_past_reading():
    for q in ("What did I do on December 25?", "What did I do on the 25th of December?", "What happened on 25th of December?"):
        p = DS.resolve(q, W)
        assert (p.since, p.until) == (date(2022, 12, 25),) * 2, q


def test_date_search_compound_numbers():
    p = DS.resolve("What did we do in the last twenty-two days?", W)
    assert (p.since, p.until) == (date(2022, 12, 19), W)
    p = DS.resolve("son yirmi beş gün içinde ne yaptık", W)
    assert p.since == date(2022, 12, 16)
    p = DS.resolve("What happened twenty-two days ago?", W)
    assert (p.since, p.until) == (date(2022, 12, 18), date(2022, 12, 20))


def test_offsets_keep_the_written_day():
    for now in ("2023-05-17T00:30:00+03:00", "2023-05-17T23:30:00-07:00"):
        assert DS.resolve("what did we say yesterday", now).since == date(2023, 5, 16)


def test_node_day_is_the_session_day_past_midnight():
    def node(label, at):
        return SimpleNamespace(label=label, attrs={"at": at})

    at = "2023-05-09T00:00:05+00:00"  # a late session: at = start + turn number seconds
    assert DS.node_day(node("Ada @ 2023-05-08", at)) == date(2023, 5, 8)
    assert DS.node_day(node("Ada @ 2023-05-08 (part 2/3)", at)) == date(2023, 5, 8)
    assert DS.node_day(node("Ada @ 2023-05-08T23:59:50", at)) == date(2023, 5, 8)
    assert DS.node_day(node("note", at)) == date(2023, 5, 9)
    assert DS.node_day(node("Ada @ 2020-01-01", at)) == date(2023, 5, 9)  # not a rollover


def test_date_search_hundred_days_is_loose():
    p = DS.resolve("What happened a hundred days ago?", W)
    assert (p.since, p.until) == (date(2022, 10, 1), date(2022, 10, 3))
