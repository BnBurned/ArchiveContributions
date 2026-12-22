from datetime import date, datetime

import pytest

from archive.dates import DAY, MONTH, WEEK, YEAR, annotate, find

MON = date(2023, 5, 8)  # a Monday


@pytest.mark.parametrize(
    ("text", "day", "grain"),
    [
        ("I went yesterday", date(2023, 5, 7), DAY),
        ("see you tomorrow", date(2023, 5, 9), DAY),
        ("the day before yesterday", date(2023, 5, 6), DAY),
        ("last Friday we met", date(2023, 5, 5), DAY),
        ("last Monday", date(2023, 5, 1), DAY),  # same weekday: a week back
        ("next Monday", date(2023, 5, 15), DAY),
        ("this past weekend", date(2023, 5, 6), DAY),
        ("two weeks ago", date(2023, 4, 24), WEEK),  # 14 days before, not a calendar week
        ("3 days ago", date(2023, 5, 5), DAY),
        ("a couple of months ago", date(2023, 3, 1), MONTH),
        ("last week", date(2023, 5, 1), WEEK),  # 7 days before the anchor
        ("next month", date(2023, 6, 1), MONTH),
        ("last year", date(2022, 1, 1), YEAR),
        ("on May 3", date(2023, 5, 3), DAY),
        ("the 3rd of May 2021", date(2021, 5, 3), DAY),
        ("back in March 2022", date(2022, 3, 1), MONTH),
        ("dün gittik", date(2023, 5, 7), DAY),
        ("geçen hafta", date(2023, 5, 1), WEEK),
        ("3 gün önce", date(2023, 5, 5), DAY),
        ("geçen cuma", date(2023, 5, 5), DAY),
        ("12 mayıs", date(2023, 5, 12), DAY),
    ],
)
def test_find_resolves(text, day, grain):
    refs = find(text, MON)
    assert len(refs) == 1, refs
    assert (refs[0].day, refs[0].grain) == (day, grain)
    assert text[refs[0].start : refs[0].end].strip()


def test_find_ignores_non_dates():
    assert find("may I ask what you think?", MON) == []
    assert find("Feb 30", MON) == []  # not a real day
    assert find("100 years ago", MON) == []  # implausible offsets are skipped


def test_annotate_inserts_resolution_and_keeps_explicit_dates():
    text = "Yesterday I met Jean; on 2023-04-01 I moved, and in March 2022 I started."
    out = annotate(text, datetime(2023, 5, 8, 14, 0))
    assert out.startswith("Yesterday [2023-05-07] I met Jean")
    assert "2023-04-01 I moved" in out and "[2023-04-01]" not in out
    assert "March 2022 I started" in out and "[2022-03]" not in out


def test_annotate_is_identity_without_dates():
    text = "Nothing temporal here."
    assert annotate(text, MON) == text


def test_weeks_are_relative_to_when_said_not_calendar_weeks():
    sunday = date(2023, 7, 9)
    assert annotate("I got noticed last week!", sunday) == (
        "I got noticed last week [the week before 2023-07-09]!"
    )
    assert annotate("three weeks ago", sunday) == "three weeks ago [~2023-06-18]"
    assert annotate("next week", sunday) == "next week [the week after 2023-07-09]"


def test_text_with_a_dotted_capital_i_is_resolved():
    import datetime as _dt

    from archive.dates import annotate, find

    when = _dt.datetime(2023, 5, 8, tzinfo=_dt.UTC)
    assert annotate("İzmir'e dün taşındım.", when) == "İzmir'e dün [2023-05-07] taşındım."
    assert find("İstanbul'a GEÇEN HAFTA gittim", when)
