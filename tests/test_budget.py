"""A person's budget: when its period starts, what they spent in it, and what stops them."""

from datetime import UTC, datetime

import pytest
from conftest import mongo_db

from doculib import budget
from doculib.decisions import Key, record

CHICAGO = "America/Chicago"
WEDNESDAY = datetime(2026, 12, 9, 15, 0, tzinfo=UTC)
KEY = Key("claim", "m", "p", "c")


def paid(db, payer, usd, outcome="answer"):
    record(db, [(KEY, {"payer": payer}, usd, 1.0, outcome)])


def test_a_week_starts_on_monday_at_midnight_where_the_person_is():
    assert budget.period_start("weekly", CHICAGO, WEDNESDAY) == "2026-12-07T06:00:00+00:00"
    sunday_night = datetime(2026, 12, 14, 2, 0, tzinfo=UTC)  # Sunday 20:00 in Chicago
    assert budget.period_start("weekly", CHICAGO, sunday_night) == "2026-12-07T06:00:00+00:00"


def test_a_month_starts_on_the_first_and_never_has_no_start():
    assert budget.period_start("monthly", CHICAGO, WEDNESDAY) == "2026-12-01T06:00:00+00:00"
    assert budget.period_start("never", CHICAGO, WEDNESDAY) is None


def test_spending_is_the_persons_own_failed_calls_included_since_the_start(tmp_path):
    db = mongo_db(tmp_path)
    paid(db, "A", 0.25, "malformed")  # billed though it gave no answer
    paid(db, "A", 0.5)
    paid(db, "B", 9.0)
    paid(db, None, 9.0)  # a command-line run: nobody's key
    assert budget.spent(db, "A", None) == pytest.approx(0.75)
    assert budget.spent(db, "A", "2999-01-01T00:00:00+00:00") == 0


@pytest.mark.parametrize(
    ("usd", "reset", "said"),
    [
        (
            10,
            "weekly",
            "You've reached your $10 weekly budget that you have set. It resets Monday, or raise"
            " it in Settings.",
        ),
        (
            12.5,
            "monthly",
            "You've reached your $12.50 monthly budget that you have set. It resets on the 1st, or"
            " raise it in Settings.",
        ),
        (10, "never", "You've reached your $10 budget that you have set. Raise it in Settings."),
    ],
)
def test_at_the_budget_the_person_is_told_so_until_it_is_removed(tmp_path, usd, reset, said):
    db = mongo_db(tmp_path)
    budget.save(db, "A", usd, reset, "UTC")
    paid(db, "A", usd - 0.01)
    assert budget.refusal(db, "A") is None
    paid(db, "A", 0.01)
    assert budget.refusal(db, "A") == said
    budget.save(db, "A", None, reset, "UTC")
    assert budget.refusal(db, "A") is None


def test_status_is_the_budget_and_its_periods_spending(tmp_path):
    db = mongo_db(tmp_path)
    paid(db, "A", 0.3)
    assert budget.status(db, "A") == {
        "usd": None,
        "reset": None,
        "spent": pytest.approx(0.3),
        "period": "month",
    }
    budget.save(db, "A", 5, "weekly", CHICAGO)
    assert budget.status(db, "A") == {
        "usd": 5.0,
        "reset": "weekly",
        "spent": pytest.approx(0.3),
        "period": "week",
    }
    budget.save(db, "A", 5, "never", CHICAGO)
    assert budget.status(db, "A")["period"] == "all"
