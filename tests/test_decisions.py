from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from conftest import mongo_db

from doculib.db import rebuild
from doculib.decisions import Key, costs, get, put, put_many, record

INFO = {
    "input_tokens": 100,
    "output_tokens": 50,
    "served_by": "m-served",
    "stop_reason": "end_turn",
    "refusal": None,
}


def test_a_decision_is_found_only_under_its_whole_key(tmp_path):
    db = mongo_db(tmp_path)
    k = Key("jev", "typesafe/jev-1.13", "p1", "c1", "PMID111:2-4", "s1")
    put(db, k, {"relevant": 0.9}, 0.2, 0.0001)
    assert get(db, k)["response"] == {"relevant": 0.9}
    for other in (replace(k, passage_sha="s2"), replace(k, prompt_sha="p2"), replace(k, model="m")):
        assert get(db, other) is None
    put(db, k, {"relevant": 0.1}, 0.2, 0.0001)  # a rerun cannot change a cached answer
    assert get(db, k)["response"] == {"relevant": 0.9}


def test_a_refusal_is_stored_as_an_outcome(tmp_path):
    db = mongo_db(tmp_path)
    k = Key("claude", "claude-opus-5-5", "p", "c", "PMID111:2-4", "s")
    put(db, k, {"refused": "bio"}, 1.0, 0.01)
    assert get(db, k)["response"] == {"refused": "bio"}
    put(db, k, {"verdict": {"label": "neutral"}}, 2.0, 0.02)  # the fallback answered
    assert get(db, k)["response"] == {"verdict": {"label": "neutral"}}
    put(db, k, {"refused": "bio"}, 1.0, 0.01)  # never the other way round
    assert get(db, k)["response"] == {"verdict": {"label": "neutral"}}


A, B, R = {"verdict": {"label": "supports"}}, {"verdict": {"label": "refutes"}}, {"refused": "bio"}


@pytest.mark.parametrize(
    "stored,new,fresh,after,changed",
    [
        (None, A, False, A, 1),
        (None, R, False, R, 1),
        (A, B, False, A, 0),
        (R, A, False, A, 1),
        (A, B, True, B, 1),
        (A, R, True, A, 0),
    ],
)
def test_put_many_rules(tmp_path, stored, new, fresh, after, changed):
    db, k = mongo_db(tmp_path), Key("claude", "m", "p", "c", "PMID111:2-4", "s")
    if stored is not None:
        put(db, k, stored, 1.0, 0.01)
    assert put_many(db, [(k, new, 2.0, 0.02)], replace=fresh) == changed
    assert get(db, k)["response"] == after
    assert db.decisions.count_documents({}) == 1


def test_response_is_a_document(tmp_path):
    db = mongo_db(tmp_path)
    put(db, Key("claude", "m", "p", "c"), {"verdict": {"label": "supports"}}, 1.0, 0.01)
    assert db.decisions.find_one()["response"]["verdict"]["label"] == "supports"


def test_no_sqlite_left():
    """Only the one-time move and its tests read SQLite."""
    word = "sqlite" + str(3)  # spelled apart, so a grep of the tests and their .pyc finds nothing
    top = Path(__file__).parents[1]
    assert [
        p.name
        for d in (top / "src" / "doculib", top / "tests")
        for p in d.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.name not in ("migrate.py", "test_migrate.py")
        and word in p.read_text(errors="ignore")
    ] == []


def test_a_corpus_rebuild_keeps_the_decisions(tiny_corpus):
    papers, db = tiny_corpus
    k = Key("claim", "claude-opus-5-5", "p", "c")
    put(db, k, {"claim": "x"}, None, None)
    rebuild(db, papers)
    assert get(db, k) is not None


def test_costs_split_what_this_ask_paid_from_what_was_cached(tmp_path):
    db = mongo_db(tmp_path)
    old, new, never = (Key("claude", "m", "p", "c", pid, "s") for pid in ("a", "b", "z"))
    record(db, [(old, INFO, 0.5, 1.0, "answer")])  # every answer stored was a call recorded
    put(db, old, {"verdict": 1}, 1.0, 0.5)
    since = datetime.now(UTC).isoformat()
    record(db, [(new, INFO, 0.25, 1.0, "answer")])
    put(db, new, {"verdict": 2}, 1.0, 0.25)
    stored = get(db, old)["created_at"]  # the cached answer's date, for the page to show
    assert costs(db, [old, new, never], since) == {
        "model": "m",
        "usd": 0.25,
        "usd_if_uncached": 0.75,
        "calls": 1,
        "cached": 1,
        "cached_at": [stored, stored],
        "served": {"m-served": {"usd": 0.25, "calls": 1}},
    }


def test_every_call_is_counted_whatever_its_outcome(tmp_path):
    db = mongo_db(tmp_path)
    a, b = (Key("claude", "m", "p", "c", pid, "s") for pid in ("a", "b"))
    since = datetime.now(UTC).isoformat()
    record(
        db,
        [
            (a, INFO, 0.01, 1.0, "answer"),
            (b, INFO | {"stop_reason": "max_tokens"}, 0.008, 2.0, "cut_off"),
        ],
    )
    put(db, a, {"verdict": 1}, 1.0, 0.01)
    assert costs(db, [a, b], since) == {
        "model": "m",
        "usd": 0.018,
        "usd_if_uncached": 0.01,
        "calls": 2,
        "cached": 0,
        "cached_at": None,
        "served": {"m-served": {"usd": 0.018, "calls": 2}},
    }
    row = tuple(db.calls.find_one({"passage_id": "b"}, {"_id": 0}).values())
    assert row[:13] == (
        "claude",
        "m",
        "p",
        "c",
        "b",
        "s",
        "m-served",
        100,
        50,
        None,  # payer: nobody's key, as in a command-line run
        0.008,
        2.0,
        "cut_off",
    )


def test_calls_before_the_ask_are_not_this_asks(tmp_path):
    db = mongo_db(tmp_path)
    k = Key("claude", "m", "p", "c", "a", "s")
    record(db, [(k, INFO, 0.5, 1.0, "error")])
    since = datetime.now(UTC).isoformat()
    record(db, [(k, INFO, 0.25, 1.0, "answer")])
    assert costs(db, [k], since) == {
        "model": "m",
        "usd": 0.25,
        "usd_if_uncached": 0,
        "calls": 1,
        "cached": 0,
        "cached_at": None,
        "served": {"m-served": {"usd": 0.25, "calls": 1}},
    }


def test_a_fresh_answer_replaces_the_stored_one_but_a_refusal_never_does(tmp_path):
    db = mongo_db(tmp_path)
    k = Key("claude", "m", "p", "c")
    put(db, k, {"label": "supports"}, 1.0, 0.01)
    put(db, k, {"label": "neutral"}, 1.0, 0.01, replace=True)
    assert get(db, k)["response"] == {"label": "neutral"}
    put(db, k, {"refused": "bio"}, 1.0, 0.01, replace=True)
    assert get(db, k)["response"] == {"label": "neutral"}


def test_costs_split_by_the_model_that_served_each_call(tmp_path):
    db = mongo_db(tmp_path)
    a, b = (Key("claude", "m", "p", "c", pid, "s") for pid in ("a", "b"))
    since = datetime.now(UTC).isoformat()
    # b was declined by m and answered by its fallback
    record(
        db,
        [
            (a, INFO | {"served_by": "m"}, 0.5, 1.0, "answer"),
            (b, INFO | {"served_by": "fallback"}, 0.25, 1.0, "answer"),
        ],
    )
    assert costs(db, [a, b], since)["served"] == {
        "m": {"usd": 0.5, "calls": 1},
        "fallback": {"usd": 0.25, "calls": 1},
    }
