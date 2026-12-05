from dataclasses import replace
from datetime import UTC, datetime

from doculib.db import rebuild
from doculib.decisions import Key, costs, get, open_decisions, put, record

INFO = {"input_tokens": 100, "output_tokens": 50, "served_by": "m-served",
        "stop_reason": "end_turn", "refusal": None}


def test_a_decision_is_found_only_under_its_whole_key(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    k = Key("jev", "typesafe/jev-1.13", "p1", "c1", "PMID111:2-4", "s1")
    put(con, k, {"relevant": 0.9}, 0.2, 0.0001)
    assert get(con, k)["response"] == {"relevant": 0.9}
    for other in (replace(k, passage_sha="s2"), replace(k, prompt_sha="p2"), replace(k, model="m")):
        assert get(con, other) is None
    put(con, k, {"relevant": 0.1}, 0.2, 0.0001)      # a rerun cannot change a cached answer
    assert get(con, k)["response"] == {"relevant": 0.9}


def test_a_refusal_is_stored_as_an_outcome(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    k = Key("claude", "claude-opus-5-5", "p", "c", "PMID111:2-4", "s")
    put(con, k, {"refused": "bio"}, 1.0, 0.01)
    assert get(con, k)["response"] == {"refused": "bio"}
    put(con, k, {"verdict": {"label": "neutral"}}, 2.0, 0.02)   # the fallback answered
    assert get(con, k)["response"] == {"verdict": {"label": "neutral"}}
    put(con, k, {"refused": "bio"}, 1.0, 0.01)                  # never the other way round
    assert get(con, k)["response"] == {"verdict": {"label": "neutral"}}


def test_a_corpus_rebuild_keeps_the_decisions(tiny_corpus):
    papers, db = tiny_corpus
    k = Key("claim", "claude-opus-5-5", "p", "c")
    put(open_decisions(db), k, {"claim": "x"}, None, None)
    rebuild(db, papers)
    assert get(open_decisions(db), k) is not None


def test_costs_split_what_this_ask_paid_from_what_was_cached(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    old, new, never = (Key("claude", "m", "p", "c", pid, "s") for pid in ("a", "b", "z"))
    with con:  # every answer stored was a call recorded
        record(con, [(old, INFO, 0.5, 1.0, "answer")])
    put(con, old, {"verdict": 1}, 1.0, 0.5)
    since = datetime.now(UTC).isoformat()
    with con:
        record(con, [(new, INFO, 0.25, 1.0, "answer")])
    put(con, new, {"verdict": 2}, 1.0, 0.25)
    stored = get(con, old)["created_at"]  # the cached answer's date, for the page to show
    assert costs(con, [old, new, never], since) == {
        "model": "m", "usd": 0.25, "usd_if_uncached": 0.75, "calls": 1, "cached": 1,
        "cached_at": [stored, stored], "served": {"m-served": {"usd": 0.25, "calls": 1}}}


def test_every_call_is_counted_whatever_its_outcome(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    a, b = (Key("claude", "m", "p", "c", pid, "s") for pid in ("a", "b"))
    since = datetime.now(UTC).isoformat()
    with con:
        record(con, [(a, INFO, 0.01, 1.0, "answer"),
                     (b, INFO | {"stop_reason": "max_tokens"}, 0.008, 2.0, "cut_off")])
    put(con, a, {"verdict": 1}, 1.0, 0.01)
    assert costs(con, [a, b], since) == {
        "model": "m", "usd": 0.018, "usd_if_uncached": 0.01, "calls": 2, "cached": 0,
        "cached_at": None, "served": {"m-served": {"usd": 0.018, "calls": 2}}}
    row = con.execute("SELECT * FROM calls WHERE passage_id = 'b'").fetchone()
    assert row[:12] == ("claude", "m", "p", "c", "b", "s", "m-served", 100, 50, 0.008, 2.0,
                        "cut_off")


def test_calls_before_the_ask_are_not_this_asks(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    k = Key("claude", "m", "p", "c", "a", "s")
    with con:
        record(con, [(k, INFO, 0.5, 1.0, "error")])
    since = datetime.now(UTC).isoformat()
    with con:
        record(con, [(k, INFO, 0.25, 1.0, "answer")])
    assert costs(con, [k], since) == {"model": "m", "usd": 0.25, "usd_if_uncached": 0, "calls": 1,
                                      "cached": 0, "cached_at": None,
                                      "served": {"m-served": {"usd": 0.25, "calls": 1}}}



def test_a_fresh_answer_replaces_the_stored_one_but_a_refusal_never_does(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    k = Key("claude", "m", "p", "c")
    put(con, k, {"label": "supports"}, 1.0, 0.01)
    put(con, k, {"label": "neutral"}, 1.0, 0.01, replace=True)
    assert get(con, k)["response"] == {"label": "neutral"}
    put(con, k, {"refused": "bio"}, 1.0, 0.01, replace=True)
    assert get(con, k)["response"] == {"label": "neutral"}


def test_costs_split_by_the_model_that_served_each_call(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    a, b = (Key("claude", "m", "p", "c", pid, "s") for pid in ("a", "b"))
    since = datetime.now(UTC).isoformat()
    with con:  # b was declined by m and answered by its fallback
        record(con, [(a, INFO | {"served_by": "m"}, 0.5, 1.0, "answer"),
                     (b, INFO | {"served_by": "fallback"}, 0.25, 1.0, "answer")])
    assert costs(con, [a, b], since)["served"] == {"m": {"usd": 0.5, "calls": 1},
                                                   "fallback": {"usd": 0.25, "calls": 1}}
