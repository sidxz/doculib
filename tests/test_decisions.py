from dataclasses import replace
from datetime import UTC, datetime

from doculib.db import rebuild
from doculib.decisions import Key, costs, get, open_decisions, put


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
    put(con, old, {"verdict": 1}, 1.0, 0.5)
    since = datetime.now(UTC).isoformat()
    put(con, new, {"verdict": 2}, 1.0, 0.25)
    assert costs(con, [old, new, never], since) == {
        "usd": 0.25, "usd_if_uncached": 0.75, "calls": 1, "cached": 1}
