import json
import sqlite3
import threading

import pytest
from conftest import REC, FakeClaude, answer, corpus, hits_on, verdict_calls
from fastapi.testclient import TestClient

from doculib import api
from doculib.decisions import open_decisions

ASK = {"claim": "Is DnaN a target in non-replicating M. tuberculosis?"}
LISTS = ("supports", "refutes", "near_misses", "provisional")


def lines(c: TestClient, body: dict) -> list[dict]:
    r = c.post("/claims/support/stream", json=body)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(x) for x in r.text.splitlines()]


@pytest.fixture
def opened(monkeypatch):
    """(keyword arguments, connection) for each connection a claims endpoint opens."""
    seen = []

    def spy(*a, **kw):
        seen.append((kw, open_decisions(*a, **kw)))
        return seen[-1][1]

    monkeypatch.setattr("doculib.api.open_decisions", spy)
    return seen


def test_support_returns_ranked_evidence_with_cost_and_gate(claims_app):
    r = TestClient(claims_app()).post("/claims/support", json=ASK).json()
    assert set(r) == {"id", "object", "claim", "typed_claim", "edition", "model_version", "gate",
                      "counts", *LISTS, "timing_ms", "cost"}
    assert (r["object"], r["claim"], r["edition"]) == ("claim_evidence", ASK["claim"], "personal")
    assert set(r["typed_claim"]) == {"claim", "is_question", "entities", "organism", "conditions",
                                     "exclusions"}
    e = r["supports"][0]
    assert (e["evidence"], e["evidence_lines"], e["lines"], e["context"]) == (
        "Two.", [3], [2, 4], None)
    assert (e["decided_by"], e["strength"], e["evidence_kind"], e["entity_match"]) == (
        "claude", "strong", "own_data", "yes")
    assert (e["paper"]["authors"], e["paper"]["id"]) == ([], "PMID111")
    assert set(r["counts"]) == {"retrieved", "dropped", *LISTS, "neutral", "refused", "jev_failed",
                                "claude_failed", "supports_retracted", "refutes_retracted"}
    assert r["counts"]["retrieved"] == 1
    assert r["gate"] == {"threshold": 0.67, "validated": False, "dropped": 0}
    assert r["cost"]["usd"] > 0
    assert set(r["timing_ms"]) == {"claim", "search", "jev", "judge", "total"}


def test_include_context_returns_the_passage(claims_app):
    r = TestClient(claims_app()).post("/claims/support", json=ASK | {"include_context": True})
    assert r.json()["supports"][0]["context"] == ["BACKGROUND: One.", "Two.", "RESULTS: Three."]


def test_a_second_ask_costs_nothing_and_answers_the_same(claims_app):
    c = TestClient(claims_app())
    first, second = (c.post("/claims/support", json=ASK).json() for _ in range(2))
    assert [second[k] for k in LISTS] == [first[k] for k in LISTS]
    assert second["cost"]["usd"] == 0 and second["cost"]["usd_if_uncached"] == first["cost"]["usd"]
    assert second["id"] != first["id"]


def test_the_stream_ends_with_the_same_answer(claims_app, opened):
    c = TestClient(claims_app())
    events = lines(c, ASK)
    assert [kw for kw, _ in opened] == [{"check_same_thread": False}]
    assert [e["event"] for e in events] == ["claim", "provisional", "verdict", "done"]
    assert events[2]["item"]["evidence"] == "Two."
    assert (events[2]["bucket"], events[2]["passage_id"]) == ("supports", "PMID111:2-4")
    streamed, plain = events[-1]["response"], c.post("/claims/support", json=ASK).json()
    for r in (streamed, plain):
        del r["id"], r["timing_ms"], r["cost"]
    assert streamed == plain


def test_nothing_retrieved_is_an_empty_answer(claims_app):
    r = TestClient(claims_app()).post("/claims/support", json=ASK | {"edition": "public"}).json()
    assert [r[k] for k in LISTS] == [[], [], [], []]
    assert set(r["counts"].values()) == {0}
    by_stage = r["cost"]["by_stage"]
    assert by_stage["jev"]["calls"] == 0
    assert by_stage["claim"]["calls"] + by_stage["claim"]["cached"] == 1


def test_a_refused_claim_is_a_422_and_an_error_event(claims_app):
    c = TestClient(claims_app(call=FakeClaude(answer, refusal="bio")))
    r = c.post("/claims/support", json=ASK)
    assert r.status_code == 422 and "refused" in r.json()["detail"]
    [event] = lines(c, ASK)
    assert (event["event"], event["status"]) == ("error", 422) and "refused" in event["detail"]


def test_a_missing_key_is_a_503(claims_app, monkeypatch):
    c = TestClient(claims_app())
    monkeypatch.delenv("OPENROUTER_API_KEY")
    r = c.post("/claims/support", json=ASK)
    assert r.status_code == 503 and "OPENROUTER_API_KEY" in r.json()["detail"]
    events = lines(c, ASK)
    assert [e["event"] for e in events] == ["claim", "error"] and events[1]["status"] == 503


def test_bad_requests_are_rejected_before_any_call(claims_app):
    fake = FakeClaude(answer)
    c = TestClient(claims_app(call=fake))
    for bad in ({"claim": "ab"}, {"claim": "x" * 591}, ASK | {"limit": 0},
                ASK | {"edition": "secret"}):
        for path in ("/claims/support", "/claims/support/stream"):
            assert c.post(path, json=bad).status_code == 422
    assert fake.calls == []


def test_limit_cuts_the_lists_but_not_the_counts(claims_app, tmp_path):
    papers, db = corpus(tmp_path / "two", REC, REC | {"pmid": 222})
    app = claims_app(search_fn=lambda q, e, n: hits_on(111, 222), db_path=db, root=papers)
    r = TestClient(app).post("/claims/support", json=ASK | {"limit": 1}).json()
    assert len(r["supports"]) == 1 and r["counts"]["supports"] == 2



def test_any_other_failure_is_a_500_error_event_that_says_nothing_of_it(claims_app, opened,
                                                                        caplog):
    def search(q, edition, limit):
        raise Exception("boom")  # noqa: TRY002 - any failure outside the four mapped classes

    events = lines(TestClient(claims_app(search_fn=search)), ASK)
    assert [e["event"] for e in events] == ["claim", "error"]
    assert events[-1] == {"event": "error", "status": 500,
                          "detail": "internal error; see the server log"}
    assert "boom" not in json.dumps(events) and "boom" in caplog.text
    [(_, con)] = opened
    with pytest.raises(sqlite3.ProgrammingError):
        con.execute("SELECT 1")


def test_a_reader_going_away_returns_at_once_and_still_keeps_what_was_paid_for(three_passages):
    papers, db, run = three_passages
    in_flight, release, finished = threading.Event(), threading.Event(), threading.Event()

    def held(p):  # the second verdict is asked, then held until the test lets it go
        if len(verdict_calls(fake)) == 2:
            in_flight.set()
            release.wait(5)
            finished.set()
        return answer(p)

    fake, con = FakeClaude(held), open_decisions(db, check_same_thread=False)
    out = api.support_lines(run(fake, con), con, api.SupportRequest(**ASK), papers)
    assert next(x for x in map(json.loads, out) if x["event"] == "verdict")
    assert in_flight.wait(5)
    out.close()
    assert not finished.is_set()                          # close() did not wait for the call
    [cleanup] = [t for t in threading.enumerate() if t.name == api.CLEANUP]
    assert not cleanup.daemon                             # what was paid for outlives a shutdown
    release.set()
    cleanup.join(5)
    assert not cleanup.is_alive()
    with pytest.raises(sqlite3.ProgrammingError):
        con.execute("SELECT 1")
    check = open_decisions(db)
    stored = check.execute("SELECT count(*) FROM decisions WHERE stage = 'claude'").fetchone()[0]
    check.close()
    assert stored == len(verdict_calls(fake)) >= 2
