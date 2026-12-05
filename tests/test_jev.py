import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from conftest import CLAIM, HIT

from doculib.config import NEIGHBOUR
from doculib.decisions import open_decisions
from doculib.jev import QUESTIONS, jev_all, normalize
from doculib.retrieve import candidates

FIXTURE = Path(__file__).parent / "fixtures" / "jev.json"


@pytest.fixture
def setup(tiny_corpus, monkeypatch):
    papers, db = tiny_corpus
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("doculib.jev.time.sleep", lambda s: None)
    return open_decisions(db), candidates([HIT], "personal", db, papers)


def serve(reply, status=200):
    """A Jev stand-in that records each request body and answers `reply`."""
    sent = []

    def handler(request):
        sent.append(json.loads(request.content) | {"_auth": request.headers.get("authorization")})
        return httpx.Response(status, json=reply)

    return httpx.Client(transport=httpx.MockTransport(handler)), sent


def test_the_request_carries_every_question_the_definition_and_the_exclusion(setup):
    con, cands = setup
    http, sent = serve(json.loads(FIXTURE.read_text()))
    jev_all(con, http, CLAIM, cands)
    body = sent[0]
    assert body["model"] == "typesafe/jev-1.13" and set(body["questions"]) == set(QUESTIONS)
    assert NEIGHBOUR in body["questions"]["relevant"]["instructions"]
    assert "EXCLUSIONS: caseum or a caseum surrogate" in body["state"] and "Two." in body["state"]
    assert body["_auth"] == "Bearer test-key"


def test_normalize_reads_the_score_the_choices_and_the_served_model():
    d = normalize(json.loads(FIXTURE.read_text()))
    assert (d.relevant, d.stance, d.meets_conditions) == (0.91, "refutes", "no")
    assert d.stance_p["refutes"] == 0.8 and d.served_model == "typesafe/jev-1.13-20260917"


def test_a_refused_relevance_answer_keeps_the_passage_and_caches_nothing(setup):
    con, cands = setup
    reply = json.loads(FIXTURE.read_text())
    reply["answers"]["relevant"] = {"type": "refusal"}
    reply["answers"]["stance"] = {"type": "refusal"}
    http, _ = serve(reply)
    assert jev_all(con, http, CLAIM, cands) == {"PMID111:2-4": None}
    assert con.execute("SELECT count(*) FROM decisions").fetchone()[0] == 0


def test_a_server_error_is_retried_then_the_passage_is_kept(setup):
    con, cands = setup
    http, calls = serve({"error": "busy"}, status=503)
    assert jev_all(con, http, CLAIM, cands, tries=5) == {"PMID111:2-4": None} and len(calls) == 5


def test_a_second_run_asks_jev_nothing(setup):
    con, cands = setup
    http, calls = serve(json.loads(FIXTURE.read_text()))
    first = jev_all(con, http, CLAIM, cands)
    assert jev_all(con, http, CLAIM, cands) == first and len(calls) == 1
    row = con.execute("SELECT cost_usd FROM decisions WHERE stage = 'jev'").fetchone()
    assert row[0] == 0.00004


def test_jev_calls_are_recorded(setup):
    con, cands = setup
    reply = json.loads(FIXTURE.read_text())
    jev_all(con, serve(reply)[0], CLAIM, cands)
    reply["answers"]["relevant"] = {"type": "refusal"}  # paid for, though it decides nothing
    jev_all(con, serve(reply)[0], CLAIM, [replace(cands[0], sha="changed")])
    jev_all(con, serve({"error": "busy"}, status=503)[0], CLAIM,
            [replace(cands[0], sha="down")], tries=1)  # no reply, no usage: nothing to record
    served = ("typesafe/jev-1.13-20260917", 900, 200, 0.00004)
    assert con.execute("SELECT stage, served_by, input_tokens, output_tokens, cost_usd, outcome"
                       " FROM calls ORDER BY rowid").fetchall() == [
        ("jev", *served, "answer"), ("jev", *served, "malformed")]


def test_a_missing_key_fails_before_any_call(setup, monkeypatch):
    con, cands = setup
    monkeypatch.delenv("OPENROUTER_API_KEY")
    http, calls = serve(json.loads(FIXTURE.read_text()))
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        jev_all(con, http, CLAIM, cands)
    assert calls == []


def test_a_malformed_answer_keeps_the_passage_instead_of_crashing(setup):
    con, cands = setup
    reply = json.loads(FIXTURE.read_text())
    reply["answers"]["stance"] = {"type": "choice", "choice": None, "probabilities": None}
    http, _ = serve(reply)
    assert jev_all(con, http, CLAIM, cands) == {"PMID111:2-4": None}


def test_one_bad_passage_does_not_discard_the_others_answers(setup, monkeypatch):
    con, cands = setup
    good = cands[0]
    bad = replace(good, passage_id="PMID111:9-9", sha="other")
    http, _ = serve(json.loads(FIXTURE.read_text()))
    monkeypatch.setattr("doculib.jev.state_text",
                        lambda claim, c: 1 / 0 if c.passage_id.endswith("9-9") else "s")
    out = jev_all(con, http, CLAIM, [good, bad], workers=2)
    assert out[bad.passage_id] is None and out[good.passage_id] is not None
    assert con.execute("SELECT count(*) FROM decisions").fetchone()[0] == 1
