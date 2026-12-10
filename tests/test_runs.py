import json

import pytest
from conftest import VIEWER, FakeClaude, answer
from fastapi.testclient import TestClient
from test_review import REQ as REVIEW_REQ
from test_review import REVIEWED, openai
from test_summary import INFO, SOURCE, FakeStream
from test_summary import REQ as SUMMARY_REQ

from doculib import runs
from doculib.decisions import sha
from doculib.summary import SummaryRequest
from doculib.web.site import Site

ASK = {"claim": "Is DnaN a target in non-replicating M. tuberculosis?"}


def test_a_run_is_recorded_from_its_first_line_to_its_answer(claims_app, tiny_corpus):
    _, db = tiny_corpus
    r = TestClient(claims_app()).post(
        "/v1/claims/support/stream", json=ASK | {"include_context": True}
    )
    events = [json.loads(x) for x in r.text.splitlines()]
    assert events[0]["event"] == "run"
    run_id, answer_ = events[0]["id"], events[-1]["response"]
    assert answer_["id"] == run_id and answer_["supports"][0]["context"]
    rec = db.runs.find_one({"_id": run_id})
    assert (rec["status"], rec["streamed"], rec["viewer"]) == ("done", True, VIEWER)
    assert rec["request"]["claim"] == ASK["claim"]
    assert (rec["request"]["claim_model"], rec["request"]["judge_model"]) == (
        "claude-opus-5-5",
        "gpt-6-luna",
    )  # the server's, filled in
    assert rec["typed_claim"] == answer_["typed_claim"] and rec["query"]
    assert rec["retrieved"] == [
        {
            "passage_id": "PMID111:2-4",
            "paper_id": "PMID111",
            "score": 0.5,
            "relevant": 0.9,
            "dropped": False,
        }
    ]
    assert rec["response"]["supports"][0]["context"] is None  # its passage id finds the text
    assert rec["response"]["counts"] == answer_["counts"]
    assert rec["finished_at"] >= rec["started_at"]


@pytest.mark.parametrize("path", ["/v1/claims/support", "/v1/claims/support/stream"])
def test_a_failed_run_is_recorded_with_why(claims_app, tiny_corpus, path):
    _, db = tiny_corpus
    TestClient(claims_app(call=FakeClaude(answer, refusal="bio"))).post(path, json=ASK)
    [rec] = db.runs.find()
    assert (rec["status"], rec["error"]["status"], rec["error"]["type"]) == (
        "error",
        422,
        "ClaimError",
    )
    assert rec["streamed"] == path.endswith("stream")


def test_a_summary_and_a_review_join_only_the_viewers_own_run(claims_app, tiny_corpus):
    _, db = tiny_corpus
    run_id = runs.start(db, "0000-0001-5109-3700", ASK, streamed=True)  # another viewer's
    c = TestClient(
        claims_app(
            site=Site(),
            call=openai([json.dumps(REVIEWED)])[0],
            stream_call=FakeStream("Yes\n\nSupported by ", "[1].", INFO),
        )
    )
    summary = SUMMARY_REQ | {"sources": [SOURCE | {"passage_id": "PMID111:2-4"}], "run_id": run_id}
    assert c.post("/v1/claims/summarize", json=summary).status_code == 200
    assert c.post("/v1/claims/review", json=REVIEW_REQ | {"run_id": run_id}).status_code == 200
    rec = db.runs.find_one({"_id": run_id})
    assert rec["summaries"] == [] and rec["reviews"] == []


def test_a_summary_and_a_review_join_their_run(claims_app, tiny_corpus):
    _, db = tiny_corpus
    run_id = runs.start(db, VIEWER, ASK, streamed=True)
    c = TestClient(
        claims_app(
            site=Site(),
            call=openai([json.dumps(REVIEWED)])[0],
            stream_call=FakeStream("Yes\n\nSupported by ", "[1].", INFO),
        )
    )
    summary = SUMMARY_REQ | {"sources": [SOURCE | {"passage_id": "PMID111:2-4"}], "run_id": run_id}
    assert c.post("/v1/claims/summarize", json=summary).status_code == 200
    assert c.post("/v1/claims/review", json=REVIEW_REQ | {"run_id": run_id}).status_code == 200
    assert c.post("/v1/claims/review", json=REVIEW_REQ | {"run_id": "nope"}).status_code == 422
    rec = db.runs.find_one({"_id": run_id})
    [s], [v] = rec["summaries"], rec["reviews"]
    assert (s["outcome"], s["label"], s["text"]) == ("answer", "Yes", "Supported by [1].")
    assert s["sources"] == [{"n": 1, "side": "supports", "passage_id": "PMID111:2-4"}]
    assert (v["outcome"], v["verdict"], v["request"]["web"]) == ("answer", "Caution", True)
    # neither the run nor the passage ids are in the summary's cache key
    assert db.decisions.find_one({"stage": "summary"})["claim_sha"] == sha(
        SummaryRequest(**SUMMARY_REQ).model_dump_json()
    )


def test_the_viewers_answered_runs_come_back_with_their_summary_and_review(claims_app, tiny_corpus):
    _, db = tiny_corpus
    asked = TestClient(claims_app()).post("/v1/claims/support/stream", json=ASK).text
    run_id = json.loads(asked.splitlines()[0])["id"]
    runs.start(db, VIEWER, ASK, streamed=True)  # still running: not listed
    c = TestClient(
        claims_app(
            call=openai([json.dumps(REVIEWED)])[0],
            stream_call=FakeStream("Yes\n\nSupported by ", "[1].", INFO),
        )
    )
    summary = SUMMARY_REQ | {"sources": [SOURCE | {"passage_id": "PMID111:2-4"}], "run_id": run_id}
    c.post("/v1/claims/summarize", json=summary)
    c.post("/v1/claims/review", json=REVIEW_REQ | {"run_id": run_id})
    [entry] = c.get("/v1/runs").json()["runs"]
    assert (entry["id"], entry["claim"]) == (run_id, ASK["claim"])
    assert c.get("/v1/runs", params={"q": " dnan "}).json()["runs"] == [entry]
    assert c.get("/v1/runs", params={"q": "DnaN.*("}).json() == {"runs": []}  # text, not a pattern
    past = c.get(f"/v1/runs/{run_id}").json()
    assert past["response"]["id"] == run_id and past["response"]["supports"][0]["context"]
    assert (past["summary"]["label"], past["summary"]["text"]) == ("Yes", "Supported by [1].")
    assert past["review"]["verdict"] == "Caution"
    pdf = c.get(f"/v1/runs/{run_id}/pdf")
    assert pdf.headers["content-type"] == "application/pdf" and pdf.content.startswith(b"%PDF")
    assert pdf.headers["content-disposition"] == (
        'attachment; filename="doculib-is-dnan-a-target-in-non-replicating-m-tuberculosis.pdf"'
    )
    db.runs.update_one({"_id": run_id}, {"$set": {"viewer": "0000-0001-5109-3700"}})
    assert c.get(f"/v1/runs/{run_id}").status_code == 404  # another viewer's
    assert c.get(f"/v1/runs/{run_id}/pdf").status_code == 404
    assert c.get("/v1/runs").json() == {"runs": []}
