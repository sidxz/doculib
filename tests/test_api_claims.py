import json
import threading
from functools import partial
from types import SimpleNamespace as NS

import anthropic
import httpx
import httpx2
import openai
import pytest
from conftest import (
    BODY_HIT,
    CLAIM,
    REC,
    TEST,
    VERDICT,
    VIEWER,
    FakeClaude,
    answer,
    corpus,
    hits_on,
    jev_reply,
    keeping_jev,
    verdict_calls,
)
from fastapi import Request
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from doculib.claims import claim_sha, parse_claim
from doculib.llm import ModelError, make_call
from doculib.web import streams
from doculib.web.answers import SupportRequest

ASK = {"claim": "Is DnaN a target in non-replicating M. tuberculosis?"}
LISTS = ("supports", "refutes", "near_misses", "neutral", "provisional")


def lines(c: TestClient, body: dict) -> list[dict]:
    """The stream's lines after the first, which names the run (tests/test_runs.py)."""
    r = c.post("/v1/claims/support/stream", json=body)
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/x-ndjson")
    run, *events = [json.loads(x) for x in r.text.splitlines()]
    assert run["event"] == "run"
    return events


def test_every_call_an_ask_pays_for_names_who_asked(claims_app, tiny_corpus):
    _, db = tiny_corpus
    lines(TestClient(claims_app()), ASK)
    paid = {(c["stage"], c.get("payer")) for c in db.calls.find()}
    assert paid == {("claim", VIEWER), ("jev", VIEWER), ("claude", VIEWER)}


def jev_answering(**choices) -> httpx.Client:
    """A Jev that keeps every passage and gives `choices` (question -> option) for the rest."""
    reply = jev_reply(0.9)
    for q, choice in choices.items():
        reply["answers"][q]["choice"] = choice
    return httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=reply)))


def refusing_verdicts(claims_app, db, claim=CLAIM, **jev):
    """claims_app with the claim already typed as `claim` and every verdict refused."""
    parse_claim(db, FakeClaude(partial(answer, claim=claim)), ASK["claim"])
    return claims_app(call=FakeClaude(answer, refusal="bio"), http=jev_answering(**jev))


def test_support_returns_ranked_evidence_with_cost_and_gate(claims_app):
    r = TestClient(claims_app()).post("/v1/claims/support", json=ASK).json()
    assert set(r) == {
        "id",
        "object",
        "claim",
        "typed_claim",
        "edition",
        "model_version",
        "models",
        "gate",
        "counts",
        *LISTS,
        "timing_ms",
        "cost",
    }
    assert (r["object"], r["claim"], r["edition"]) == ("claim_evidence", ASK["claim"], "personal")
    assert set(r["typed_claim"]) == {
        "claim",
        "is_question",
        "entities",
        "organism",
        "conditions",
        "exclusions",
    }
    e = r["supports"][0]
    assert (e["evidence"], e["evidence_lines"], e["lines"], e["context"]) == (
        "Two.",
        [3],
        [2, 4],
        None,
    )
    assert (e["decided_by"], e["strength"], e["evidence_kind"], e["entity_match"]) == (
        "claude",
        "strong",
        "own_data",
        "yes",
    )
    assert (e["paper"]["authors"], e["paper"]["id"]) == ([], "PMID111")
    assert set(r["counts"]) == {
        "retrieved",
        "dropped",
        *LISTS,
        "neutral",
        "refused",
        "jev_failed",
        "claude_failed",
        "supports_retracted",
        "refutes_retracted",
    }
    assert r["counts"]["retrieved"] == 1
    assert r["gate"] == {"threshold": 0.67, "validated": False, "dropped": 0}
    assert r["cost"]["usd"] > 0
    assert set(r["timing_ms"]) == {"claim", "search", "jev", "judge", "total"}


def test_the_answer_names_the_model_of_each_step(claims_app):
    r = TestClient(claims_app()).post("/v1/claims/support", json=ASK).json()
    assert r["model_version"] == "gpt-6-luna"
    assert r["models"] == {
        "claim": "claude-opus-5-5",
        "judge": "gpt-6-luna",
        "summary": "claude-opus-5-5",
    }


def test_a_request_chooses_its_claim_and_judge_models(claims_app):
    fake = FakeClaude(answer)
    r = TestClient(claims_app(call=fake)).post(
        "/v1/claims/support",
        json=ASK | {"claim_model": "claude-haiku-5-5", "judge_model": "gpt-6-luna"},
    )
    assert r.status_code == 200
    assert [p["model"] for p in fake.calls if p not in verdict_calls(fake)] == ["claude-haiku-5-5"]
    assert {p["model"] for p in verdict_calls(fake)} == {"gpt-6-luna"}
    assert r.json()["model_version"] == "gpt-6-luna"
    assert r.json()["models"] == {
        "claim": "claude-haiku-5-5",
        "judge": "gpt-6-luna",
        "summary": "claude-opus-5-5",
    }


@pytest.mark.parametrize("field", ["claim_model", "judge_model"])
def test_a_model_doculib_cannot_run_is_refused_before_any_call(claims_app, field):
    fake = FakeClaude(answer)
    r = TestClient(claims_app(call=fake)).post(
        "/v1/claims/support", json=ASK | {field: "gpt-9-mega"}
    )
    assert r.status_code == 422 and "cannot run gpt-9-mega" in r.text and fake.calls == []


def test_a_model_its_step_does_not_offer_is_refused(claims_app):
    fake = FakeClaude(answer)
    r = TestClient(claims_app(call=fake)).post(
        "/v1/claims/support", json=ASK | {"judge_model": "gpt-6.2-astra"}
    )
    assert r.status_code == 422 and "cannot run gpt-6.2-astra for the judge" in r.text
    assert fake.calls == []


def test_the_models_a_page_may_choose_are_listed(claims_app):
    r = TestClient(claims_app()).get("/v1/models").json()
    assert {m["id"] for m in r["models"]} == {
        "claude-opus-5-5",
        "claude-haiku-5-5",
        "gpt-6-luna",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gemini-4-argon",
        "gemini-4-neon",
        "ergo-1.0",
        "gemini-4-hydrogen",
        "mistral-large-4-0",
        "command-a-plus",
    }
    assert r["steps"]["judge"][-3:] == ["gpt-6.2-sol", "gpt-6.1-terra", "command-a-plus"]
    only_openrouter = [
        "gemini-4-argon",
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "ergo-1.0",
        "mistral-large-4-0",
        "command-a-plus",
    ]
    assert r["steps"]["summary"][-8:] == ["gpt-6.2-astra", "gpt-6.2-sol", *only_openrouter]
    assert r["steps"]["claim"][-6:] == only_openrouter
    assert "gpt-6.2-astra" not in r["steps"]["judge"] + r["steps"]["claim"]
    assert set(only_openrouter) & set(r["steps"]["judge"]) == {"command-a-plus"}
    assert not set(only_openrouter) & set(r["steps"]["review"])
    assert {"id": "gpt-6-luna", "usd_per_million": {"input": 0.10, "output": 0.50}} in r["models"]
    assert r["defaults"] == {
        "claim": "claude-opus-5-5",
        "judge": "gpt-6-luna",
        "summary": "claude-opus-5-5",
        "review": "gpt-6.2-sol",
        "jev_threshold": 0.67,
    }
    assert r["steps"]["review"] == [
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "claude-opus-5-5",
        "claude-haiku-5-5",
    ]


def test_an_all_openai_server_makes_no_anthropic_call(claims_app, monkeypatch):
    luna, asked = "gpt-6-luna", []
    all_luna = TEST.model_copy(
        update={"judge_model": luna, "claim_model": luna, "summary_model": luna}
    )

    def create(**kw):  # OpenAI's Responses API: the claim typed, every passage supporting
        asked.append(kw["model"])
        out = (
            CLAIM.model_dump_json()
            if kw["text"]["format"]["name"] == "Claim"
            else json.dumps(VERDICT)
        )
        return NS(
            model=kw["model"],
            status="completed",
            incomplete_details=None,
            error=None,
            output=[NS(type="message", phase=None, content=[NS(type="output_text", text=out)])],
            usage=NS(input_tokens=100, output_tokens=50),
        )

    def no_anthropic(base_url, key):
        raise AssertionError("an Anthropic client was built")

    call = make_call(
        "openai", "k", anthropic=no_anthropic, openai=lambda b, k: NS(responses=NS(create=create))
    )
    r = TestClient(claims_app(call=call, settings=all_luna)).post("/v1/claims/support", json=ASK)
    assert r.status_code == 200
    body = r.json()
    assert body["counts"]["supports"] == 1 and body["counts"]["claude_failed"] == 0
    assert body["models"] == {"claim": luna, "judge": luna, "summary": luna}
    assert asked == [luna, luna]  # the claim, then the one verdict


def test_include_context_returns_the_passage(claims_app):
    r = TestClient(claims_app()).post("/v1/claims/support", json=ASK | {"include_context": True})
    assert r.json()["supports"][0]["context"] == ["BACKGROUND: One.", "Two.", "RESULTS: Three."]


def test_a_second_ask_costs_nothing_and_answers_the_same(claims_app):
    c = TestClient(claims_app())
    first, second = (c.post("/v1/claims/support", json=ASK).json() for _ in range(2))
    assert [second[k] for k in LISTS] == [first[k] for k in LISTS]
    assert second["cost"]["usd"] == 0 and second["cost"]["usd_if_uncached"] == first["cost"]["usd"]
    assert second["id"] != first["id"]


def test_the_stream_ends_with_the_same_answer(claims_app):
    c = TestClient(claims_app())
    events = lines(c, ASK)
    assert [e["event"] for e in events] == ["claim", "provisional", "verdict", "done"]
    assert events[2]["item"]["evidence"] == "Two."
    assert (events[2]["bucket"], events[2]["passage_id"]) == ("supports", "PMID111:2-4")
    streamed, plain = events[-1]["response"], c.post("/v1/claims/support", json=ASK).json()
    for r in (streamed, plain):
        del r["id"], r["timing_ms"], r["cost"]
    assert streamed == plain


def test_nothing_retrieved_is_an_empty_answer(claims_app):
    r = TestClient(claims_app()).post("/v1/claims/support", json=ASK | {"edition": "public"}).json()
    assert [r[k] for k in LISTS] == [[]] * len(LISTS)
    assert set(r["counts"].values()) == {0}
    by_stage = r["cost"]["by_stage"]
    assert by_stage["jev"]["calls"] == 0
    assert by_stage["claim"]["calls"] + by_stage["claim"]["cached"] == 1


def test_a_refused_claim_is_a_422_and_an_error_event(claims_app):
    c = TestClient(claims_app(call=FakeClaude(answer, refusal="bio")))
    r = c.post("/v1/claims/support", json=ASK)
    assert r.status_code == 422 and "refused" in r.json()["detail"]
    [event] = lines(c, ASK)
    assert (event["event"], event["status"]) == ("error", 422) and "refused" in event["detail"]


def test_a_model_service_failure_is_a_502_and_an_error_event(claims_app):
    def failing(p):
        raise ModelError("RateLimitError: slow down")

    c = TestClient(claims_app(call=failing))
    r = c.post("/v1/claims/support", json=ASK)
    assert r.status_code == 502 and "RateLimitError" in r.json()["detail"]
    [event] = lines(c, ASK)
    assert (event["event"], event["status"]) == ("error", 502)


def test_bad_requests_are_rejected_before_any_call(claims_app):
    fake = FakeClaude(answer)
    c = TestClient(claims_app(call=fake))
    for bad in (
        {"claim": "ab"},
        {"claim": "x" * 591},
        ASK | {"limit": 0},
        ASK | {"edition": "secret"},
    ):
        for path in ("/v1/claims/support", "/v1/claims/support/stream"):
            assert c.post(path, json=bad).status_code == 422
    assert fake.calls == []


def test_limit_cuts_the_lists_but_not_the_counts(claims_app, tmp_path):
    papers, db = corpus(tmp_path / "two", REC, REC | {"pmid": 222})
    app = claims_app(search_fn=lambda q, e, n, v: hits_on(111, 222), db=db, root=papers)
    r = TestClient(app).post("/v1/claims/support", json=ASK | {"limit": 1}).json()
    assert len(r["supports"]) == 1 and r["counts"]["supports"] == 2


def test_any_other_failure_is_a_500_error_event_that_says_nothing_of_it(claims_app, caplog):
    def search(q, edition, limit, viewer):
        raise Exception("boom")  # any failure outside the mapped classes

    events = lines(TestClient(claims_app(search_fn=search)), ASK)
    assert [e["event"] for e in events] == ["claim", "error"]
    assert events[-1] == {
        "event": "error",
        "status": 500,
        "detail": "internal error; see the server log",
    }
    assert "boom" not in json.dumps(events) + caplog.text and "claims stream failed" in caplog.text


def test_a_reader_going_away_returns_at_once_and_still_keeps_what_was_paid_for(three_passages):
    papers, db, run = three_passages
    in_flight, release, finished = threading.Event(), threading.Event(), threading.Event()

    def held(p):  # the second verdict is asked, then held until the test lets it go
        if len(verdict_calls(fake)) == 2:
            in_flight.set()
            release.wait(5)
            finished.set()
        return answer(p)

    fake = FakeClaude(held)
    out = streams.support_lines(run(fake), SupportRequest(**ASK), papers, TEST)
    assert next(x for x in map(json.loads, out) if x["event"] == "verdict")
    assert in_flight.wait(5)
    out.close()
    assert not finished.is_set()  # close() did not wait for the call
    [cleanup] = [t for t in threading.enumerate() if t.name == streams.CLEANUP]
    assert not cleanup.daemon  # what was paid for outlives a shutdown
    release.set()
    cleanup.join(5)
    assert not cleanup.is_alive()
    stored = db.decisions.count_documents({"stage": "claude"})
    assert stored == len(verdict_calls(fake)) >= 2


def test_a_verdict_claude_did_not_give_carries_its_item_whatever_jev_guessed(
    claims_app, tiny_corpus
):
    events = lines(TestClient(refusing_verdicts(claims_app, tiny_corpus[1], stance="neutral")), ASK)
    [verdict] = [e for e in events if e["event"] == "verdict"]
    assert verdict["bucket"] == "neutral"
    assert (verdict["item"]["provisional"], verdict["item"]["decided_by"]) == (True, "jev")
    assert [i["passage_id"] for i in events[-1]["response"]["provisional"]] == [
        verdict["passage_id"]
    ]


def test_a_neutral_verdict_carries_its_item_and_the_answer_lists_it(claims_app):
    neutral = FakeClaude(
        partial(answer, verdict=VERDICT | {"label": "neutral", "evidence_lines": []})
    )
    events = lines(TestClient(claims_app(call=neutral)), ASK)
    [verdict] = [e for e in events if e["event"] == "verdict"]
    assert (verdict["bucket"], verdict["item"]["bucket"]) == ("neutral", "neutral")
    assert verdict["item"]["flagged"] is False  # no evidence sentence is what neutral means
    r = events[-1]["response"]
    assert [i["passage_id"] for i in r["neutral"]] == [verdict["passage_id"]]
    assert (r["counts"]["neutral"], r["supports"]) == (1, [])


@pytest.mark.parametrize("organism,shown", [(None, "not_stated"), (CLAIM.organism, "no")])
def test_jevs_organism_answer_shows_only_when_the_claim_names_one(
    claims_app, tiny_corpus, organism, shown
):
    claim = CLAIM.model_copy(update={"organism": organism})
    c = TestClient(refusing_verdicts(claims_app, tiny_corpus[1], claim, same_organism="no"))
    [item] = c.post("/v1/claims/support", json=ASK).json()["provisional"]
    assert (item["decided_by"], item["organism_match"]) == ("jev", shown)
    [verdict] = [e for e in lines(c, ASK) if e["event"] == "verdict"]
    assert verdict["item"]["organism_match"] == shown


@pytest.mark.parametrize(
    "down",
    [
        ResponseHandlingException(httpx.ConnectError("connection refused")),
        UnexpectedResponse(500, "Internal Server Error", b"", httpx.Headers()),
    ],
)
def test_a_search_index_that_does_not_answer_is_a_503_that_says_what_to_start(claims_app, down):
    detail = "the search index is not reachable; start the doculib-qdrant container"
    _index_fails_with(claims_app, down, detail)


def test_a_search_index_that_times_out_is_a_503_that_says_to_try_again(claims_app):
    down = ResponseHandlingException(httpx.ReadTimeout("timed out"))
    _index_fails_with(claims_app, down, "the search index is slow to answer; try again")


def _index_fails_with(claims_app, down, detail):
    def search(q, edition, limit, viewer):
        raise down

    c = TestClient(claims_app(search_fn=search))
    r = c.post("/v1/claims/support", json=ASK)
    assert (r.status_code, r.json()["detail"]) == (503, detail)
    assert lines(c, ASK)[-1] == {"event": "error", "status": 503, "detail": detail}
    r = c.get("/v1/search", params={"q": "DnaN"})
    assert (r.status_code, r.json()["detail"]) == (503, detail)


def test_fresh_asks_every_step_again_and_its_answers_replace_the_stored_ones(claims_app):
    posts = []

    def jev(r):
        posts.append(r)
        return httpx.Response(200, json=jev_reply(0.9))

    http = httpx.Client(transport=httpx.MockTransport(jev))
    assert TestClient(claims_app(http=http)).post("/v1/claims/support", json=ASK).json()["supports"]
    asked = len(posts)
    neutral = FakeClaude(partial(answer, verdict=VERDICT | {"label": "neutral"}))
    c = TestClient(claims_app(call=neutral, http=http))
    assert c.post("/v1/claims/support", json=ASK).json()["supports"]  # from the cache
    assert neutral.calls == [] and len(posts) == asked
    assert not c.post("/v1/claims/support", json=ASK | {"fresh": True}).json()["supports"]
    assert len(posts) == 2 * asked and verdict_calls(neutral)
    assert len([p for p in neutral.calls if p not in verdict_calls(neutral)]) == 1  # the claim too
    assert not c.post("/v1/claims/support", json=ASK).json()["supports"]  # stored in its place


def test_fresh_refuses_an_experiment_claim_whose_answers_are_its_yardstick(claims_app, monkeypatch):
    monkeypatch.setattr("doculib.judge.reference_shas", lambda path: {claim_sha(CLAIM)})
    c = TestClient(claims_app())
    r = c.post("/v1/claims/support", json=ASK | {"fresh": True})
    assert r.status_code == 409 and "experiment" in r.json()["detail"]
    assert lines(c, ASK | {"fresh": True})[-1]["status"] == 409
    assert c.post("/v1/claims/support", json=ASK).status_code == 200  # an ordinary ask is answered


def _flagging(p):
    """The judge flags the Results passage of PMC999 for its condition; a re-read clears it."""
    title = p["output_config"]["format"]["schema"]["title"]
    if title == "Claim":
        return CLAIM.model_dump_json()
    v = VERDICT | {"evidence_lines": [6], "condition_match": "not_stated"}
    return json.dumps(
        v if title == "Verdict" else v | {"condition_match": "yes", "context_lines": [8]}
    )


@pytest.mark.parametrize("ask,want", [(True, True), (False, False), (None, False)])
def test_the_stream_rereads_flagged_passages_only_when_asked(claims_app, full_corpus, ask, want):
    papers, db = full_corpus
    c = TestClient(
        claims_app(
            search_fn=lambda q, e, n, v: [BODY_HIT], db=db, root=papers, call=FakeClaude(_flagging)
        )
    )
    body = ASK if ask is None else ASK | {"reread_flagged": ask}  # off unless asked
    events = lines(c, body)
    names = [e["event"] for e in events]
    done = events[-1]["response"]
    if not want:
        assert "rereading" not in names and "reread" not in names
        assert done["supports"][0]["flagged"] and done["supports"][0]["reread"] is None
        assert "reread" not in done["counts"] and "reread" not in done["cost"]["by_stage"]
        return
    assert names[-3:] == ["rereading", "reread", "done"]
    assert {k: events[-3][k] for k in ("papers", "passages")} == {"papers": 1, "passages": 1}
    item = events[-2]["item"]
    assert (events[-2]["passage_id"], events[-2]["bucket"]) == ("PMC999:6-7", "supports")
    assert not item["flagged"] and item["reread"]["context_text"] == ["Extra methods."]
    assert done["supports"] == [item] and done["counts"]["reread"]["cleared"] == 1
    assert done["timing_ms"]["reread"] >= 0 and done["cost"]["by_stage"]["reread"]["calls"] == 1


def doubting_jev() -> httpx.Client:
    """A Jev that finds every passage barely relevant (0.3), below the server's 0.67."""
    return httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=jev_reply(0.3)))
    )


@pytest.mark.parametrize(("threshold", "dropped"), [(None, 1), (0.5, 1), (0.2, 0), (0, 0)])
def test_the_jev_threshold_decides_what_reaches_the_judge(claims_app, threshold, dropped):
    ask = ASK | ({} if threshold is None else {"jev_threshold": threshold})
    r = TestClient(claims_app(http=doubting_jev())).post("/v1/claims/support", json=ask).json()
    assert r["counts"]["dropped"] == dropped
    assert r["gate"]["threshold"] == (0.67 if threshold is None else threshold)


def test_a_jev_threshold_outside_zero_to_one_is_refused(claims_app):
    c = TestClient(claims_app())
    for bad in (-0.1, 1.5):
        assert c.post("/v1/claims/support", json=ASK | {"jev_threshold": bad}).status_code == 422


def test_a_line_separator_in_the_claim_does_not_split_a_stream_line(claims_app):
    """httpx's iter_lines, as the CLI reads the stream, splits at U+2028 too; JSON escapes it."""
    c = TestClient(claims_app())
    r = c.post("/v1/claims/support/stream", json=ASK | {"claim": ASK["claim"] + "\u2028\u00e9"})
    lines = [json.loads(x) for x in r.iter_lines()]
    assert lines[-1]["event"] == "done" and lines[-1]["response"]["claim"].endswith("\u2028\u00e9")


def recording(log, fakes=None):
    """A calls factory that logs (route, key) and gives a FakeClaude, one per route."""
    fakes = fakes if fakes is not None else {}

    def factory(route, key):
        log.append((route, key))
        return fakes.setdefault(route, FakeClaude(answer))

    return factory


def with_factory(app, factory, stream=False):
    from doculib.web.deps import get_calls

    app.dependency_overrides[get_calls] = lambda: factory
    return TestClient(app)


@pytest.mark.parametrize("path", ["support", "support/stream"])
def test_each_stage_runs_on_its_own_route_and_key(claims_app, tiny_corpus, path):
    log, fakes = [], {}
    keys = {"openrouter": "o-key", "anthropic": "a-key"}
    c = with_factory(claims_app(keys=keys), recording(log, fakes))
    ask = ASK | {
        "claim_route": "openrouter",
        "judge_route": "anthropic",
        "judge_model": "claude-haiku-5-5",
    }
    assert c.post(f"/v1/claims/{path}", json=ask).status_code == 200
    assert set(log) == {("openrouter", "o-key"), ("anthropic", "a-key")}
    assert [p for p in fakes["openrouter"].calls if p not in verdict_calls(fakes["openrouter"])]
    assert verdict_calls(fakes["anthropic"]) and not verdict_calls(fakes["openrouter"])
    [run] = tiny_corpus[1].runs.find()
    assert (run["request"]["claim_route"], run["request"]["judge_route"]) == (
        "openrouter",
        "anthropic",
    )


@pytest.mark.parametrize("path", ["support", "support/stream"])
def test_a_route_without_a_saved_key_is_a_409_and_no_run_is_recorded(claims_app, tiny_corpus, path):
    log = []
    c = with_factory(claims_app(keys={"openrouter": "o"}), recording(log))
    r = c.post(f"/v1/claims/{path}", json=ASK | {"judge_route": "openai"})
    assert r.status_code == 409 and r.json()["detail"] == "No OpenAI key saved; add one in Settings"
    assert tiny_corpus[1].runs.count_documents({}) == 0 and log == []


def test_a_viewer_with_no_key_at_all_is_a_409(claims_app, tiny_corpus):
    r = TestClient(claims_app(keys={})).post("/v1/claims/support", json=ASK)
    assert r.status_code == 409 and "key saved; add one in Settings" in r.json()["detail"]
    assert tiny_corpus[1].runs.count_documents({}) == 0


def test_a_route_that_does_not_serve_the_model_is_a_422(claims_app, tiny_corpus):
    c = TestClient(claims_app(keys={"openai": "x", "openrouter": "o"}))
    r = c.post("/v1/claims/support", json=ASK | {"claim_route": "openai"})
    assert r.status_code == 422 and "OpenAI does not serve claude-opus-5-5" in r.json()["detail"]
    assert tiny_corpus[1].runs.count_documents({}) == 0


def test_no_route_named_uses_the_makers_key_else_openrouter(claims_app, tiny_corpus):
    log = []
    keys = {"openai": "x-key", "openrouter": "o-key"}
    c = with_factory(claims_app(keys=keys), recording(log))
    r = c.post("/v1/claims/support", json=ASK | {"judge_model": "gpt-6-luna"})
    assert r.status_code == 200
    assert log == [("openrouter", "o-key"), ("openai", "x-key")]  # claim, then judge
    [run] = tiny_corpus[1].runs.find()
    assert (run["request"]["claim_route"], run["request"]["judge_route"]) == (
        "openrouter",
        "openai",
    )


def test_two_viewers_asking_at_once_each_use_their_own_key(claims_app, tiny_corpus):
    from doculib import keys as saved
    from doculib.web.deps import AGREEMENT, current_viewer

    _, db = tiny_corpus
    cipher = saved.cipher(TEST.secret.get_secret_value())
    mine = {"alice": "a-key-1111", "bob": "b-key-2222"}
    for who, k in mine.items():
        saved.save(db, cipher, who, "openrouter", k)
        db.agreements.insert_one({"_id": who, "version": AGREEMENT})
    seen = []

    def factory(route, key):
        def call(p):
            if p["output_config"]["format"]["schema"]["title"] == "Claim":
                seen.append((key, json.dumps(p)))
            return FakeClaude(answer)(p)

        return call

    app = claims_app(keys=None)

    async def who_asks(request: Request) -> str:
        return request.headers["x-viewer"]

    app.dependency_overrides[current_viewer] = who_asks
    c = with_factory(app, factory)

    def ask(who):
        for i in range(4):
            claim = f"Is DnaN a target for {who} number {i}?"
            r = c.post("/v1/claims/support", json={"claim": claim}, headers={"x-viewer": who})
            assert r.status_code == 200

    threads = [threading.Thread(target=ask, args=(w,)) for w in mine]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(seen) == 8
    for key, sent in seen:
        who = "alice" if "for alice" in sent else "bob"
        assert key == mine[who]


def test_support_sends_jev_the_viewers_openrouter_key(claims_app):
    sent = set()
    jev = keeping_jev()
    jev.event_hooks["request"].append(lambda r: sent.add(r.headers.get("authorization")))
    c = TestClient(claims_app(http=jev, keys={"openrouter": "mine", "anthropic": "decoy"}))
    assert c.post("/v1/claims/support", json=ASK).status_code == 200
    assert sent == {"Bearer mine"}


KEY = "sk-or-v1-secret-7777"


def failing(cls, status: int):
    """An SDK method that raises `cls` with `status`, its message quoting the key."""

    def create(**kw):
        response = httpx2.Response(status, request=httpx2.Request("POST", "https://x.example"))
        raise cls(f"Invalid key {KEY}", body=None, response=response)

    return create


def stops_on_both_endpoints(c: TestClient, status: int, detail: str, ask: dict = ASK) -> None:
    """The plain endpoint answers `status` with `detail`; the stream ends on it as its error event,
    with no answer; neither says the key."""
    r = c.post("/v1/claims/support", json=ask)
    assert (r.status_code, r.json()["detail"]) == (status, detail)
    events = lines(c, ask)
    assert events[-1] == {"event": "error", "status": status, "detail": detail}
    assert "done" not in [e["event"] for e in events]
    assert KEY not in r.text + json.dumps(events)


def test_a_key_the_judges_provider_refuses_stops_the_ask_and_says_so(claims_app, tiny_corpus):
    parse_claim(tiny_corpus[1], FakeClaude(answer), ASK["claim"])  # the judge's is the first call

    client = NS(responses=NS(create=failing(openai.AuthenticationError, 401)))
    c = with_factory(
        claims_app(keys={"openrouter": KEY}),
        lambda route, key: make_call(route, key, openai=lambda b, k: client),
    )
    refused = "OpenRouter refused your key (status 401); check it in Settings"
    stops_on_both_endpoints(c, 409, refused)
    assert {r["status"] for r in tiny_corpus[1].runs.find()} == {"error"}


def test_an_openrouter_account_without_credit_stops_the_ask_at_jev_and_says_so(claims_app):
    fake = FakeClaude(answer)
    jev = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(402, json={"error": {"message": f"no credit on {KEY}"}})
        )
    )
    c = TestClient(claims_app(call=fake, http=jev, keys={"openrouter": KEY}))
    stops_on_both_endpoints(c, 402, "OpenRouter says your account has no credit (status 402)")
    assert verdict_calls(fake) == []


def test_a_403_on_the_anthropic_route_is_a_refused_key(claims_app, tiny_corpus):
    parse_claim(tiny_corpus[1], FakeClaude(answer), ASK["claim"])
    client = NS(messages=NS(create=failing(anthropic.PermissionDeniedError, 403)))
    c = with_factory(
        claims_app(keys={"anthropic": KEY}),
        lambda route, key: make_call(route, key, anthropic=lambda b, k: client),
    )
    ask = ASK | {"judge_route": "anthropic", "judge_model": "claude-haiku-5-5"}
    refused = "Anthropic refused your key (status 403); check it in Settings"
    stops_on_both_endpoints(c, 409, refused, ask)


@pytest.mark.parametrize("where", ["jev", "judge"])
def test_a_403_from_openrouter_is_its_moderation_and_leaves_the_passage_unjudged(
    claims_app, tiny_corpus, where
):
    parse_claim(tiny_corpus[1], FakeClaude(answer), ASK["claim"])
    if where == "jev":
        moderated = httpx.MockTransport(lambda r: httpx.Response(403, json={"error": {}}))
        c = TestClient(claims_app(http=httpx.Client(transport=moderated), keys={"openrouter": KEY}))
    else:
        client = NS(responses=NS(create=failing(openai.PermissionDeniedError, 403)))
        c = with_factory(
            claims_app(keys={"openrouter": KEY}),
            lambda route, key: make_call(route, key, openai=lambda b, k: client),
        )
    r = c.post("/v1/claims/support", json=ASK)
    assert r.status_code == 200
    assert r.json()["counts"]["jev_failed" if where == "jev" else "claude_failed"] == 1
    assert lines(c, ASK)[-1]["event"] == "done"
