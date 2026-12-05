import json
from pathlib import Path

import httpx
import pytest
from conftest import CLAIM, HIT, FakeClaude

from doculib.claims import parse_claim
from doculib.decisions import open_decisions
from doculib.jev import JEV_PROMPT_SHA
from doculib.judge import judge

TEXT = "Has an inhibitor of DnaN shown activity against mTB in a non-replicating assay?"
CAL = (0.5, JEV_PROMPT_SHA, "typesafe/jev-1.13-20260917")
VERDICT = {"label": "supports", "evidence_lines": [3], "entity_match": "yes",
           "organism_match": "yes", "condition_match": "yes", "passage_entity": "DnaN",
           "passage_organism": "M. tuberculosis", "evidence_kind": "own_data",
           "strength": "strong", "note": "x"}


def answer(p):
    title = p["output_config"]["format"]["schema"]["title"]
    return CLAIM.model_dump_json() if title == "Claim" else json.dumps(VERDICT)


def verdict_calls(fake):
    return [p for p in fake.calls if p["output_config"]["format"]["schema"]["title"] == "Verdict"]


@pytest.fixture
def world(tiny_corpus, monkeypatch):
    """Run `judge` against the tiny corpus with a fake Jev (relevant 0.01) and a fake Claude."""
    papers, db = tiny_corpus
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("doculib.jev.time.sleep", lambda s: None)
    reply = json.loads((Path(__file__).parent / "fixtures" / "jev.json").read_text())
    reply["answers"]["relevant"]["noul"] = 0.01
    w = {"con": open_decisions(db), "jev_calls": [], "status": 200, "fake": FakeClaude(answer)}

    def jev(request):
        w["jev_calls"].append(request)
        return httpx.Response(w["status"], json=reply)

    http = httpx.Client(transport=httpx.MockTransport(jev))

    def run(edition="personal", **kw):
        return judge(TEXT, edition, con=w["con"], search_fn=lambda q, e, n: [HIT], http=http,
                     call=w["fake"], db_path=db, root=papers, **kw)

    w["run"] = run
    return w


def test_nothing_is_dropped_before_the_experiment_sets_a_threshold(world):
    j = world["run"](drop=None)
    assert j.counts["dropped"] == 0 and len(verdict_calls(world["fake"])) == 1
    item = j.supports[0]
    assert (item.decided_by, item.evidence_text) == ("claude", ["Two."])


def test_a_candidate_below_the_threshold_is_dropped(world):
    assert world["run"](drop=CAL).counts["dropped"] == 1 and verdict_calls(world["fake"]) == []


def test_a_threshold_calibrated_on_another_model_or_prompt_drops_nothing(world):
    for d in (CAL[:2] + ("typesafe/jev-1.14",), (0.5, "other", CAL[2])):
        assert world["run"](drop=d).counts["dropped"] == 0


def test_a_passage_jev_could_not_judge_is_kept(world):
    world["status"] = 503
    j = world["run"](drop=CAL)
    assert j.counts["jev_failed"] == 1 and j.counts["dropped"] == 0 and len(j.supports) == 1


def test_a_refused_verdict_is_routed_from_jevs_answers(world):
    parse_claim(world["con"], world["fake"], TEXT)        # the claim itself was answered
    world["fake"] = FakeClaude(answer, refusal="bio")
    j = world["run"](drop=None)
    item = j.provisional[0]
    assert (item.decided_by, item.bucket, item.reason) == (
        "jev", "near_misses", "condition not met or excluded")
    assert j.counts["refused"] == 1 and item.provisional


def test_a_second_ask_calls_nothing_and_answers_the_same(world):
    first = world["run"](drop=None)
    n_claude, n_jev = len(world["fake"].calls), len(world["jev_calls"])
    second = world["run"](drop=None)
    assert (len(world["fake"].calls), len(world["jev_calls"])) == (n_claude, n_jev)
    assert second.supports == first.supports


def test_a_public_request_never_judges_a_personal_passage(world):
    j = world["run"]("public", drop=None)
    assert j.counts["candidates"] == 0 and world["jev_calls"] == []
    assert verdict_calls(world["fake"]) == []


def test_a_passage_already_judged_is_never_dropped(world):
    """The verdict is paid for and cached; dropping it would change a past answer."""
    first = world["run"](drop=None)
    assert len(first.supports) == 1
    again = world["run"](drop=CAL)
    assert again.counts["dropped"] == 0 and again.supports == first.supports
