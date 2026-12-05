import threading
import time
from functools import partial

import httpx
import pytest
from conftest import CLAIM, HIT, VERDICT, FakeClaude, answer, jev_reply, verdict_calls

from doculib.claims import parse_claim
from doculib.decisions import open_decisions
from doculib.jev import JEV_PROMPT_SHA
from doculib.judge import Item, judge, judge_events, ranked

TEXT = "Has an inhibitor of DnaN shown activity against mTB in a non-replicating assay?"
CAL = (0.5, JEV_PROMPT_SHA, "typesafe/jev-1.13-20260917")


@pytest.fixture
def world(tiny_corpus, monkeypatch):
    """Run `judge` (or `fn`) on the tiny corpus with a fake Jev (relevant 0.01) and fake Claude."""
    papers, db = tiny_corpus
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("doculib.jev.time.sleep", lambda s: None)
    w = {"con": open_decisions(db), "jev_calls": [], "status": 200, "fake": FakeClaude(answer),
         "reply": jev_reply(0.01)}

    def jev(request):
        w["jev_calls"].append(request)
        return httpx.Response(w["status"], json=w["reply"])

    http = httpx.Client(transport=httpx.MockTransport(jev))

    def run(edition="personal", fn=judge, **kw):
        return fn(TEXT, edition, con=w["con"], search_fn=lambda q, e, n: [HIT], http=http,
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


def test_events_come_in_order_and_end_with_the_judgement(world):
    events = list(world["run"](fn=judge_events, drop=None))
    assert [name for name, _ in events] == ["claim", "provisional", "verdict", "done"]
    assert events[1][1]["retrieved"] == events[1][1]["to_judge"] == 1
    assert events[2][1].decided_by == "claude" and events[2][1].bucket == "supports"
    done, again = events[-1][1].to_json(), world["run"](drop=None).to_json()
    for j in (done, again):
        del j["timing_ms"], j["cost"]
    assert done == again


def test_nothing_retrieved_still_says_so_in_every_event(world):
    events = list(world["run"]("public", fn=judge_events, drop=None))
    assert [name for name, _ in events] == ["claim", "provisional", "done"]
    assert events[1][1] == {"retrieved": 0, "dropped": 0, "to_judge": 0, "items": []}


def test_a_question_reports_what_it_cost(world):
    first = world["run"](drop=None).cost
    assert first["usd"] > 0
    assert first["by_stage"]["judge"]["calls"] == first["by_stage"]["claim"]["calls"] == 1
    assert first["by_stage"]["jev"]["calls"] == 1
    second = world["run"](drop=None).cost
    assert second["usd"] == 0 and second["usd_if_uncached"] == first["usd"]
    model = first["by_stage"]["judge"]["model"]
    assert first["by_stage"]["judge"]["served"] == {
        model: {"usd": first["by_stage"]["judge"]["usd"], "calls": 1}}
    assert first["by_stage"]["judge"]["cached_at"] is None
    oldest, newest = second["by_stage"]["judge"].pop("cached_at")  # the first ask's verdict
    assert oldest == newest
    assert second["by_stage"]["judge"] == {
        "model": model, "usd": 0, "usd_if_uncached": first["by_stage"]["judge"]["usd"],
        "calls": 0, "cached": 1, "served": {}}
    assert (second["by_stage"]["jev"]["calls"], second["by_stage"]["jev"]["cached"]) == (0, 1)


def test_the_ask_counts_a_failed_verdict_in_its_cost(world):
    fake = world["fake"]

    def cut_off_verdicts(p):  # the claim is typed; the verdict is cut off at the token limit
        text, info = fake(p)
        if p["output_config"]["format"]["schema"]["title"] == "Verdict":
            return None, info | {"output_tokens": 500, "stop_reason": "max_tokens"}
        return text, info

    world["fake"] = cut_off_verdicts
    j = world["run"](drop=None)
    assert j.counts["claude_failed"] == 1
    judged = j.cost["by_stage"]["judge"]
    assert {k: judged[k] for k in ("usd", "usd_if_uncached", "calls", "cached")} == {
        "usd": pytest.approx(0.00026), "usd_if_uncached": 0, "calls": 1, "cached": 0}
    assert judged["served"] == {judged["model"]: {"usd": pytest.approx(0.00026), "calls": 1}}
    # claim (Opus), Jev, the verdict (luna: 100 in, 500 out)
    assert j.cost["usd"] == pytest.approx(0.0014 + 0.00004 + 0.00026)


def test_the_answer_says_whether_the_gate_was_validated(world):
    assert world["run"](drop=CAL).gate == {"threshold": 0.5, "validated": False, "dropped": 1}
    assert world["run"](drop=None).gate is None


def _ranked_item(pid="P", weight=0.5, score=0.5, flagged=False, retracted=False):
    return Item(passage_id=pid, paper={"is_retracted": retracted}, section="", kind="abstract",
                lines=[1, 1], text=[], evidence=[], evidence_text=[], bucket="supports",
                flagged=flagged, reason=None, provisional=False, decided_by="claude", jev=None,
                verdict=None, score=score, weight=weight)


def test_ranking_puts_retracted_last_then_flagged_then_weight():
    want = [_ranked_item("a", 0.9), _ranked_item("b", 0.5, 0.9), _ranked_item("c", 0.5, 0.2),
            _ranked_item("d", 1.0, flagged=True), _ranked_item("e", 0.0, retracted=True)]
    assert ranked([want[i] for i in (3, 0, 4, 2, 1)]) == want
    assert [i.passage_id for i in ranked([_ranked_item("y"), _ranked_item("x")])] == ["x", "y"]


def test_an_item_nobody_could_judge_says_so(world):
    parse_claim(world["con"], world["fake"], TEXT)        # the claim itself was answered
    world["fake"], world["status"] = FakeClaude(answer, refusal="bio"), 503
    item = world["run"]().provisional[0]
    assert (item.decided_by, item.bucket) == ("none", "undecided")


def test_closing_the_events_keeps_every_verdict_already_asked(three_passages):
    _, db, run = three_passages
    in_flight = threading.Event()

    def slow(p):  # the second verdict is still being asked when the events are closed
        if len(verdict_calls(fake)) == 2:
            in_flight.set()
            time.sleep(0.2)                               # close() waits for it, so no Event
        return answer(p)

    fake, con = FakeClaude(slow), open_decisions(db)
    events = run(fake, con)
    assert next(name for name, _ in events if name == "verdict")
    assert in_flight.wait(5)
    events.close()
    stored = con.execute("SELECT count(*) FROM decisions WHERE stage = 'claude'").fetchone()[0]
    assert stored == len(verdict_calls(fake)) >= 2


@pytest.mark.parametrize("organism,flagged", [(None, False), (CLAIM.organism, True)])
def test_an_unstated_organism_flags_claudes_item_only_when_the_claim_names_one(
        world, organism, flagged):
    claim = CLAIM.model_copy(update={"organism": organism})
    world["fake"] = FakeClaude(partial(answer, claim=claim,
                                       verdict=VERDICT | {"organism_match": "not_stated"}))
    item = world["run"](drop=None).supports[0]
    assert (item.decided_by, item.flagged) == ("claude", flagged)


@pytest.mark.parametrize("organism,same_organism,bucket,flagged", [
    (None, "not_stated", "refutes", False), (CLAIM.organism, "not_stated", "refutes", True),
    (None, "no", "refutes", False), (CLAIM.organism, "no", "near_misses", False)])
def test_jevs_organism_answer_counts_only_when_the_claim_names_one(
        world, organism, same_organism, bucket, flagged):
    claim = CLAIM.model_copy(update={"organism": organism})
    parse_claim(world["con"], FakeClaude(partial(answer, claim=claim)), TEXT)
    world["fake"] = FakeClaude(answer, refusal="bio")
    for q, choice in (("same_organism", same_organism), ("meets_conditions", "yes")):
        world["reply"]["answers"][q]["choice"] = choice
    item = world["run"](drop=None).provisional[0]
    assert (item.decided_by, item.bucket, item.flagged) == ("jev", bucket, flagged)
