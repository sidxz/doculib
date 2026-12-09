import json
import threading
import time
from dataclasses import replace
from functools import partial

import httpx
import pytest
from conftest import (
    BODY_HIT,
    CLAIM,
    HIT,
    VERDICT,
    FakeClaude,
    _schema,
    answer,
    jev_reply,
    keeping_jev,
    no_sleep,
    verdict_calls,
)

from doculib.claims import parse_claim
from doculib.jev import JEV_PROMPT_SHA
from doculib.judge import Item, judge, judge_events, ranked
from doculib.reread import read_paper

TEXT = "Has an inhibitor of DnaN shown activity against mTB in a non-replicating assay?"
CAL = (0.5, JEV_PROMPT_SHA, "typesafe/jev-1.13-20260917")


@pytest.fixture
def world(tiny_corpus, monkeypatch):
    """Run `judge` (or `fn`) on the tiny corpus with a fake Jev (relevant 0.01) and fake Claude."""
    papers, db = tiny_corpus
    no_sleep(monkeypatch, "doculib.jev")
    w = {
        "db": db,
        "jev_calls": [],
        "status": 200,
        "fake": FakeClaude(answer),
        "reply": jev_reply(0.01),
    }

    def jev(request):
        w["jev_calls"].append(request)
        return httpx.Response(w["status"], json=w["reply"])

    http = httpx.Client(transport=httpx.MockTransport(jev))

    def run(edition="personal", fn=judge, **kw):
        return fn(
            TEXT,
            edition,
            db=db,
            search_fn=lambda q, e, n, v: [HIT],
            http=http,
            openrouter_key="test-key",
            call=w["fake"],
            root=papers,
            **kw,
        )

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
    for d in ((*CAL[:2], "typesafe/jev-1.14"), (0.5, "other", CAL[2])):
        assert world["run"](drop=d).counts["dropped"] == 0


def test_a_passage_jev_could_not_judge_is_kept(world):
    world["status"] = 503
    j = world["run"](drop=CAL)
    assert j.counts["jev_failed"] == 1 and j.counts["dropped"] == 0 and len(j.supports) == 1


def test_a_refused_verdict_is_routed_from_jevs_answers(world):
    parse_claim(world["db"], world["fake"], TEXT)  # the claim itself was answered
    world["fake"] = FakeClaude(answer, refusal="bio")
    j = world["run"](drop=None)
    item = j.provisional[0]
    assert (item.decided_by, item.bucket, item.reason) == (
        "jev",
        "near_misses",
        "condition not met or excluded",
    )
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
        model: {"usd": first["by_stage"]["judge"]["usd"], "calls": 1}
    }
    assert first["by_stage"]["judge"]["cached_at"] is None
    oldest, newest = second["by_stage"]["judge"].pop("cached_at")  # the first ask's verdict
    assert oldest == newest
    assert second["by_stage"]["judge"] == {
        "model": model,
        "usd": 0,
        "usd_if_uncached": first["by_stage"]["judge"]["usd"],
        "calls": 0,
        "cached": 1,
        "served": {},
    }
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
        "usd": pytest.approx(0.00026),
        "usd_if_uncached": 0,
        "calls": 1,
        "cached": 0,
    }
    assert judged["served"] == {judged["model"]: {"usd": pytest.approx(0.00026), "calls": 1}}
    # claim (Opus), Jev, the verdict (luna: 100 in, 500 out)
    assert j.cost["usd"] == pytest.approx(0.0014 + 0.00004 + 0.00026)


def test_the_answer_says_whether_the_gate_was_validated(world):
    assert world["run"](drop=CAL).gate == {"threshold": 0.5, "validated": False, "dropped": 1}
    assert world["run"](drop=None).gate is None


def _ranked_item(pid="P", weight=0.5, score=0.5, flagged=False, retracted=False):
    return Item(
        passage_id=pid,
        paper={"is_retracted": retracted},
        section="",
        kind="abstract",
        lines=[1, 1],
        text=[],
        evidence=[],
        evidence_text=[],
        bucket="supports",
        flagged=flagged,
        reason=None,
        provisional=False,
        decided_by="claude",
        jev=None,
        verdict=None,
        score=score,
        weight=weight,
    )


def test_ranking_puts_retracted_last_then_flagged_then_weight():
    want = [
        _ranked_item("a", 0.9),
        _ranked_item("b", 0.5, 0.9),
        _ranked_item("c", 0.5, 0.2),
        _ranked_item("d", 1.0, flagged=True),
        _ranked_item("e", 0.0, retracted=True),
    ]
    assert ranked([want[i] for i in (3, 0, 4, 2, 1)]) == want
    assert [i.passage_id for i in ranked([_ranked_item("y"), _ranked_item("x")])] == ["x", "y"]


def test_an_item_nobody_could_judge_says_so(world):
    parse_claim(world["db"], world["fake"], TEXT)  # the claim itself was answered
    world["fake"], world["status"] = FakeClaude(answer, refusal="bio"), 503
    item = world["run"]().provisional[0]
    assert (item.decided_by, item.bucket) == ("none", "undecided")


def test_closing_the_events_keeps_every_verdict_already_asked(three_passages):
    _, db, run = three_passages
    in_flight = threading.Event()

    def slow(p):  # the second verdict is still being asked when the events are closed
        if len(verdict_calls(fake)) == 2:
            in_flight.set()
            time.sleep(0.2)  # close() waits for it, so no Event
        return answer(p)

    fake = FakeClaude(slow)
    events = run(fake)
    assert next(name for name, _ in events if name == "verdict")
    assert in_flight.wait(5)
    events.close()
    stored = db.decisions.count_documents({"stage": "claude"})
    assert stored == len(verdict_calls(fake)) >= 2


def test_the_claim_is_typed_with_the_claim_call_and_judged_with_the_judge_call(three_passages):
    _, _, run = three_passages
    typer, judge_call = FakeClaude(answer), FakeClaude(answer)
    list(run(judge_call, claim_call=typer))
    assert {_schema(p) for p in typer.calls} == {"Claim"}
    assert {_schema(p) for p in judge_call.calls} == {"Verdict"}


@pytest.mark.parametrize("organism,flagged", [(None, False), (CLAIM.organism, True)])
def test_an_unstated_organism_flags_claudes_item_only_when_the_claim_names_one(
    world, organism, flagged
):
    claim = CLAIM.model_copy(update={"organism": organism})
    world["fake"] = FakeClaude(
        partial(answer, claim=claim, verdict=VERDICT | {"organism_match": "not_stated"})
    )
    item = world["run"](drop=None).supports[0]
    assert (item.decided_by, item.flagged) == ("claude", flagged)


@pytest.mark.parametrize(
    "organism,same_organism,bucket,flagged",
    [
        (None, "not_stated", "refutes", False),
        (CLAIM.organism, "not_stated", "refutes", True),
        (None, "no", "refutes", False),
        (CLAIM.organism, "no", "near_misses", False),
    ],
)
def test_jevs_organism_answer_counts_only_when_the_claim_names_one(
    world, organism, same_organism, bucket, flagged
):
    claim = CLAIM.model_copy(update={"organism": organism})
    parse_claim(world["db"], FakeClaude(partial(answer, claim=claim)), TEXT)
    world["fake"] = FakeClaude(answer, refusal="bio")
    for q, choice in (("same_organism", same_organism), ("meets_conditions", "yes")):
        world["reply"]["answers"][q]["choice"] = choice
    item = world["run"](drop=None).provisional[0]
    assert (item.decided_by, item.bucket, item.flagged) == ("jev", bucket, flagged)


# ---- re-reading a flagged passage with its whole paper (PMC999, the Results passage 6-7)

FLAGGED = VERDICT | {"evidence_lines": [6], "condition_match": "not_stated"}
REREAD = VERDICT | {"evidence_lines": [6], "context_lines": [8]}
TALLY = dict.fromkeys(
    ("cleared", "flipped", "still_flagged", "near_misses", "neutral", "failed"), 0
)


def _title(p):
    return p["output_config"]["format"]["schema"]["title"]


def rereads(fake):
    return [p for p in fake.calls if _title(p) == "RereadVerdict"]


@pytest.fixture
def paper_world(full_corpus, monkeypatch):
    """run(fn, **kw) on PMC999's Results passage: the judge flags its condition as not stated;
    a re-read answers w["reread"]."""
    papers, db = full_corpus
    w = {"reread": REREAD}

    def reply(p):
        return {"Claim": CLAIM.model_dump_json(), "Verdict": json.dumps(FLAGGED)}.get(
            _title(p), json.dumps(w["reread"])
        )

    w["fake"] = FakeClaude(reply)

    def run(fn=judge_events, call=None, **kw):
        return fn(
            TEXT,
            "personal",
            db=db,
            search_fn=lambda q, e, n, v: [BODY_HIT],
            http=keeping_jev(),
            openrouter_key="test-key",
            call=call or w["fake"],
            root=papers,
            drop=None,
            **kw,
        )

    w["run"] = run
    return w


def test_a_flagged_passage_is_reread_with_its_whole_paper(paper_world):
    events = list(paper_world["run"](reread=True))
    assert [n for n, _ in events] == [
        "claim",
        "provisional",
        "verdict",
        "rereading",
        "reread",
        "done",
    ]
    assert events[3][1] == {"papers": 1, "passages": 1}
    first, item, j = events[2][1], events[4][1], events[5][1]
    assert first.flagged and (item.bucket, item.flagged) == ("supports", False)
    assert "[8] Extra methods." in rereads(paper_world["fake"])[0]["messages"][0]["content"]
    assert item.reread == {
        "was": {
            "bucket": "supports",
            "flagged": True,
            "entity_match": "yes",
            "organism_match": "yes",
            "condition_match": "not_stated",
            "note": "x",
        },
        "context_lines": [8],
        "context_text": ["Extra methods."],
    }
    assert j.supports == [item]
    assert j.counts["reread"] == {"passages": 1, "papers": 1, **TALLY, "cleared": 1}
    assert j.cost["by_stage"]["reread"]["calls"] == 1 and "reread" in j.timing_ms
    assert j.cost["usd"] == pytest.approx(sum(s["usd"] for s in j.cost["by_stage"].values()))


def test_unticked_nothing_is_reread(paper_world):
    events = list(paper_world["run"]())
    assert [n for n, _ in events] == ["claim", "provisional", "verdict", "done"]
    j = events[-1][1]
    assert rereads(paper_world["fake"]) == []
    assert j.supports[0].flagged and j.supports[0].reread is None
    assert all("reread" not in d for d in (j.counts, j.timing_ms, j.cost["by_stage"]))


def test_a_refused_reread_keeps_the_first_verdict(paper_world):
    fake = paper_world["fake"]

    def refuse_rereads(p):
        text, info = fake(p)
        if _title(p) == "RereadVerdict":
            return None, info | {"stop_reason": "refusal", "refusal": "bio"}
        return text, info

    events = list(paper_world["run"](call=refuse_rereads, reread=True))
    first, kept, j = events[2][1], events[4][1], events[5][1]
    assert kept == first and kept.reread is None and j.supports == [first]
    assert j.counts["reread"] == {"passages": 1, "papers": 1, **TALLY, "failed": 1}
    assert j.cost["by_stage"]["reread"]["calls"] == 1  # a refusal is still paid for


@pytest.mark.parametrize(
    "change,outcome,bucket",
    [
        ({"label": "refutes"}, "flipped", "refutes"),
        ({"condition_match": "no"}, "near_misses", "near_misses"),
        ({"condition_match": "not_stated", "context_lines": []}, "still_flagged", "supports"),
        ({"label": "neutral", "evidence_lines": [], "context_lines": []}, "neutral", "neutral"),
    ],
)
def test_each_reread_outcome_is_tallied_apart(paper_world, change, outcome, bucket):
    paper_world["reread"] = REREAD | change
    j = paper_world["run"](fn=judge, reread=True)
    assert j.counts["reread"] == {"passages": 1, "papers": 1, **TALLY, outcome: 1}
    lists = {k: getattr(j, k) for k in ("supports", "refutes", "near_misses")}
    assert [k for k, v in lists.items() if v] == ([] if bucket == "neutral" else [bucket])
    assert j.counts["neutral"] == (bucket == "neutral")


def test_a_reread_with_no_evidence_in_the_passage_fails_the_same_way_on_a_second_ask(paper_world):
    paper_world["reread"] = REREAD | {"evidence_lines": [8]}  # the Discussion restates line 8
    first = paper_world["run"](fn=judge, reread=True)
    n = len(paper_world["fake"].calls)
    second = paper_world["run"](fn=judge, reread=True)
    for j in (first, second):
        assert j.counts["reread"] == {"passages": 1, "papers": 1, **TALLY, "failed": 1}
        assert j.supports[0].flagged and j.supports[0].reread is None
    assert len(paper_world["fake"].calls) == n  # paid once, stored, read back


def test_a_second_ask_rereads_from_the_cache(paper_world):
    first = paper_world["run"](fn=judge, reread=True)
    n = len(paper_world["fake"].calls)
    second = paper_world["run"](fn=judge, reread=True)
    assert len(paper_world["fake"].calls) == n and second.supports == first.supports
    stage = second.cost["by_stage"]["reread"]
    assert (stage["calls"], stage["cached"], stage["usd"]) == (0, 1, 0)


def test_a_paper_changed_during_the_ask_is_not_reread(paper_world, monkeypatch):
    def changed(pid, root):
        p = read_paper(pid, root)
        return replace(p, lines=[x + " (revised)" for x in p.lines])

    monkeypatch.setattr("doculib.judge.read_paper", changed)
    j = paper_world["run"](fn=judge, reread=True)
    assert rereads(paper_world["fake"]) == [] and j.supports[0].flagged
    assert j.counts["reread"] == {"passages": 1, "papers": 1, **TALLY, "failed": 1}
