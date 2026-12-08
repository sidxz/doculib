import json
from collections import Counter
from types import SimpleNamespace as NS

import pytest
from conftest import CLAIM, REC, TEST, mongo_db

from doculib.claims import claim_sha
from doculib.db import rebuild
from doculib.decisions import Key, put, record
from doculib.folders import build_paper
from doculib.jev import JEV_PROMPT_SHA
from doculib.tools import experiment
from doculib.tools.experiment import (
    ExperimentError,
    Row,
    at,
    choose,
    collect,
    custom_id,
    excluded,
    frozen,
    handcheck_result,
    handcheck_sample,
    held_out,
    report_md,
    requests_for,
    rows_from,
    submit,
    thresholds,
)
from doculib.verdict import prompt_sha, verdict_key

OPUS = "claude-opus-5-5"
VERDICT = {
    "label": "supports",
    "evidence_lines": [3],
    "entity_match": "yes",
    "organism_match": "yes",
    "condition_match": "yes",
    "passage_entity": "DnaN",
    "passage_organism": "M. tuberculosis",
    "evidence_kind": "own_data",
    "strength": "strong",
    "note": "x",
}
ANSWER = json.dumps(VERDICT)


@pytest.fixture
def corpus(tmp_path):
    """Three abstract-only papers, one passage each, frozen into a one-claim run."""
    papers, db = tmp_path / "papers", mongo_db(tmp_path)
    for pmid in (111, 222, 333):
        build_paper(REC | {"pmid": pmid}, None, None, papers)
    rebuild(db, papers)
    hits = [
        {
            "passage_id": p["id"],
            "paper_id": d["_id"],
            "first": p["first"],
            "last": p["last"],
            "section": p["section"],
            "kind": p["kind"],
            "score": 0.5,
            "sha": p["sha"],
        }
        for d in db.papers.find().sort("_id")
        for p in d["passages"]
    ]
    run = {
        "claims": [
            {
                "id": "C01",
                "text": "t",
                "claim": CLAIM.model_dump(),
                "claim_sha": claim_sha(CLAIM),
                "query": "q",
                "hits": hits,
            }
        ],
        "batches": {},
    }
    return run, db, papers


class FakeBatches:
    def __init__(self, results=()):
        self.created, self.results_ = [], list(results)

    def create(self, requests):
        self.created.append(requests)
        return NS(id=f"b{len(self.created)}")

    def retrieve(self, batch_id):
        return NS(id=batch_id, processing_status="ended")

    def results(self, batch_id):
        return iter(self.results_)


def message(stop_reason="end_turn", text=ANSWER, category=None):
    return NS(
        stop_reason=stop_reason,
        model=OPUS,
        usage=NS(input_tokens=1000, output_tokens=500),
        stop_details=NS(category=category) if category else None,
        content=[NS(type="text", text=text)] if text else [],
    )


def stored(db):
    return {
        d["passage_id"]: next(iter(d["response"])) for d in db.decisions.find({"stage": "claude"})
    }


def test_requests_are_addressed_by_content_and_skip_decided_passages(corpus):
    run, db, papers = corpus
    cands = frozen(run, 0, db, papers)
    assert len(cands) == 3
    put(
        db,
        Key("claude", OPUS, prompt_sha(OPUS), claim_sha(CLAIM), cands[0].passage_id, cands[0].sha),
        {"refused": "bio"},
        None,
        None,
    )
    reqs = requests_for(run, OPUS, db, root=papers)
    assert [cid for cid, _ in reqs] == [custom_id(claim_sha(CLAIM), c) for c in cands[1:]]
    assert all(len(cid) == 33 for cid, _ in reqs)
    assert reqs[0][1]["model"] == OPUS and "fallbacks" not in reqs[0][1]
    flipped = run | {"claims": [run["claims"][0] | {"hits": run["claims"][0]["hits"][::-1]}]}
    assert sorted(requests_for(flipped, OPUS, db, root=papers)) == sorted(reqs)


def test_collect_maps_results_in_any_order_and_stores_answers_and_refusals(corpus):
    run, db, papers = corpus
    a, b, c = (custom_id(claim_sha(CLAIM), x) for x in frozen(run, 0, db, papers))
    batches = FakeBatches(
        [
            NS(custom_id=c, result=NS(type="errored", error=NS(type="api_error"))),
            NS(
                custom_id=b,
                result=NS(type="succeeded", message=message("refusal", text=None, category="bio")),
            ),
            NS(custom_id=a, result=NS(type="succeeded", message=message())),
        ]
    )
    submit(run, OPUS, db, batches, root=papers)
    counts = collect(run, OPUS, db, batches, root=papers)
    assert stored(db) == {"PMID111:2-4": "verdict", "PMID222:2-4": "refused"}
    assert (counts["answered"], counts["refused"], counts["failed"]) == (1, 1, 1)
    assert run["batches"][OPUS][0]["collected"] is True
    cost = db.decisions.find_one({"passage_id": "PMID111:2-4"})["cost_usd"]
    assert cost == pytest.approx((1000 * 4 + 500 * 20) / 1e6 / 2)  # batch: half price


def test_a_result_for_a_passage_whose_text_changed_is_not_stored(corpus):
    run, db, papers = corpus
    a = custom_id(claim_sha(CLAIM), frozen(run, 0, db, papers)[0])
    batches = FakeBatches([NS(custom_id=a, result=NS(type="succeeded", message=message()))])
    submit(run, OPUS, db, batches, root=papers)
    db.papers.update_one({"_id": "PMID111"}, {"$set": {"passages.0.sha": "stale"}})
    assert collect(run, OPUS, db, batches, root=papers)["changed"] == 1
    assert stored(db) == {}


def test_submit_refuses_over_the_cap_or_with_a_batch_uncollected(corpus, monkeypatch):
    run, db, papers = corpus
    monkeypatch.setattr(experiment, "MAX_SPEND_USD", 0.001)
    with pytest.raises(ExperimentError, match="cap"):
        submit(run, OPUS, db, FakeBatches(), root=papers)
    monkeypatch.setattr(experiment, "MAX_SPEND_USD", 60.0)
    batches = FakeBatches()
    assert submit(run, OPUS, db, batches, dry_run=True, root=papers)["n"] == 3
    assert batches.created == [] and run["batches"] == {}
    submit(run, OPUS, db, batches, root=papers)
    assert len(batches.created[0]) == 3 and run["batches"][OPUS][0]["id"] == "b1"
    with pytest.raises(ExperimentError, match="uncollected"):
        submit(run, OPUS, db, batches, root=papers)


# --- scoring, hand-check and report (Task 8) ---


def R(claim, pid, relevant, ref, stance=None, cand=None, ref_served=None):
    return Row(
        claim_id=claim,
        passage_id=pid,
        relevant=relevant,
        served_model="m",
        jev_stance=stance,
        ref_bucket=ref,
        cand_bucket=cand,
        ref_served=ref_served,
    )


def test_recall_and_removal_at_every_distinct_score():
    rows = [
        R("C1", "a", 0.9, "supports"),
        R("C1", "b", 0.05, "refutes"),
        R("C1", "c", 0.02, "neutral"),
        R("C1", "d", None, "near_misses"),
    ]
    assert thresholds(rows) == [0.0, 0.02, 0.05, 0.9]
    assert at(rows, 0.05)["recall"] == 1.0 and at(rows, 0.05)["removal"] == 1.0
    assert at(rows, 0.9)["recall"] == 2 / 3


def test_a_claim_that_loses_every_refuting_passage_fails():
    rows = [R("C1", f"s{i}", 0.9, "supports") for i in range(40)] + [
        R("C1", "r", 0.1, "refutes"),
        R("C1", "n", 0.05, "neutral"),
    ]
    a = at(rows, 0.2)
    assert a["recall"] > 0.95 and a["claims_failed"] == ["C1"] and not a["passes"]


def test_a_claim_with_ten_kept_below_ninety_percent_fails():
    big = [R("C1", f"s{i}", 0.9, "supports") for i in range(200)]
    weak = [R("C2", f"s{i}", 0.9 if i < 8 else 0.1, "supports") for i in range(10)]
    a = at(big + weak + [R("C1", "n", 0.05, "neutral")], 0.2)
    assert a["recall"] >= 0.95 and a["per_claim"]["C2"] == 0.8 and a["claims_failed"] == ["C2"]


def test_the_chosen_threshold_is_the_lowest_that_removes_half():
    rows = [R("C1", "s", 0.9, "supports"), R("C1", "r", 0.8, "refutes")] + [
        R("C1", f"n{i}", s, "neutral") for i, s in enumerate((0.1, 0.2, 0.3, 0.4))
    ]
    assert choose(rows) == 0.3 and at(rows, 0.3)["removal"] == 0.5


def test_no_threshold_is_chosen_when_the_lowest_fails_recall():
    rows = [
        R("C1", "s", 0.05, "supports"),
        R("C1", "n1", 0.1, "neutral"),
        R("C1", "n2", 0.2, "neutral"),
    ]
    assert choose(rows) is None


def test_a_claim_held_out_must_pass_at_the_others_threshold():
    rows = [
        R("C1", "s", 0.9, "supports"),
        R("C1", "n1", 0.6, "neutral"),
        R("C1", "n2", 0.7, "neutral"),
        R("C2", "s", 0.5, "supports"),
    ] + [R("C2", f"n{i}", s, "neutral") for i, s in enumerate((0.1, 0.2, 0.3))]
    assert choose(rows) == 0.5
    h = held_out(rows)
    assert h["thresholds"] == {"C1": 0.3, "C2": 0.7} and h["failed"] == ["C2"]
    assert not h["passes"] and h["recall"] == 0.5


def test_a_claim_missing_more_than_five_percent_of_its_reference_is_excluded():
    c1 = [R("C1", f"p{i}", 0.5, "refused" if i < 2 else "neutral") for i in range(20)]
    c2 = [
        R("C2", f"p{i}", 0.5, "missing" if i < 1 else "supports" if i < 3 else "neutral")
        for i in range(20)
    ]  # C2 is under the bar and has evidence, so it stays scored
    assert excluded(c1 + c2) == {"C1": "10.0% of the reference refused or missing"}


def test_a_claim_whose_reference_finds_no_evidence_is_excluded_not_scored_as_perfect():
    """It cannot lose evidence, so per-claim recall is a free 1.0, while its neutral passages
    still count toward the removal bar: scoring it buys a pass that risks nothing."""
    empty = [R("C1", f"n{i}", 0.1, "neutral") for i in range(120)]
    real = [R("C2", "s", 0.9, "supports"), R("C2", "n", 0.1, "neutral")]
    assert at(empty + real, 0.2)["per_claim"]["C1"] == 1.0  # the flattering score it gets now
    assert list(excluded(empty + real)) == ["C1"]


def test_handcheck_sample_is_stratified_repeatable_and_holds_every_lost_row():
    rows = (
        [R("C1", f"s{i}", 0.9, "supports") for i in range(5)]
        + [R("C1", f"r{i}", 0.8, "refutes") for i in range(5)]
        + [R("C1", f"m{i}", 0.7, "near_misses") for i in range(5)]
        + [R("C1", f"h{i}", 0.6, "neutral") for i in range(5)]
        + [R("C1", f"l{i}", 0.05, "neutral") for i in range(10)]
        + [R("C1", "lost", 0.01, "supports")]
    )
    picked = handcheck_sample(rows, n=8, seed=0)
    assert Counter(why for _, why in picked) == {
        "supports": 2,
        "refutes": 2,
        "near_misses": 2,
        "neutral, Jev relevant >= 0.5": 2,
        "kept by the reference, dropped at 0.6": 1,
    }
    assert [r.passage_id for r, _ in picked if r.passage_id == "lost"] == ["lost"]
    assert handcheck_sample(rows, n=8, seed=0) == picked
    assert len({r.passage_id for r, _ in picked}) == 9


def write_csv(path, agree, ref):
    import csv

    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, ["n", "reference_prompt", "agree"])
        w.writeheader()
        for i, a in enumerate(agree):
            w.writerow({"n": i, "reference_prompt": ref, "agree": a})
    return path


def test_a_stale_or_short_handcheck_is_not_judged(tmp_path):
    assert (
        handcheck_result(write_csv(tmp_path / "a.csv", ["y"] * 40, "old"), "new")["status"]
        == "NOT JUDGED"
    )
    assert (
        handcheck_result(write_csv(tmp_path / "b.csv", ["y"] * 29 + [""] * 11, "new"), "new")[
            "status"
        ]
        == "NOT JUDGED"
    )
    assert handcheck_result(tmp_path / "missing.csv", "new")["status"] == "NOT JUDGED"


def test_more_than_one_disagreement_in_ten_makes_the_reference_unusable(tmp_path):
    ok = handcheck_result(write_csv(tmp_path / "a.csv", ["y"] * 36 + ["n"] * 4, "r"), "r")
    assert (ok["checked"], ok["disagree"], ok["status"]) == (40, 4, "usable")
    bad = handcheck_result(write_csv(tmp_path / "b.csv", ["y"] * 35 + ["n"] * 5, "r"), "r")
    assert bad["status"] == "unusable"


def test_the_report_says_not_judged_without_a_handcheck(tmp_path):
    rows = [
        R("C1", "s", 0.9, "supports"),
        R("C1", "n1", 0.1, "neutral"),
        R("C1", "n2", 0.2, "neutral"),
    ]
    run = {
        "claims": [{"id": "C1", "text": "t", "claim_sha": "c", "jev_wall_s": 1.0}],
        "batches": {},
    }
    md = report_md(
        rows, run, mongo_db(tmp_path), handcheck_result(tmp_path / "none.csv", "r"), None
    )
    assert md.splitlines()[0] == "# Judge experiment: NOT JUDGED"


def test_rows_from_and_the_handcheck_csv_read_the_stored_decisions(corpus, tmp_path):
    import csv
    from pathlib import Path

    from conftest import FakeClaude

    from doculib.config import JEV_MODEL
    from doculib.jev import JEV_PROMPT_SHA
    from doculib.tools.experiment import rows_from, write_handcheck
    from doculib.verdict import claude_all

    run, db, papers = corpus
    raw = json.loads((Path(__file__).parent / "fixtures" / "jev.json").read_text())
    cands = frozen(run, 0, db, papers)
    for c, score in zip(cands, (0.9, 0.4, 0.1), strict=True):
        reply = json.loads(json.dumps(raw))
        reply["answers"]["relevant"]["noul"] = score
        put(
            db,
            Key("jev", JEV_MODEL, JEV_PROMPT_SHA, claim_sha(CLAIM), c.passage_id, c.sha),
            reply,
            0.2,
            0.00004,
        )
    claude_all(db, FakeClaude(lambda p: ANSWER), CLAIM, cands[:2], OPUS)
    rows = rows_from(run, db, papers)
    assert [(r.relevant, r.ref_bucket, r.cand_bucket) for r in rows] == [
        (0.9, "supports", None),
        (0.4, "supports", None),
        (0.1, "missing", None),
    ]
    path = tmp_path / "hc.csv"
    assert write_handcheck(handcheck_sample(rows[:2], n=4), run, db, path, papers) == 2
    with path.open(newline="") as f:
        first = next(csv.DictReader(f))
    assert (first["bucket"], first["evidence"], first["reference_prompt"]) == (
        "supports",
        "Two.",
        prompt_sha(OPUS),
    )
    assert first["passage"].startswith("PASSAGE (A title., 2021; section: Abstract):\n[2] ")


def test_a_rescued_verdict_is_attributed_to_the_model_that_served_it(corpus):
    """A batch refusal that `reask` rescues is answered by the fallback, not the asked model."""
    from conftest import FakeClaude

    from doculib.tools.experiment import rows_from
    from doculib.verdict import claude_all

    run, db, papers = corpus
    cands = frozen(run, 0, db, papers)
    claude_all(db, FakeClaude(lambda p: ANSWER, served="claude-opus-5"), CLAIM, cands[:1], OPUS)
    assert rows_from(run, db, papers)[0].ref_served == "claude-opus-5"


def test_the_report_counts_each_claim_reference_verdicts_by_serving_model(tmp_path):
    rows = [
        R("C1", "a", 0.9, "supports", ref_served=OPUS),
        R("C1", "b", 0.8, "supports", ref_served="claude-opus-5"),
        R("C1", "n", 0.1, "neutral", ref_served=OPUS),
        R("C2", "c", 0.9, "supports", ref_served=OPUS),
    ]
    run = {
        "claims": [{"id": c, "text": "t", "claim_sha": "c"} for c in ("C1", "C2")],
        "batches": {},
    }
    md = report_md(
        rows, run, mongo_db(tmp_path), handcheck_result(tmp_path / "none.csv", "r"), None
    )
    body = md.split("## Reference verdicts by the model that served them")[1]
    table = [
        [c.strip() for c in ln.strip("|").split("|")]
        for ln in body.splitlines()
        if ln.startswith("|")
    ]
    cols = table[0][1:]  # the fallback earns a column of its own, in whatever order
    counts = {r[0]: dict(zip(cols, r[1:], strict=True)) for r in table[2:]}
    assert counts["C1"] == {OPUS: "2", "claude-opus-5": "1", "not answered": "0"}
    assert counts["C2"] == {OPUS: "1", "claude-opus-5": "0", "not answered": "0"}


def test_a_batch_collected_after_the_prompt_changed_is_refused(corpus, monkeypatch):
    """First-answer-stands would make an old prompt's verdicts permanent under the new hash."""
    from doculib.tools.experiment import collect as collect_

    run, db, papers = corpus
    a = custom_id(claim_sha(CLAIM), frozen(run, 0, db, papers)[0])
    batches = FakeBatches([NS(custom_id=a, result=NS(type="succeeded", message=message()))])
    submit(run, OPUS, db, batches, root=papers)
    assert run["batches"][OPUS][0]["prompt_sha"] == prompt_sha(OPUS)
    monkeypatch.setattr("doculib.tools.experiment.prompt_sha", lambda m: "a-new-prompt")
    with pytest.raises(ExperimentError, match="prompt"):
        collect_(run, OPUS, db, batches, root=papers)
    assert stored(db) == {}


def test_a_collected_verdict_is_a_live_cache_hit(corpus):
    """The batch and the live path must build the same key, or the reference is paid for twice."""
    from conftest import FakeClaude

    from doculib.verdict import claude_all

    run, db, papers = corpus
    cands = frozen(run, 0, db, papers)
    batches = FakeBatches(
        [
            NS(
                custom_id=custom_id(claim_sha(CLAIM), c),
                result=NS(type="succeeded", message=message()),
            )
            for c in cands
        ]
    )
    submit(run, OPUS, db, batches, root=papers)
    collect(run, OPUS, db, batches, root=papers)
    fake = FakeClaude(lambda p: ANSWER)
    out = claude_all(db, fake, CLAIM, cands, OPUS)
    assert fake.calls == [] and all(o is not None for o in out.values())
    assert requests_for(run, OPUS, db, root=papers) == []


def test_the_batch_client_does_not_retry_a_create():
    from doculib.tools.experiment import batches_client

    seen = {}

    class FakeClient:
        messages = NS(batches="retrying")

        def with_options(self, **kw):
            seen.update(kw)
            return NS(messages=NS(batches="no-retry"))

    assert batches_client(FakeClient()) == "no-retry" and seen == {"max_retries": 0}


def test_a_reask_replaces_a_refusal_with_an_answer(corpus):
    from conftest import FakeClaude

    from doculib.tools.experiment import reask

    run, db, papers = corpus
    c = frozen(run, 0, db, papers)[0]
    put(
        db,
        Key("claude", OPUS, prompt_sha(OPUS), claim_sha(CLAIM), c.passage_id, c.sha),
        {"refused": "bio"},
        None,
        None,
    )
    assert reask(run, OPUS, db, FakeClaude(lambda p: ANSWER), papers) == {"asked": 1, "answered": 1}
    assert stored(db)[c.passage_id] == "verdict"


def test_a_call_that_errors_keeps_the_passage_and_caches_nothing(corpus):
    import anthropic

    from doculib.verdict import claude_all

    run, db, papers = corpus
    c = frozen(run, 0, db, papers)[0]

    def boom(p):
        raise anthropic.APIConnectionError(request=None)

    assert claude_all(db, boom, CLAIM, [c], OPUS) == {c.passage_id: None}
    assert db.decisions.count_documents({}) == 0


def test_the_disagreement_rule_ignores_the_rows_jev_would_drop(tmp_path):
    """Those rows ask whether the reference over-kept; they must not condemn the reference."""
    import csv

    path = tmp_path / "hc.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["n", "reference_prompt", "why_sampled", "agree"])
        w.writeheader()
        for i in range(40):
            w.writerow(
                {
                    "n": i,
                    "reference_prompt": "r",
                    "why_sampled": "supports",
                    "agree": "n" if i < 3 else "y",
                }
            )
        for i in range(25):
            w.writerow(
                {
                    "n": 100 + i,
                    "reference_prompt": "r",
                    "why_sampled": "kept by the reference, dropped at 0.3",
                    "agree": "n" if i < 8 else "y",
                }
            )
    r = handcheck_result(path, "r")
    assert (r["checked"], r["disagree"], r["status"]) == (40, 3, "usable")
    assert (r["lost_checked"], r["lost_disagree"]) == (25, 8)


def test_an_unsure_answer_is_not_a_disagreement(tmp_path):
    assert (
        handcheck_result(write_csv(tmp_path / "a.csv", ["not sure"] * 40, "r"), "r")["status"]
        == "NOT JUDGED"
    )
    r = handcheck_result(write_csv(tmp_path / "b.csv", ["y"] * 30 + ["n/a"] * 10, "r"), "r")
    assert (r["checked"], r["disagree"], r["status"]) == (30, 0, "usable")


def test_a_handcheck_saved_with_a_byte_order_mark_still_reads(tmp_path):
    """Excel writes a BOM and non-ASCII characters; the gate must not crash on its own file."""
    path = tmp_path / "hc.csv"
    rows = "".join(f"{i},r,supports,y,µM β\n" for i in range(40))
    path.write_text("n,reference_prompt,why_sampled,agree,comment\n" + rows, encoding="utf-8-sig")
    assert handcheck_result(path, "r")["status"] == "usable"


def test_the_report_hands_over_the_exact_drop_tuple(corpus):
    _, db, _ = corpus
    rows = [R("C1", "s", 0.9, "supports"), R("C1", "r", 0.8, "refutes")] + [
        R("C1", f"n{i}", s, "neutral") for i, s in enumerate((0.1, 0.2, 0.30000000000000004, 0.4))
    ]
    run = {"claims": [{"id": "C1", "text": "t", "claim_sha": "c"}], "batches": {}}
    hc = {"checked": 40, "disagree": 0, "status": "usable", "why": ""}
    md = report_md(rows, run, db, hc, None)
    assert md.splitlines()[0] == "# Judge experiment: PASS at 0.30000000000000004"
    assert 'DROP = (0.30000000000000004, "' + JEV_PROMPT_SHA + '", "m")' in md
    assert "1 claim scored" in md


# --- any model as the judge ---

LUNA, HAIKU = "gpt-6-luna", "claude-haiku-5-5"


def with_claims(run, *claims):
    """The corpus run's three passages frozen under each claim, as C1, C2, ..."""
    hits = run["claims"][0]["hits"]
    return {
        "claims": [
            {
                "id": f"C{k}",
                "text": "t",
                "claim": c.model_dump(),
                "claim_sha": claim_sha(c),
                "hits": hits,
            }
            for k, c in enumerate(claims, 1)
        ],
        "batches": {},
    }


def nth(k):
    return CLAIM.model_copy(update={"claim": f"{CLAIM.claim} ({k})"})


def keep(db, model, cs, c, served=None, latency=None, **v):
    """A stored verdict as claude_iter or collect store it, costing $0.001."""
    v = VERDICT | v
    put(
        db,
        verdict_key(model, cs, c),
        {
            "verdict": v,
            "evidence": v["evidence_lines"],
            "dropped_lines": [],
            "usage": {"input_tokens": 1, "output_tokens": 1, "served_by": served or model},
        },
        latency,
        0.001,
    )


def tables(md):
    """Each markdown table: its header, then its rows, as lists of cells."""
    out, cur = [], []
    for ln in [*md.splitlines(), ""]:
        if ln.startswith("|"):
            cur.append([c.strip() for c in ln.strip("|").split("|")])
        elif cur:
            out, cur = [*out, [cur[0], *cur[2:]]], []
    return out


def test_rows_from_scores_any_candidate(corpus):
    run, db, papers = corpus
    run = with_claims(run, nth(1), nth(2))
    for i in range(2):
        for c in frozen(run, i, db, papers):
            for m, label in ((OPUS, "supports"), (LUNA, "refutes"), (HAIKU, "neutral")):
                keep(db, m, run["claims"][i]["claim_sha"], c, label=label)
    luna = rows_from(run, db, papers, candidate=LUNA)
    assert len(luna) == 6 and {(r.ref_bucket, r.cand_bucket) for r in luna} == {
        ("supports", "refutes")
    }
    assert {r.cand_bucket for r in rows_from(run, db, papers)} == {"neutral"}


def test_current_routing_ignores_the_organism_when_the_claim_names_none(corpus):
    run, db, papers = corpus
    run = with_claims(run, CLAIM.model_copy(update={"organism": None}), CLAIM)
    for i in range(2):
        for m in (OPUS, HAIKU):
            keep(
                db,
                m,
                run["claims"][i]["claim_sha"],
                frozen(run, i, db, papers)[0],
                organism_match="no",
            )

    def buckets(**kw):
        return [
            (r.claim_id, r.ref_bucket, r.cand_bucket)
            for r in rows_from(run, db, papers, **kw)
            if r.ref_bucket != "missing"
        ]

    assert buckets() == [("C1", "near_misses", "near_misses"), ("C2", "near_misses", "near_misses")]
    assert buckets(current_routing=True) == [
        ("C1", "supports", "supports"),
        ("C2", "near_misses", "near_misses"),
    ]


def test_judge_model_asks_only_what_is_missing_and_stops_at_the_cap(corpus, capsys):
    from conftest import FakeClaude

    from doculib.llm import cost

    run, db, papers = corpus
    run = with_claims(run, nth(1), nth(2), nth(3))
    keep(db, LUNA, run["claims"][0]["claim_sha"], frozen(run, 0, db, papers)[0])
    fake = FakeClaude(lambda p: ANSWER)
    one = cost(LUNA, {"input_tokens": 100, "output_tokens": 50, "served_by": LUNA})  # a fake call
    out = experiment.judge_model(run, LUNA, db, fake, max_usd=4 * one, root=papers)
    assert len(fake.calls) == 5 and {p["model"] for p in fake.calls} == {LUNA}  # a claim is 3
    assert out["claims"] == {
        "C1": {"judged": 2, "refused": 0, "failed": 0},
        "C2": {"judged": 3, "refused": 0, "failed": 0},
    }
    assert out["stopped_at_cap"] is True and out["spent_usd"] == pytest.approx(5 * one)
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("C1") and printed[1].startswith("C2") and "cap" in printed[-1]


def test_compare_reports_both_candidates_side_by_side(corpus):
    run, db, papers = corpus
    cs = run["claims"][0]["claim_sha"]
    p1, p2, p3 = frozen(run, 0, db, papers)
    keep(db, OPUS, cs, p1)
    keep(db, OPUS, cs, p2, served="claude-opus-5", label="refutes")  # a rescued refusal
    keep(db, OPUS, cs, p3, label="neutral", evidence_lines=[])
    keep(db, LUNA, cs, p1)
    keep(db, LUNA, cs, p2, label="neutral", evidence_lines=[])
    put(db, verdict_key(LUNA, cs, p3), {"refused": "openai:refusal"}, None, 0.001)
    # luna's calls, a cut-off one among them
    record(
        db,
        [
            (verdict_key(LUNA, cs, c), {"served_by": LUNA}, 0.001, s, outcome)
            for c, s, outcome in (
                (p1, 1.0, "answer"),
                (p2, 2.0, "answer"),
                (p3, 3.0, "refused"),
                (p3, 4.0, "cut_off"),
            )
        ],
    )
    keep(db, HAIKU, cs, p1, entity_match="no")  # a near miss
    keep(db, HAIKU, cs, p2, label="refutes", evidence_lines=[2, 3])
    keep(db, HAIKU, cs, p3)
    run["batches"][HAIKU] = [{"collected": True}]
    lat = {"claims": {"C01": {HAIKU: {"call_median_s": 1.8, "call_p90_s": 2.4}}}}
    md = experiment.compare(run, db, LUNA, lat, root=papers)
    main, split = tables(md)
    got = {r[0]: r[1:] for r in main[1:]}
    assert main[0][1:] == [
        "rows both decided",
        "agreement",
        "kept",
        "kept: same",
        "kept: neutral",
        "kept: elsewhere",
        "evidence overlap",
        "refused",
        "stored $",
        "paid $",
        "median s",
        "p90 s",
        "latency over",
    ]
    assert got[LUNA] == [
        "2",
        "0.500",
        "2",
        "0.500",
        "0.500",
        "0.000",
        "1.000",
        "1",
        "0.003",
        "0.004",
        "2.50",
        "4.00",
        "4 calls",
    ]
    assert got[HAIKU] == [
        "3",
        "0.333",
        "2",
        "0.500",
        "0.000",
        "0.500",
        "0.500",
        "0",
        "0.003 (batch price)",
        "-",
        "1.80",
        "2.40",
        "1 claims in latency.json",
    ]
    by = {(r[0], r[1]): r[2:] for r in split[1:]}
    assert by[(OPUS, LUNA)] == ["1", "1.000", "1", "1.000", "0.000", "0.000", "1.000", "1"]
    assert by[("claude-opus-5", LUNA)] == ["1", "0.000", "1", "0.000", "1.000", "0.000", "-", "0"]
    assert by[(OPUS, HAIKU)][:2] == ["2", "0.000"] and by[("claude-opus-5", HAIKU)][:2] == [
        "1",
        "1.000",
    ]
    assert "bucket agreement 0.333 on 3 rows" in md and "0.888" in md


def test_the_judge_command_builds_no_anthropic_client(corpus, monkeypatch):
    from doculib.config import EFFORT

    run, db, papers = corpus

    def never():
        raise AssertionError("an Anthropic client was built")

    monkeypatch.setattr(experiment, "anthropic_client", never)
    monkeypatch.setattr("doculib.llm.anthropic_client", never)
    monkeypatch.setattr("doculib.llm.openai_client", lambda: NS(responses=NS(create=never)))
    on_test = TEST.model_copy(update={"data": papers.parent})  # never the real run or database
    monkeypatch.setattr(experiment, "get_settings", lambda: on_test)
    monkeypatch.setattr(experiment, "load_run", lambda path: run)
    monkeypatch.setattr(experiment, "connect", lambda url, name: db)
    monkeypatch.setitem(EFFORT, LUNA, "medium")
    experiment.main(["judge", "--model", LUNA, "--effort", "high", "--max-usd", "0"])
    assert EFFORT[LUNA] == "high"  # in every verdict key from here on
