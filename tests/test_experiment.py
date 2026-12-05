import json
import sqlite3
from types import SimpleNamespace as NS

import pytest
from conftest import CLAIM, REC

from doculib import experiment
from doculib.claims import claim_sha
from doculib.db import rebuild
from doculib.decisions import Key, open_decisions, put
from doculib.experiment import ExperimentError, collect, custom_id, frozen, requests_for, submit
from doculib.folders import build_paper
from doculib.verdict import prompt_sha

OPUS = "claude-opus-5-5"
VERDICT = {"label": "supports", "evidence_lines": [3], "entity_match": "yes",
           "organism_match": "yes", "condition_match": "yes", "passage_entity": "DnaN",
           "passage_organism": "M. tuberculosis", "evidence_kind": "own_data",
           "strength": "strong", "note": "x"}
ANSWER = json.dumps(VERDICT)


@pytest.fixture
def corpus(tmp_path):
    """Three abstract-only papers, one passage each, frozen into a one-claim run."""
    papers, db = tmp_path / "papers", tmp_path / "c.sqlite"
    for pmid in (111, 222, 333):
        build_paper(REC | {"pmid": pmid}, None, None, papers)
    rebuild(db, papers)
    rows = sqlite3.connect(db).execute(
        "SELECT id, paper_id, first_line, last_line, section, kind, sha FROM passages ORDER BY id")
    hits = [{"passage_id": r[0], "paper_id": r[1], "first": r[2], "last": r[3], "section": r[4],
             "kind": r[5], "score": 0.5, "sha": r[6]} for r in rows]
    run = {"claims": [{"id": "C01", "text": "t", "claim": CLAIM.model_dump(),
                       "claim_sha": claim_sha(CLAIM), "query": "q", "hits": hits}],
           "batches": {}}
    return run, open_decisions(db), db, papers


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
    return NS(stop_reason=stop_reason, model=OPUS, usage=NS(input_tokens=1000, output_tokens=500),
              stop_details=NS(category=category) if category else None,
              content=[NS(type="text", text=text)] if text else [])


def stored(con):
    return {pid: next(iter(json.loads(resp))) for pid, resp in con.execute(
        "SELECT passage_id, response FROM decisions WHERE stage = 'claude'")}


def test_requests_are_addressed_by_content_and_skip_decided_passages(corpus):
    run, con, db, papers = corpus
    cands = frozen(run, 0, db, papers)
    assert len(cands) == 3
    put(con, Key("claude", OPUS, prompt_sha(OPUS), claim_sha(CLAIM), cands[0].passage_id,
                 cands[0].sha), {"refused": "bio"}, None, None)
    reqs = requests_for(run, OPUS, con, db_path=db, root=papers)
    assert [cid for cid, _ in reqs] == [custom_id(claim_sha(CLAIM), c) for c in cands[1:]]
    assert all(len(cid) == 33 for cid, _ in reqs)
    assert reqs[0][1]["model"] == OPUS and "fallbacks" not in reqs[0][1]
    flipped = run | {"claims": [run["claims"][0] | {"hits": run["claims"][0]["hits"][::-1]}]}
    assert sorted(requests_for(flipped, OPUS, con, db_path=db, root=papers)) == sorted(reqs)


def test_collect_maps_results_in_any_order_and_stores_answers_and_refusals(corpus):
    run, con, db, papers = corpus
    a, b, c = (custom_id(claim_sha(CLAIM), x) for x in frozen(run, 0, db, papers))
    batches = FakeBatches([
        NS(custom_id=c, result=NS(type="errored", error=NS(type="api_error"))),
        NS(custom_id=b, result=NS(type="succeeded", message=message(
            "refusal", text=None, category="bio"))),
        NS(custom_id=a, result=NS(type="succeeded", message=message()))])
    submit(run, OPUS, con, batches, db_path=db, root=papers)
    counts = collect(run, OPUS, con, batches, db_path=db, root=papers)
    assert stored(con) == {"PMID111:2-4": "verdict", "PMID222:2-4": "refused"}
    assert (counts["answered"], counts["refused"], counts["failed"]) == (1, 1, 1)
    assert run["batches"][OPUS][0]["collected"] is True
    cost = con.execute("SELECT cost_usd FROM decisions WHERE passage_id = 'PMID111:2-4'").fetchone()
    assert cost[0] == pytest.approx((1000 * 4 + 500 * 20) / 1e6 / 2)   # batch: half price


def test_a_result_for_a_passage_whose_text_changed_is_not_stored(corpus):
    run, con, db, papers = corpus
    a = custom_id(claim_sha(CLAIM), frozen(run, 0, db, papers)[0])
    batches = FakeBatches([NS(custom_id=a, result=NS(type="succeeded", message=message()))])
    submit(run, OPUS, con, batches, db_path=db, root=papers)
    sqlite3.connect(db).execute("UPDATE passages SET sha = 'stale' WHERE id = 'PMID111:2-4'") \
        .connection.commit()
    assert collect(run, OPUS, con, batches, db_path=db, root=papers)["changed"] == 1
    assert stored(con) == {}


def test_submit_refuses_over_the_cap_or_with_a_batch_uncollected(corpus, monkeypatch):
    run, con, db, papers = corpus
    monkeypatch.setattr(experiment, "MAX_SPEND_USD", 0.001)
    with pytest.raises(ExperimentError, match="cap"):
        submit(run, OPUS, con, FakeBatches(), db_path=db, root=papers)
    monkeypatch.setattr(experiment, "MAX_SPEND_USD", 60.0)
    batches = FakeBatches()
    assert submit(run, OPUS, con, batches, dry_run=True, db_path=db, root=papers)["n"] == 3
    assert batches.created == [] and run["batches"] == {}
    submit(run, OPUS, con, batches, db_path=db, root=papers)
    assert len(batches.created[0]) == 3 and run["batches"][OPUS][0]["id"] == "b1"
    with pytest.raises(ExperimentError, match="uncollected"):
        submit(run, OPUS, con, batches, db_path=db, root=papers)
