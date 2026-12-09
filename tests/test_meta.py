import json
import shutil

import httpx
import pytest
from conftest import REC, corpus, no_sleep

from doculib.config import JEV_MODEL
from doculib.meta import DESIGN_QUESTION, ICiteError, classify_designs, cost_of, fetch_citations
from doculib.rank import DESIGNS


def fake(replies: list, status: int = 200):
    """An httpx client answering every request with the next reply (the last one repeats).

    Requests from a thread pool arrive in any order; pass workers=1 when replies differ.
    """
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, json=replies[min(len(calls), len(replies)) - 1])

    return httpx.Client(transport=httpx.MockTransport(handle)), calls


def meta_rows(db):
    return [
        (m["_id"], m.get("design"), m.get("design_p"), m.get("citations"))
        for m in db.paper_meta.find().sort("_id")
    ]


@pytest.fixture
def jev_env(monkeypatch):
    no_sleep(monkeypatch, "doculib.jev")


def design_reply(choice="in_vitro", p=0.91, cost=0.00002):
    return {
        "model": "m",
        "usage": {"cost": cost},
        "answers": {"design": {"type": "choice", "choice": choice, "probabilities": {choice: p}}},
    }


def test_citations_are_stored_and_unknown_pmids_stay_null(tiny_corpus):
    _, db = tiny_corpus
    http, calls = fake([{"data": []}, {"data": [{"pmid": 111, "citation_count": 258}]}])
    assert fetch_citations(db, http, pause=0) == 0 and meta_rows(db) == []  # citations null
    assert fetch_citations(db, http, pause=0) == 1
    assert meta_rows(db) == [(111, None, None, 258)]
    url = str(calls[-1].url)
    assert "pmids=111" in url and "fl=pmid,citation_count" in url
    assert fetch_citations(db, http, pause=0) == 0 and len(calls) == 2


def test_a_null_citation_count_stays_null_and_the_rest_are_stored(tmp_path):
    _, db = corpus(tmp_path, REC, {**REC, "pmid": 222})
    http, _ = fake(
        [{"data": [{"pmid": 111, "citation_count": 258}, {"pmid": 222, "citation_count": None}]}]
    )
    assert fetch_citations(db, http, pause=0) == 1
    assert meta_rows(db) == [(111, None, None, 258)]


@pytest.mark.parametrize(
    "reply",
    [
        {"oops": 1},
        {"data": {"pmid": 111}},
        {"data": [{"pmid": 111, "citation_count": 2}, {"pmid": "222"}]},
        {"data": [{"pmid": 111, "citation_count": "many"}]},
    ],
)
def test_an_unexpected_icite_reply_raises_and_stores_nothing(tiny_corpus, reply):
    _, db = tiny_corpus
    http, _ = fake([reply])
    with pytest.raises(ICiteError):
        fetch_citations(db, http, pause=0)
    assert meta_rows(db) == []


def test_citations_never_overwrite_a_design(tiny_corpus):
    _, db = tiny_corpus
    db.paper_meta.insert_one({"_id": 111, "design": "animal", "design_p": 0.8, "citations": None})
    http, _ = fake([{"data": [{"pmid": 111, "citation_count": 258}]}])
    fetch_citations(db, http, pause=0)
    assert meta_rows(db) == [(111, "animal", 0.8, 258)]


def test_design_question_offers_exactly_the_ranked_designs():
    assert set(DESIGN_QUESTION["design"]["criteria"]) == set(DESIGNS)


def test_a_silent_paper_gets_jevs_design(tiny_corpus, jev_env):
    papers, db = tiny_corpus
    db.paper_meta.insert_one({"_id": 111, "design": None, "design_p": None, "citations": 7})
    http, calls = fake([design_reply()])
    res = classify_designs(db, http, key="test-key", root=papers, max_usd=1.0)
    assert res == {"done": 1, "failed": 0, "spent_usd": 0.00002, "remaining": 0}
    assert meta_rows(db) == [(111, "in_vitro", 0.91, 7)]
    body = json.loads(calls[0].content)
    assert body["state"] == "TITLE: A title.\nABSTRACT: BACKGROUND: One. Two. RESULTS: Three."
    assert (body["model"], body["questions"]) == (JEV_MODEL, DESIGN_QUESTION)
    assert calls[0].headers["Authorization"] == "Bearer test-key"
    assert (
        classify_designs(db, http, key="test-key", root=papers, max_usd=1.0)["done"] == 0
        and len(calls) == 1
    )


def test_a_paper_pubmed_already_labels_is_never_sent(tmp_path, jev_env):
    papers, db = corpus(tmp_path, {**REC, "pub_types": ["Review"]})
    http, calls = fake([design_reply()])
    res = classify_designs(db, http, key="test-key", root=papers, max_usd=1.0)
    assert calls == [] and res["remaining"] == 0 and meta_rows(db) == []


def test_the_spend_cap_stops_between_batches(tmp_path, jev_env):
    papers, db = corpus(
        tmp_path,
        *(
            {**REC, "pmid": pmid, "year": year}
            for pmid, year in ((111, 2020), (222, 2022), (333, 2021))
        ),
    )
    http, calls = fake([design_reply(cost=0.01)])
    res = classify_designs(db, http, key="test-key", root=papers, max_usd=0.015, batch=1)
    assert len(calls) == 2 and res["remaining"] == 1
    assert [r[0] for r in meta_rows(db)] == [222, 333]  # the oldest paper is the one left


@pytest.mark.parametrize(
    "answer",
    [
        {"type": "refusal"},
        {"type": "choice", "choice": "mouse", "probabilities": {}},  # undeclared
        "in_vitro",  # malformed
        {"type": "choice", "choice": "in_vitro", "probabilities": {"in_vitro": "high"}},
        {"type": "choice", "choice": "in_vitro", "probabilities": ["in_vitro"]},
    ],
)
def test_a_refused_design_is_stored_as_other(tiny_corpus, jev_env, answer):
    papers, db = tiny_corpus
    http, _ = fake([{"model": "m", "usage": {"cost": 0.00001}, "answers": {"design": answer}}])
    assert classify_designs(db, http, key="test-key", root=papers, max_usd=1.0)["done"] == 1
    assert meta_rows(db) == [(111, "other", 0.0, None)]


def test_a_broken_paper_or_a_malformed_reply_does_not_stop_the_run(tmp_path, jev_env):
    papers, db = corpus(tmp_path, *({**REC, "pmid": pmid} for pmid in (111, 222, 333)))
    shutil.rmtree(papers / "PMID333")
    malformed = {"model": "m", "usage": {"cost": 0.01}, "answers": {"design": "in_vitro"}}
    http, calls = fake([design_reply(cost=0.01), malformed])
    res = classify_designs(db, http, key="test-key", root=papers, max_usd=1.0, workers=1)
    assert res == {"done": 2, "failed": 1, "spent_usd": 0.02, "remaining": 1}
    assert len(calls) == 2  # none for the paper whose folder is gone
    assert meta_rows(db) == [(111, "in_vitro", 0.91, None), (222, "other", 0.0, None)]


@pytest.mark.parametrize("usage", [{}, {"usage": "n/a"}, {"usage": {"cost": None}}])
def test_replies_without_a_cost_stop_the_run_after_their_batch(tmp_path, jev_env, usage):
    papers, db = corpus(tmp_path, *({**REC, "pmid": pmid} for pmid in (111, 222, 333)))
    http, calls = fake([{"model": "m", "answers": design_reply()["answers"], **usage}])
    res = classify_designs(db, http, key="test-key", root=papers, max_usd=1.0, batch=2)
    assert len(calls) == 2 and len(meta_rows(db)) == 2
    assert res == {"done": 2, "failed": 0, "spent_usd": 0.0, "remaining": 1}


def test_a_dead_key_stops_the_run(tmp_path, jev_env):
    papers, db = corpus(tmp_path, *({**REC, "pmid": pmid} for pmid in (111, 222, 333)))
    http, calls = fake([{"error": "no key"}], status=401)
    res = classify_designs(db, http, key="test-key", root=papers, max_usd=1.0, batch=2)
    assert len(calls) == 2 and meta_rows(db) == []
    assert res == {"done": 0, "failed": 2, "spent_usd": 0.0, "remaining": 3}


@pytest.mark.parametrize(
    "c,usd", [(float("nan"), 0.0), (float("inf"), 0.0), (-0.5, 0.0), (True, 0.0), (0.25, 0.25)]
)
def test_only_a_finite_non_negative_number_is_a_cost(c, usd):
    assert cost_of({"usage": {"cost": c}}) == usd


def test_citations_and_designs_can_be_fetched_for_named_papers_only(tmp_path, jev_env):
    papers, db = corpus(tmp_path, REC, {**REC, "pmid": 222})
    http, calls = fake([{"data": [{"pmid": 222, "citation_count": 3}]}])
    assert fetch_citations(db, http, pause=0, pmids=[222]) == 1
    assert len(calls) == 1 and "pmids=222&" in str(calls[0].url)
    http, calls = fake([design_reply()])
    assert (
        classify_designs(db, http, key="test-key", root=papers, max_usd=1.0, pmids=[222])["done"]
        == 1
    )
    assert len(calls) == 1 and meta_rows(db) == [(222, "in_vitro", 0.91, 3)]


def test_meta_has_no_design_subcommand():
    from doculib.tools import meta

    with pytest.raises(SystemExit) as e:
        meta.main(["design", "--max-usd", "1"])
    assert e.value.code == 2
