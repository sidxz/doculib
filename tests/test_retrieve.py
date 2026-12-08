from conftest import HIT, REC

from doculib.db import rebuild
from doculib.folders import build_paper
from doculib.retrieve import candidates, visible


def test_candidates_keep_only_backed_hits_in_the_edition(tiny_corpus):
    papers, db = tiny_corpus
    ghost = HIT | {"passage_id": "PMID111:9-9", "first": 9, "last": 9}
    got = candidates([HIT, ghost], "personal", db, papers)
    assert [c.passage_id for c in got] == ["PMID111:2-4"]
    c = got[0]
    assert c.lines == ["BACKGROUND: One.", "Two.", "RESULTS: Three."]
    assert c.sha == db.papers.find_one("PMID111")["passages"][0]["sha"]
    assert c.paper["id"] == "PMID111" and c.score == 0.5
    assert candidates([HIT], "public", db, papers) == []  # an abstract-only paper is personal


def test_a_passage_whose_text_no_longer_matches_its_sha_is_dropped(tiny_corpus):
    papers, db = tiny_corpus
    db.papers.update_one({"_id": "PMID111"}, {"$set": {"passages.0.sha": "stale"}})
    assert candidates([HIT], "personal", db, papers) == []


def test_a_paper_carries_its_design_and_citations(tiny_corpus):
    papers, db = tiny_corpus
    c = candidates([HIT], "personal", db, papers)[0]
    assert (c.paper["design"], c.paper["design_source"], c.paper["citations"]) == (None, None, None)
    assert c.paper["source"] == "pubmed"
    db.paper_meta.insert_one({"_id": 111, "design": "in_vitro", "design_p": 0.9, "citations": 42})
    c = candidates([HIT], "personal", db, papers)[0]
    assert (c.paper["design"], c.paper["design_source"], c.paper["citations"]) == (
        "in_vitro",
        "jev",
        42,
    )


def test_pubmed_types_outrank_a_jev_label(tiny_corpus):
    papers, db = tiny_corpus
    build_paper(REC | {"pmid": 222, "pub_types": ["Review"]}, None, None, papers)
    rebuild(db, papers)
    db.paper_meta.insert_one({"_id": 222, "design": "cohort", "design_p": 0.9, "citations": 3})
    hit = HIT | {"passage_id": "PMID222:2-4", "paper_id": "PMID222"}
    c = candidates([hit], "personal", db, papers)[0]
    assert (c.paper["design"], c.paper["design_source"], c.paper["citations"]) == (
        "review",
        "pubmed",
        3,
    )


def test_rebuild_keeps_the_ranking_metadata(tiny_corpus):
    papers, db = tiny_corpus
    db.paper_meta.insert_one({"_id": 111, "design": "animal", "design_p": 0.8, "citations": 7})
    rebuild(db, papers)
    assert [(m["design"], m["citations"]) for m in db.paper_meta.find()] == [("animal", 7)]


def test_a_viewer_sees_the_corpus_and_its_own_uploads_only(tiny_corpus):
    _, db = tiny_corpus
    up = "UP111-0123456789ab"
    db.uploads.insert_one({"_id": up, "owners": ["local", "carol"]})
    assert visible(db, "PMID111", None)["_id"] == visible(db, "PMID111", "bob")["_id"] == "PMID111"
    assert visible(db, up, "local")["_id"] == visible(db, up, "carol")["_id"] == up
    assert visible(db, up, "bob") is None and visible(db, up, None) is None
    assert visible(db, "PMID222", "local") is None
