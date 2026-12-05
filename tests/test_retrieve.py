import sqlite3

from conftest import HIT, REC

from doculib.db import connect, rebuild
from doculib.folders import build_paper
from doculib.retrieve import candidates


def test_candidates_keep_only_backed_hits_in_the_edition(tiny_corpus):
    papers, db = tiny_corpus
    ghost = HIT | {"passage_id": "PMID111:9-9", "first": 9, "last": 9}
    got = candidates([HIT, ghost], "personal", db, papers)
    assert [c.passage_id for c in got] == ["PMID111:2-4"]
    c = got[0]
    assert c.lines == ["BACKGROUND: One.", "Two.", "RESULTS: Three."]
    assert c.sha == sqlite3.connect(db).execute(
        "SELECT sha FROM passages WHERE id = 'PMID111:2-4'").fetchone()[0]
    assert c.paper["id"] == "PMID111" and c.score == 0.5
    assert candidates([HIT], "public", db, papers) == []  # an abstract-only paper is personal


def test_a_passage_whose_text_no_longer_matches_its_sha_is_dropped(tiny_corpus):
    papers, db = tiny_corpus
    con = sqlite3.connect(db)
    con.execute("UPDATE passages SET sha = 'stale' WHERE id = 'PMID111:2-4'")
    con.commit()
    assert candidates([HIT], "personal", db, papers) == []


def test_a_paper_carries_its_design_and_citations(tiny_corpus):
    papers, db = tiny_corpus
    c = candidates([HIT], "personal", db, papers)[0]
    assert (c.paper["design"], c.paper["design_source"], c.paper["citations"]) == (None, None, None)
    assert c.paper["source"] == "pubmed"
    con = connect(db)
    con.execute("INSERT INTO paper_meta VALUES (111, 'in_vitro', 0.9, 42)")
    con.commit()
    c = candidates([HIT], "personal", db, papers)[0]
    assert (c.paper["design"], c.paper["design_source"], c.paper["citations"]) == ("in_vitro", "jev", 42)


def test_pubmed_types_outrank_a_jev_label(tiny_corpus):
    papers, db = tiny_corpus
    build_paper(REC | {"pmid": 222, "pub_types": ["Review"]}, None, None, papers)
    rebuild(db, papers)
    con = connect(db)
    con.execute("INSERT INTO paper_meta VALUES (222, 'cohort', 0.9, 3)")
    con.commit()
    hit = HIT | {"passage_id": "PMID222:2-4", "paper_id": "PMID222"}
    c = candidates([hit], "personal", db, papers)[0]
    assert (c.paper["design"], c.paper["design_source"], c.paper["citations"]) == (
        "review", "pubmed", 3)


def test_rebuild_keeps_the_ranking_metadata(tiny_corpus):
    papers, db = tiny_corpus
    con = connect(db)
    con.execute("INSERT INTO paper_meta VALUES (111, 'animal', 0.8, 7)")
    con.commit()
    con.close()
    rebuild(db, papers)
    assert connect(db).execute("SELECT design, citations FROM paper_meta").fetchall() == [("animal", 7)]
