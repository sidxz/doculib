import sqlite3

from conftest import HIT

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
