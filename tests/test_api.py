import pytest
from fastapi.testclient import TestClient

from doculib.api import create_app
from doculib.db import rebuild
from doculib.folders import build_paper

REC = {"pmid": 111, "pmcid": None, "doi": None, "title": "A title.",
       "abstract": "BACKGROUND: One. Two.\nRESULTS: Three.", "journal": "J Test", "date": "2021-07-15",
       "year": 2021, "authors": [], "pub_types": ["Journal Article"], "mesh": [], "is_book": False}
HIT = {"passage_id": "PMID111:2-4", "score": 0.5, "paper_id": "PMID111", "first": 2, "last": 4,
       "section": "Abstract", "kind": "abstract"}


@pytest.fixture
def client(tmp_path):
    papers, db = tmp_path / "papers", tmp_path / "c.sqlite"
    build_paper(REC, None, None, papers)
    rebuild(db, papers)
    asked = []

    def stub(q, edition, limit):
        asked.append((q, edition, limit))
        return [HIT]

    c = TestClient(create_app(stub, db, papers))
    c.asked = asked
    return c


def test_search_joins_the_text_and_the_paper(client):
    r = client.get("/search", params={"q": "one", "limit": 7}).json()
    assert client.asked == [("one", "personal", 7)]
    assert (r["query"], r["edition"]) == ("one", "personal") and set(r["timing_ms"]) == {"search", "total"}
    hit = r["results"][0]
    assert hit["lines"] == [2, 4] and hit["text"] == ["BACKGROUND: One.", "Two.", "RESULTS: Three."]
    assert hit["paper"] == {"id": "PMID111", "title": "A title.", "journal": "J Test", "year": 2021,
                            "date": "2021-07-15", "doi": None, "pmid": 111, "pmcid": None,
                            "license_code": None, "has_fulltext": False, "is_retracted": False,
                            "pub_types": ["Journal Article"]}


def test_bad_input_is_rejected(client):
    assert client.get("/search", params={"q": "x", "edition": "secret"}).status_code == 422
    assert client.get("/search", params={"q": "x", "limit": 5000}).status_code == 422
    assert client.get("/search", params={"q": ""}).status_code == 422
    assert client.asked == []


def test_paper_lookup_respects_the_edition_and_rejects_odd_ids(client):
    assert client.get("/papers/PMID111").json()["lines"][0] == "A title."
    assert client.get("/papers/PMID111", params={"edition": "public"}).status_code == 404
    assert client.get("/papers/PMC404").status_code == 404
    assert client.get("/papers/..%2F..%2Fetc").status_code == 404
    assert client.get("/papers/PMID111x").status_code == 404


def test_search_serves_no_hit_that_sqlite_does_not_back(tmp_path):
    papers, db = tmp_path / "papers", tmp_path / "c.sqlite"
    build_paper(REC, None, None, papers)
    rebuild(db, papers)
    ghost = HIT | {"passage_id": "PMID111:9-9", "first": 9, "last": 9}
    c = TestClient(create_app(lambda q, edition, limit: [HIT, ghost], db, papers))
    assert c.get("/search", params={"q": "x", "edition": "public"}).json()["results"] == []
    assert [h["passage_id"] for h in c.get("/search", params={"q": "x"}).json()["results"]] == [
        "PMID111:2-4"]
