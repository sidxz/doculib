import time

import pytest
from conftest import HIT, REC, TEST, VIEWER, FakeClaude, answer, corpus, make_app
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path):
    papers, db = corpus(tmp_path, REC)
    asked = []

    def stub(q, edition, limit, viewer):
        asked.append((q, edition, limit, viewer))
        return [HIT]

    c = TestClient(make_app(search_fn=stub, db=db, root=papers))
    c.asked = asked
    return c


def test_search_joins_the_text_and_the_paper(client):
    r = client.get("/v1/search", params={"q": "one", "limit": 7}).json()
    assert client.asked == [("one", "personal", 7, VIEWER)]
    assert (r["query"], r["edition"]) == ("one", "personal") and set(r["timing_ms"]) == {
        "search",
        "total",
    }
    hit = r["results"][0]
    assert hit["lines"] == [2, 4] and hit["text"] == ["BACKGROUND: One.", "Two.", "RESULTS: Three."]
    assert hit["paper"] == {
        "id": "PMID111",
        "title": "A title.",
        "journal": "J Test",
        "year": 2021,
        "date": "2021-07-15",
        "doi": None,
        "pmid": 111,
        "pmcid": None,
        "license_code": None,
        "has_fulltext": False,
        "is_retracted": False,
        "pub_types": ["Journal Article"],
        "source": "pubmed",
        "design": None,
        "design_source": None,
        "citations": None,
    }


def test_bad_input_is_rejected(client):
    assert client.get("/v1/search", params={"q": "x", "edition": "secret"}).status_code == 422
    assert client.get("/v1/search", params={"q": "x", "limit": 5000}).status_code == 422
    assert client.get("/v1/search", params={"q": ""}).status_code == 422
    assert client.asked == []


def test_paper_lookup_respects_the_edition_and_rejects_odd_ids(client):
    paper = client.get("/v1/papers/PMID111").json()
    assert paper["lines"][0] == "A title."
    assert (paper["meta"]["design_source"], paper["meta"]["citations"]) == (None, None)
    assert client.get("/v1/papers/PMID111", params={"edition": "public"}).status_code == 404
    assert client.get("/v1/papers/PMC404").status_code == 404
    assert client.get("/v1/papers/..%2F..%2Fetc").status_code == 404
    assert client.get("/v1/papers/PMID111x").status_code == 404


def test_search_serves_no_hit_that_the_database_does_not_back(tmp_path):
    papers, db = corpus(tmp_path, REC)
    ghost = HIT | {"passage_id": "PMID111:9-9", "first": 9, "last": 9}
    c = TestClient(
        make_app(search_fn=lambda q, edition, limit, viewer: [HIT, ghost], db=db, root=papers)
    )
    assert c.get("/v1/search", params={"q": "x", "edition": "public"}).json()["results"] == []
    assert [h["passage_id"] for h in c.get("/v1/search", params={"q": "x"}).json()["results"]] == [
        "PMID111:2-4"
    ]


def test_database_down_is_a_503(tiny_corpus, monkeypatch):
    """With the server down, each request that needs the database ends on the 503 within one
    3 s server-selection timeout, connecting as the real app does."""
    papers, _ = tiny_corpus
    down = TEST.model_copy(update={"mongo_url": "mongodb://127.0.0.1:1", "mongo_db": "x"})
    c = TestClient(
        make_app(
            settings=down, search_fn=lambda q, e, n, v: [HIT], root=papers, call=FakeClaude(answer)
        )
    )
    took = {}
    for method, path, body in (
        ("GET", "/v1/papers/PMID111", None),
        ("GET", "/v1/search?q=x", None),
        ("POST", "/v1/claims/support", {"claim": "Is DnaN a target?"}),
    ):
        t = time.perf_counter()
        r = c.request(method, path, json=body)
        took[path] = round(time.perf_counter() - t, 1)
        assert r.status_code == 503 and "doculib-mongo" in r.json()["detail"], (path, r.text)
    assert max(took.values()) < 5, took
