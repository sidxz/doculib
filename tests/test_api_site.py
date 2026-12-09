"""The site in the API: uploads are the one flag, and no allowance counts a question."""

import json

from conftest import SIGNIN_SITE, served
from fastapi.testclient import TestClient
from test_summary import INFO, FakeStream

from doculib.web.site import Site

ASK = {"claim": "Is DnaN a target in non-replicating M. tuberculosis?"}
OFF = Site(add_paper=False)
PDF = {
    ("GET", "/v1/papers/{pmid}/pdf"),
    ("PUT", "/v1/papers/{pmid}/pdf"),
    ("DELETE", "/v1/papers/{pmid}/pdf"),
    ("PUT", "/v1/papers/{pmid}/pdf/stream"),
}


def test_review_and_models_are_served_on_a_signed_in_site(claims_app):
    app = claims_app(site=SIGNIN_SITE)
    assert TestClient(app).get("/v1/models").status_code == 200
    assert {("POST", "/v1/claims/review"), ("GET", "/v1/papers/{pmid}/pdf-link")} | PDF <= served(
        app
    )


def test_a_signed_in_viewer_asks_without_any_count(claims_app, tiny_corpus):
    c = TestClient(claims_app(site=SIGNIN_SITE))
    for _ in range(60):
        assert c.post("/v1/claims/support/stream", json=ASK).status_code == 200
    assert tiny_corpus[1].runs.count_documents({}) == 60


def test_a_third_summary_of_one_answer_is_allowed(claims_app, tiny_corpus):
    fake = FakeStream("Yes\n\nSupported [1].", INFO)
    c = TestClient(claims_app(site=SIGNIN_SITE, stream_call=fake))
    r = c.post("/v1/claims/support/stream", json=ASK)
    run_id = json.loads(r.text.splitlines()[0])["id"]
    item = tiny_corpus[1].runs.find_one({"_id": run_id})["response"]["supports"][0]
    for n in (1, 2, 3):  # different sources, so none is from the cache
        src = {"n": n, "side": "supports", "text": "x", "passage_id": item["passage_id"]}
        r = c.post(
            "/v1/claims/summarize", json={"claim": ASK["claim"], "run_id": run_id, "sources": [src]}
        )
        assert r.status_code == 200


def test_add_paper_off_serves_no_pdf_routes(claims_app):
    app = claims_app(site=Site(add_paper=False))
    assert not PDF & served(app) and ("GET", "/v1/papers/{pmid}/pdf-link") in served(app)
    c = TestClient(app)
    for r in (
        c.get("/v1/papers/111/pdf"),
        c.put("/v1/papers/111/pdf", content=b"%PDF"),
        c.delete("/v1/papers/111/pdf"),
        c.put("/v1/papers/111/pdf/stream", content=b"%PDF"),
    ):
        assert r.status_code in (404, 405)


def test_me_has_no_allowance_or_flags_but_uploads(claims_app):
    r = TestClient(claims_app(site=SIGNIN_SITE, signed_in=False)).get("/v1/me")
    assert set(r.json()) == {
        "signin",
        "orcid",
        "name",
        "add_paper",
        "footer_links",
        "analytics",
        "agreed",
        "keys",
    }


def test_health_pings_the_database(claims_app):
    assert TestClient(claims_app(site=OFF)).get("/health").json() == {"status": "ok"}


def test_models_lists_what_each_route_serves_for_each_step(claims_app):
    r = TestClient(claims_app()).get("/v1/models").json()["routes"]
    assert r["anthropic"]["judge"] == ["claude-opus-5-5", "claude-haiku-5-5"]
    assert "gpt-6-luna" in r["openrouter"]["judge"] and "gpt-6-luna" in r["openai"]["judge"]
    assert not any(m.startswith("gpt-") for m in r["anthropic"]["review"])
    assert "ergo-1.0" in r["openrouter"]["claim"] and "ergo-1.0" in r["openrouter"]["summary"]
    assert "gemini-4-argon" not in r["openai"]["summary"] + r["anthropic"]["summary"]
    assert "command-a-plus" in r["openrouter"]["judge"]
    assert "command-a-plus" not in r["openai"]["judge"]
