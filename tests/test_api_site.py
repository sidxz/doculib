"""The flags in the API: a route a flag turns off is not served, and with Settings off every
choice is the server's."""

import json

from conftest import TEST
from fastapi.testclient import TestClient
from test_summary import INFO, REQ, FakeStream

from doculib.config import DEFAULT_MODELS, SUMMARY_EFFORT
from doculib.web.site import Site

ASK = {"claim": "Is DnaN a target in non-replicating M. tuberculosis?"}
OFF = Site(settings=False, add_paper=False, review=False)
PDF = {
    ("GET", "/papers/{pmid}/pdf"),
    ("PUT", "/papers/{pmid}/pdf"),
    ("DELETE", "/papers/{pmid}/pdf"),
    ("PUT", "/papers/{pmid}/pdf/stream"),
}


def routes(app) -> set[tuple[str, str]]:
    """The (method, path) pairs the app describes (app.routes holds each included router whole)."""
    return {(m.upper(), path) for path, ops in app.openapi()["paths"].items() for m in ops}


def test_todays_site_serves_every_route(claims_app):
    app = claims_app(site=Site())
    assert TestClient(app).get("/models").status_code == 200
    assert {("POST", "/claims/review"), ("GET", "/papers/{pmid}/pdf-link")} | PDF <= routes(app)


def test_settings_off_serves_no_models_and_pins_every_choice(claims_app, tiny_corpus):
    c = TestClient(claims_app(site=Site(settings=False)))
    assert c.get("/models").status_code == 404
    r = c.post(
        "/claims/support/stream",
        json=ASK
        | {
            "claim_model": "claude-haiku-5-5",
            "judge_model": "claude-haiku-5-5",
            "fresh": True,
            "reread_flagged": False,
        },
    )
    assert r.status_code == 200 and json.loads(r.text.splitlines()[-1])["event"] == "done"
    request = tiny_corpus[1].runs.find_one()["request"]
    assert (request["claim_model"], request["judge_model"]) == (
        DEFAULT_MODELS["claim"],
        DEFAULT_MODELS["judge"],
    )
    assert request["fresh"] is False and request["reread_flagged"] is True


def test_settings_on_keeps_the_requests_choices(claims_app, tiny_corpus):
    c = TestClient(claims_app(site=Site()))
    c.post("/claims/support/stream", json=ASK | {"judge_model": "claude-haiku-5-5"})
    assert tiny_corpus[1].runs.find_one()["request"]["judge_model"] == "claude-haiku-5-5"


def test_settings_off_pins_the_summary(claims_app):
    fake = FakeStream("Yes\n\nSupported [1].", INFO)
    r = TestClient(claims_app(site=Site(settings=False), stream_call=fake)).post(
        "/claims/summarize",
        json=REQ | {"model": "claude-haiku-5-5", "effort": "high", "fresh": True},
    )
    assert r.status_code == 200
    [params] = fake.calls
    assert params["model"] == DEFAULT_MODELS["summary"]
    assert params["output_config"]["effort"] == SUMMARY_EFFORT


def test_add_paper_off_serves_no_pdf_routes(claims_app):
    app = claims_app(site=Site(add_paper=False))
    assert not PDF & routes(app) and ("GET", "/papers/{pmid}/pdf-link") in routes(app)
    c = TestClient(app)
    for r in (
        c.get("/papers/111/pdf"),
        c.put("/papers/111/pdf", content=b"%PDF"),
        c.delete("/papers/111/pdf"),
        c.put("/papers/111/pdf/stream", content=b"%PDF"),
    ):
        assert r.status_code in (404, 405)


def test_review_off_serves_no_review(claims_app):
    assert (
        TestClient(claims_app(site=Site(review=False))).post("/claims/review", json={}).status_code
        == 404
    )


def test_me_says_which_panels_exist(claims_app):
    link = {"label": "P", "url": "https://e.org"}
    site = Site(settings=False, add_paper=False, review=False, footer_links=(link,))
    assert TestClient(claims_app(site=site)).get("/me").json() == {
        "signin": False,
        "orcid": None,
        "name": None,
        "per_day": None,
        "left": None,
        "settings": False,
        "add_paper": False,
        "review": False,
        "footer_links": [link],
        "analytics": None,
    }
    assert TestClient(claims_app(site=Site())).get("/me").json() | {"footer_links": []} == {
        "signin": False,
        "orcid": None,
        "name": None,
        "per_day": None,
        "left": None,
        "settings": True,
        "add_paper": True,
        "review": True,
        "footer_links": [],
        "analytics": None,
    }


def test_health_pings_the_database(claims_app):
    assert TestClient(claims_app(site=OFF)).get("/health").json() == {"status": "ok"}


def test_the_app_reads_its_site_from_the_settings_when_given_none(claims_app):
    app = claims_app(settings=TEST.model_copy(update={"review": "off"}))
    assert TestClient(app).post("/claims/review", json={}).status_code == 404
