"""The app factory: what it builds, what it serves, and what it needs to start."""

import inspect
import threading
from functools import partial

import httpx
from conftest import ROOT_PATHS, SIGNIN_SITE, TEST, FakeClaude, answer, mongo_db, served
from fastapi.testclient import TestClient

from doculib import runs
from doculib.web import orcid
from doculib.web.answers import SupportRequest
from doculib.web.app import create_app
from doculib.web.deps import get_db, get_search
from doculib.web.site import Site
from doculib.web.streams import CLEANUP, support_lines


def test_the_page_and_signed_out_me_answer_with_mongo_down():
    down = TEST.model_copy(update={"mongo_url": "mongodb://127.0.0.1:1"})
    with TestClient(create_app(settings=down, site=SIGNIN_SITE)) as c:  # the lifespan runs too
        assert c.get("/").status_code == 200
        assert c.get("/v1/me").json()["orcid"] is None
        assert c.get("/health").status_code == 503


def test_the_lifespan_closes_the_client_it_built():
    app = create_app(TEST, Site())
    with TestClient(app):
        http = app.state.clients.setdefault("http", httpx.Client())
    assert http.is_closed


def test_a_reader_who_leaves_is_recorded_as_abandoned(three_passages):
    papers, db, events = three_passages
    req = SupportRequest(claim="Is DnaN a target?")
    run_id = runs.start(db, "local", req.as_run(TEST), streamed=True)
    lines = support_lines(
        events(FakeClaude(answer)), req, papers, TEST, run_id, partial(runs.finish, db, run_id)
    )
    next(lines)
    next(lines)
    lines.close()
    for t in threading.enumerate():
        if t.name == CLEANUP:
            t.join(10)
    assert db.runs.find_one({"_id": run_id})["status"] == "abandoned"


def test_create_app_takes_only_settings_and_site():
    assert list(inspect.signature(create_app).parameters) == ["settings", "site"]


def test_a_provider_can_be_overridden(tmp_path):
    app = create_app(TEST, Site())
    app.dependency_overrides[get_search] = lambda: lambda q, e, n, v: []
    app.dependency_overrides[get_db] = lambda: mongo_db(tmp_path)
    assert TestClient(app).get("/v1/search", params={"q": "x"}).json()["results"] == []


def test_a_route_a_flag_turns_off_is_neither_served_nor_described():
    app = create_app(TEST, Site(add_paper=False, review=False, settings=False))
    paths = app.openapi()["paths"]
    off = {
        "/v1/papers/{pmid}/pdf",
        "/v1/papers/{pmid}/pdf/stream",
        "/v1/claims/review",
        "/v1/models",
    }
    assert not off & paths.keys()
    assert {"/v1/claims/support/stream", "/v1/papers/{pmid}/pdf-link", "/v1/me"} <= paths.keys()


def test_api_routes_live_under_v1():
    for site in (Site(), SIGNIN_SITE):
        paths = {p for _, p in served(create_app(TEST, site))}
        assert all(p.startswith("/v1/") or p in ROOT_PATHS for p in paths)
    assert orcid.CALLBACK == "/auth/orcid/callback"  # the one ORCID redirects to: registered
    assert ("GET", "/auth/orcid/callback") in served(create_app(TEST, SIGNIN_SITE))
