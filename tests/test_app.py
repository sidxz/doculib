"""The app factory: what it builds, what it serves, and what it needs to start."""

import inspect
import os
import threading
from dataclasses import replace
from functools import partial
from types import SimpleNamespace as NS

import httpx
import pytest
from conftest import ROOT_PATHS, SIGNIN_SITE, TEST, FakeClaude, answer, make_app, mongo_db, served
from fastapi.testclient import TestClient

from doculib import runs
from doculib.web import orcid
from doculib.web.answers import SupportRequest
from doculib.web.app import create_app
from doculib.web.deps import get_db, get_http, get_search
from doculib.web.streams import CLEANUP, support_lines


def test_the_page_and_signed_out_me_answer_with_mongo_down():
    down = TEST.model_copy(update={"mongo_url": "mongodb://127.0.0.1:1"})
    with TestClient(create_app(settings=down, site=SIGNIN_SITE)) as c:  # the lifespan runs too
        assert c.get("/").status_code == 200
        assert c.get("/v1/me").json()["orcid"] is None
        assert c.get("/health").status_code == 503


def test_the_shared_http_client_keeps_no_cookie():  # one viewer's provider cookie, another's call
    http = get_http(NS(app=make_app()))
    request = httpx.Request("GET", "https://openrouter.ai/api/v1/key")
    http.cookies.extract_cookies(
        httpx.Response(200, headers={"set-cookie": "sid=abc; Path=/"}, request=request)
    )
    assert len(http.cookies) == 0


def test_the_lifespan_closes_the_client_it_built():
    app = create_app(TEST, SIGNIN_SITE)
    with TestClient(app):
        http = app.state.clients.setdefault("http", httpx.Client())
    assert http.is_closed


def test_a_reader_who_leaves_is_recorded_as_abandoned(three_passages):
    papers, db, events = three_passages
    req = SupportRequest(claim="Is DnaN a target?")
    run_id = runs.start(db, "someone", req.as_run(TEST), streamed=True)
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
    app = make_app()  # no sign-in: the routes a signed-in site leaves out
    app.dependency_overrides[get_search] = lambda: lambda q, e, n, v: []
    app.dependency_overrides[get_db] = lambda: mongo_db(tmp_path)
    assert TestClient(app).get("/v1/search", params={"q": "x"}).json()["results"] == []


def test_a_route_a_flag_turns_off_is_neither_served_nor_described():
    app = create_app(TEST, replace(SIGNIN_SITE, add_paper=False))
    paths = app.openapi()["paths"]
    off = {
        "/v1/papers/{pmid}/pdf",
        "/v1/papers/{pmid}/pdf/stream",
        "/v1/papers",
        "/v1/claims/support",
    }
    assert not off & paths.keys()
    assert {
        "/v1/claims/support/stream",
        "/v1/claims/review",
        "/v1/models",
        "/v1/me",
    } <= paths.keys()


@pytest.mark.parametrize(
    "name",
    [
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_BASE_URL",  # would send a person's key to another host
        "OPENAI_ORG_ID",  # would add a header
    ],
)
def test_the_server_will_not_start_with_a_model_variable_in_its_environment(name, monkeypatch):
    monkeypatch.setenv(name, "x")
    with pytest.raises(RuntimeError, match=name):
        create_app(TEST, SIGNIN_SITE)


def test_the_server_will_not_start_with_a_model_key_in_its_env_file(tmp_path, monkeypatch):
    env = tmp_path / "env"
    env.write_text("OPENAI_API_KEY=x\n")
    monkeypatch.setenv("DOCULIB_ENV", str(env))
    monkeypatch.setitem(os.environ, "OPENAI_API_KEY", "")  # so teardown removes what load_env adds
    monkeypatch.delitem(os.environ, "OPENAI_API_KEY")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        create_app(TEST, SIGNIN_SITE)


def test_api_routes_live_under_v1():
    paths = {p for _, p in served(create_app(TEST, SIGNIN_SITE))}
    assert all(p.startswith("/v1/") or p in ROOT_PATHS for p in paths)
    assert orcid.CALLBACK == "/auth/orcid/callback"  # the one ORCID redirects to: registered
    assert ("GET", "/auth/orcid/callback") in served(create_app(TEST, SIGNIN_SITE))
