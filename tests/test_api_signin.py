"""The API with ORCID sign-in on: who may ask, and how often."""

import json
import time

import httpx
import pytest
from conftest import jev_reply
from fastapi.testclient import TestClient
from test_summary import INFO, FakeStream

from doculib.web import orcid
from doculib.web.site import SignIn, Site

IRIS = "0000-0002-1825-0097"
OTHER = "0000-0001-5109-3700"
SIGNIN = SignIn("s", "APP-TEST", "orcid-secret", "https://doculib.example")
# only the iDs on the list sign in
LISTED = Site(signin=SIGNIN, collaborators=frozenset({IRIS, OTHER}))
ASK = {"claim": "Is DnaN a target in non-replicating M. tuberculosis?"}


def orcid_and_jev(request: httpx.Request) -> httpx.Response:
    """ORCID's token URL vouches for IRIS when the code is "ok"; anything else is Jev."""
    if request.url.path == "/oauth/token":
        if b"code=ok" in request.content:
            return httpx.Response(200, json={"orcid": IRIS, "name": "Iris Quill"})
        return httpx.Response(401, json={"error": "invalid_grant"})
    return httpx.Response(200, json=jev_reply(0.9))


@pytest.fixture
def signing(claims_app):
    """make(site=…, **kw): a TestClient over https on a site with sign-in on."""

    def make(site: Site | None = None, **kw) -> TestClient:
        app = claims_app(
            site=site or LISTED,
            signed_in=False,  # the session cookie says who
            http=httpx.Client(transport=httpx.MockTransport(orcid_and_jev)),
            **kw,
        )
        return TestClient(app, base_url="https://testserver")

    return make


def signed_in(c: TestClient, who: str = IRIS) -> TestClient:
    c.cookies.set(orcid.SESSION_COOKIE, orcid.make_session(SIGNIN.secret, who))
    return c


def cookie_attributes(response: httpx.Response, name: str) -> dict[str, str]:
    """One Set-Cookie header's attributes, names lower-cased; flags map to ''."""
    for header in response.headers.get_list("set-cookie"):
        first, *rest = (part.strip() for part in header.split(";"))
        if first.split("=", 1)[0] == name:
            return {k.lower(): v for k, _, v in (p.partition("=") for p in rest)}
    raise AssertionError(f"no Set-Cookie for {name}")


def start(c: TestClient, next_path: str = "/x") -> str:
    """Start a sign-in; the state ORCID would send back."""
    r = c.get("/auth/orcid", params={"next": next_path}, follow_redirects=False)
    assert r.status_code == 302
    return r.headers["location"].split("state=")[1].split("&")[0]


def test_signed_out_the_page_and_me_are_served_and_nothing_else(signing):
    c = signing()
    assert c.get("/").status_code == 200
    me = c.get("/v1/me").json()
    assert me["signin"] is True and me["orcid"] is None
    assert c.post("/v1/claims/support/stream", json=ASK).status_code == 401
    assert c.post("/v1/claims/summarize", json={}).status_code == 401
    assert c.get("/v1/papers/111/pdf-link").status_code == 401


def test_a_session_names_the_viewer(signing, tiny_corpus):
    c = signed_in(signing())
    r = c.post("/v1/claims/support/stream", json=ASK)
    assert r.status_code == 200 and json.loads(r.text.splitlines()[-1])["event"] == "done"
    assert tiny_corpus[1].runs.find_one()["viewer"] == IRIS
    assert c.get("/v1/me").json()["orcid"] == IRIS


def test_a_tampered_or_expired_session_is_signed_out(signing):
    c = signing()
    good = orcid.make_session(SIGNIN.secret, IRIS)
    for cookie in (
        good[:-1] + ("0" if good[-1] != "0" else "1"),
        orcid.make_session(SIGNIN.secret, IRIS, now=time.time() - 31 * 86400),
    ):
        c.cookies.set(orcid.SESSION_COOKIE, cookie)
        assert c.post("/v1/claims/support/stream", json=ASK).status_code == 401
        assert c.get("/v1/me").json()["orcid"] is None


def test_signin_serves_none_of_the_routes_the_page_does_not_use(signing):
    c = signed_in(signing())
    assert c.get("/v1/search", params={"q": "x"}).status_code == 404
    assert c.get("/v1/papers/PMID111").status_code == 404
    assert c.post("/v1/claims/support", json=ASK).status_code in (404, 405)
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_sign_in_sends_the_reader_to_orcid(signing):
    r = signing().get("/auth/orcid", params={"next": "/x"}, follow_redirects=False)
    assert r.status_code == 302
    assert r.headers["location"].startswith("https://orcid.org/oauth/authorize?")
    attrs = cookie_attributes(r, orcid.STATE_COOKIE)
    assert {"httponly", "secure"} <= set(attrs) and attrs["samesite"].lower() == "lax"
    assert attrs["path"] == "/" and attrs["max-age"] == "600" and "domain" not in attrs


def test_the_callback_signs_in_and_returns_to_the_public_url(signing):
    c = signing()
    back = c.get(
        "/auth/orcid/callback",
        params={"code": "ok", "state": start(c, "/x?y=1")},
        follow_redirects=False,
    )
    assert back.status_code == 302 and back.headers["location"] == "https://doculib.example/x?y=1"
    attrs = cookie_attributes(back, orcid.SESSION_COOKIE)
    assert {"httponly", "secure"} <= set(attrs) and attrs["samesite"].lower() == "lax"
    assert attrs["max-age"] == str(int(orcid.SESSION_SECONDS)) and "domain" not in attrs
    assert cookie_attributes(back, orcid.STATE_COOKIE)["max-age"] == "0"
    me = c.get("/v1/me").json()
    assert me["orcid"] == IRIS and me["name"] == "Iris Quill"


def test_an_iD_not_on_the_list_is_turned_away_at_the_callback(signing):
    c = signing(Site(signin=SIGNIN, collaborators=frozenset({OTHER})))  # ORCID vouches for IRIS
    back = c.get(
        "/auth/orcid/callback", params={"code": "ok", "state": start(c)}, follow_redirects=False
    )
    assert back.headers["location"] == "https://doculib.example/x?signin=denied"
    sets = back.headers.get_list("set-cookie")
    assert not [h for h in sets if h.startswith(orcid.SESSION_COOKIE + "=")]
    assert c.get("/v1/me").json()["orcid"] is None


def test_a_session_for_an_iD_not_on_the_list_is_signed_out(signing):
    c = signed_in(signing(Site(signin=SIGNIN, collaborators=frozenset({OTHER}))))  # IRIS's
    assert c.post("/v1/claims/support/stream", json=ASK).status_code == 401
    assert c.get("/v1/papers/111/pdf-link").status_code == 401
    assert c.get("/v1/me").json()["orcid"] is None


def test_a_callback_whose_state_does_not_match_goes_home_failed(signing):
    c = signing()
    start(c)
    for state in ("forged", "café"):
        back = c.get(
            "/auth/orcid/callback", params={"code": "ok", "state": state}, follow_redirects=False
        )
        assert back.headers["location"] == "https://doculib.example/?signin=failed"
        assert not any(
            h.startswith(orcid.SESSION_COOKIE + "=") for h in back.headers.get_list("set-cookie")
        )
        assert c.get("/v1/me").json()["orcid"] is None


def test_a_failed_exchange_returns_to_its_page_failed(signing):
    c = signing()
    back = c.get(
        "/auth/orcid/callback",
        params={"code": "bad", "state": start(c, "/?x=1")},
        follow_redirects=False,
    )
    assert back.headers["location"] == "https://doculib.example/?x=1&signin=failed"
    assert c.get("/v1/me").json()["orcid"] is None


def test_a_crafted_next_comes_back_home(signing):
    c = signing()
    back = c.get(
        "/auth/orcid/callback",
        params={"code": "ok", "state": start(c, "//evil.example/steal")},
        follow_redirects=False,
    )
    assert back.headers["location"] == "https://doculib.example/"


def test_sign_out_clears_the_session(signing):
    c = signing()
    c.get("/auth/orcid/callback", params={"code": "ok", "state": start(c)})
    assert c.get("/v1/me").json()["orcid"] == IRIS
    r = c.post("/auth/signout")
    assert r.status_code == 204 and cookie_attributes(r, orcid.SESSION_COOKIE)["max-age"] == "0"
    me = c.get("/v1/me").json()
    assert me["orcid"] is None and me["name"] is None


def test_without_signin_there_is_no_sign_in_route(claims_app):
    c = TestClient(claims_app(site=Site()))
    assert c.get("/auth/orcid", follow_redirects=False).status_code == 404


def asked(c: TestClient, db) -> dict:
    """The run of one streamed ask by the session's viewer."""
    r = c.post("/v1/claims/support/stream", json=ASK)
    return db.runs.find_one({"_id": json.loads(r.text.splitlines()[0])["id"]})


def summary_of(run: dict, **source) -> dict:
    item = run["response"]["supports"][0]
    return {
        "claim": ASK["claim"],
        "run_id": run["_id"],
        "sources": [
            {"n": 1, "side": "supports", "text": "INJECTED", "passage_id": item["passage_id"]}
            | source
        ],
    }


def test_a_signed_in_summary_needs_the_callers_own_finished_run(signing, tiny_corpus):
    db = tiny_corpus[1]
    c = signed_in(signing(stream_call=FakeStream("Yes\n\nSupported [1].", INFO)))
    run = asked(c, db)
    body = summary_of(run)
    assert c.post("/v1/claims/summarize", json=body | {"run_id": None}).status_code == 422
    db.runs.update_one({"_id": run["_id"]}, {"$set": {"viewer": OTHER}})
    assert c.post("/v1/claims/summarize", json=body).status_code == 404
    db.runs.update_one({"_id": run["_id"]}, {"$set": {"viewer": IRIS, "status": "running"}})
    assert c.post("/v1/claims/summarize", json=body).status_code == 409
    db.runs.update_one({"_id": run["_id"]}, {"$set": {"status": "done"}})
    for n in (2, 3, 7):  # different requests, so none is from the cache: no limit counts them
        assert c.post("/v1/claims/summarize", json=summary_of(run, n=n)).status_code == 200


def test_a_signed_in_summary_refuses_a_passage_its_run_did_not_return(signing, tiny_corpus):
    c = signed_in(signing(stream_call=FakeStream("Yes\n\nSupported [1].", INFO)))
    run = asked(c, tiny_corpus[1])
    r = c.post("/v1/claims/summarize", json=summary_of(run, passage_id="PMID999:1-2"))
    assert r.status_code == 422


def test_a_signed_in_summary_sends_the_model_only_the_runs_text(signing, tiny_corpus):
    fake = FakeStream("Yes\n\nSupported [1].", INFO)
    c = signed_in(signing(stream_call=fake))
    run = asked(c, tiny_corpus[1])
    assert c.post("/v1/claims/summarize", json=summary_of(run)).status_code == 200
    [params] = fake.calls
    text = params["messages"][0]["content"]
    assert run["response"]["supports"][0]["evidence"] in text and "INJECTED" not in text


def test_a_signed_in_summary_runs_on_the_route_it_asked_for(signing, tiny_corpus):
    from doculib.web.deps import get_stream_calls

    seen = []
    app_keys = {"openrouter": "o-key", "anthropic": "a-key"}
    c = signed_in(signing(keys=app_keys))
    c.app.dependency_overrides[get_stream_calls] = lambda: (
        lambda route, key: seen.append((route, key)) or FakeStream("Yes\n\nSupported [1].", INFO)
    )
    run = asked(c, tiny_corpus[1])
    body = summary_of(run) | {"model": "claude-haiku-5-5"}
    assert c.post("/v1/claims/summarize", json=body | {"route": "anthropic"}).status_code == 200
    assert seen == [("anthropic", "a-key")]
    r = c.post("/v1/claims/summarize", json=summary_of(run, n=2) | {"route": "openai"})
    assert r.status_code == 409 and r.json()["detail"] == "No OpenAI key saved; add one in Settings"
    assert len(seen) == 1
