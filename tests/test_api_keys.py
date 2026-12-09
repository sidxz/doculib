"""Keys over HTTP: paste, Connect OpenRouter, remove, /v1/me showing each by its last four, and an
ask on the key its viewer saved."""

import json
from dataclasses import replace
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from conftest import SIGNIN_SITE, VIEWER, FakeClaude, answer, keeping_jev
from fastapi.testclient import TestClient

from doculib import keys
from doculib.web import openrouter, orcid
from doculib.web.deps import AGREEMENT, get_calls

SITE = replace(SIGNIN_SITE, collaborators=frozenset({VIEWER}))
SECRET = SITE.signin.secret
PASTED = "sk-ant-secret-9999"
ORKEY = "not-a-real-key-1234"


def provider(status=200, orkey=ORKEY, log=None):
    def handler(r: httpx.Request) -> httpx.Response:
        if log is not None:
            log.append(r)
        if r.url.path == "/api/v1/auth/keys":
            ok = b"GOODCODE" in r.read()
            return httpx.Response(200 if ok else 403, json={"key": orkey} if ok else {})
        return httpx.Response(status, json={})

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def make(tiny_corpus, claims_app):
    def build(signed_in=True, **kw):
        c = TestClient(
            claims_app(site=SITE, signed_in=signed_in, **{"http": provider()} | kw),
            base_url="https://testserver",
            follow_redirects=False,
        )
        # /v1/me reads the session cookie itself, as the page's own request does
        if signed_in:
            c.cookies.set(orcid.SESSION_COOKIE, orcid.make_session(SECRET, VIEWER))
        return c

    return build


def agree(db, viewer):
    db.agreements.insert_one({"_id": viewer, "version": AGREEMENT})


def stored(tiny_corpus, route):
    db = tiny_corpus[1]
    return keys.load(db, keys.cipher(SECRET), VIEWER).get(route)


def connect(c):
    r = c.get("/auth/openrouter")
    state = r.headers["location"].split("state=")[1].split("&")[0]
    return r, state


def test_a_pasted_key_is_checked_saved_and_shown_by_its_last_four(make, tiny_corpus):
    c = make()
    r = c.put("/v1/keys/anthropic", json={"key": f"  {PASTED}\n"})
    assert r.status_code == 200 and r.json() == {"route": "anthropic", "shown": "…9999"}
    assert stored(tiny_corpus, "anthropic") == PASTED
    me = c.get("/v1/me").json()
    assert me["keys"] == {"openrouter": None, "anthropic": "…9999", "openai": None}
    assert PASTED not in json.dumps(me)


def test_a_key_the_provider_rejects_is_not_saved_and_the_detail_has_no_key(make, tiny_corpus):
    c = make(http=provider(status=401))
    r = c.put("/v1/keys/openai", json={"key": PASTED})
    assert r.status_code == 422 and r.json() == {
        "detail": "OpenAI did not accept this key, so check it and try again"
    }
    assert PASTED not in r.text and stored(tiny_corpus, "openai") is None


@pytest.mark.parametrize(
    "pasted", ["sk-ant-\nsecret-9999", "sk-ant-sécret-9999", "sk-ant secret 9"]
)
def test_a_key_that_is_not_printable_ascii_is_refused_without_asking_the_provider(
    make, tiny_corpus, pasted
):
    log: list = []
    c = make(http=provider(log=log))
    r = c.put("/v1/keys/anthropic", json={"key": pasted})
    assert r.status_code == 422 and pasted not in r.text
    assert log == [] and stored(tiny_corpus, "anthropic") is None


@pytest.mark.parametrize("pasted", ["short", "k" * 501])
def test_a_key_too_short_or_too_long_is_refused_and_not_echoed(make, pasted):
    r = make().put("/v1/keys/anthropic", json={"key": pasted})
    assert r.status_code == 422 and pasted not in r.text


def test_connect_redirects_to_openrouter_with_a_signed_state_cookie(make):
    c = make()
    r, state = connect(c)
    assert r.status_code == 302
    assert r.headers["location"].startswith("https://openrouter.ai/auth?")
    assert (
        "callback_url=https%3A%2F%2Fdoculib.example%2Fauth%2Fopenrouter%2Fcallback"
        in (r.headers["location"])
    )
    cookie = c.cookies.get(openrouter.STATE_COOKIE)
    assert openrouter.read_state(SECRET, cookie)[0] == state
    header = next(h for h in r.headers.get_list("set-cookie") if h.startswith("doculib_openrouter"))
    for flag in ("Secure", "HttpOnly", "SameSite=lax", "Max-Age=600"):
        assert flag.lower() in header.lower()


def test_the_callback_saves_the_key_and_returns_to_settings(make, tiny_corpus):
    log: list = []
    c = make(http=provider(log=log))
    redirect, state = connect(c)
    challenge = parse_qs(urlparse(redirect.headers["location"]).query)["code_challenge"][0]
    r = c.get("/auth/openrouter/callback", params={"code": "GOODCODE", "state": state})
    assert r.status_code == 302 and r.headers["location"] == "https://doculib.example/settings"
    assert stored(tiny_corpus, "openrouter") == ORKEY
    assert openrouter.STATE_COOKIE not in c.cookies
    sent = json.loads(log[0].content)  # the verifier, not the nonce, goes to OpenRouter
    assert sent["code"] == "GOODCODE" and openrouter.challenge(sent["code_verifier"]) == challenge
    assert ORKEY not in r.text and "GOODCODE" not in r.headers["location"]


def test_a_callback_with_a_wrong_state_or_a_used_code_saves_nothing_and_keeps_the_old_key(
    make, tiny_corpus
):
    c = make()
    keys.save(tiny_corpus[1], keys.cipher(SECRET), VIEWER, "openrouter", "old-key-0000")
    failed = "https://doculib.example/settings?openrouter=failed"
    _, state = connect(c)
    r = c.get("/auth/openrouter/callback", params={"code": "GOODCODE", "state": "wrong"})
    assert r.headers["location"] == failed
    _, state = connect(c)
    r = c.get("/auth/openrouter/callback", params={"code": "USED", "state": state})
    assert r.headers["location"] == failed
    c.cookies.clear()  # no state cookie at all
    r = c.get("/auth/openrouter/callback", params={"code": "GOODCODE", "state": state})
    assert r.headers["location"] == failed
    assert stored(tiny_corpus, "openrouter") == "old-key-0000"


def test_a_state_made_for_another_viewer_saves_nothing(make, tiny_corpus):
    c = make()
    _, state = connect(c)
    c.cookies.clear()  # the state cookie Connect set is replaced by one made for someone else
    c.cookies.set(
        openrouter.STATE_COOKIE, openrouter.make_state(SECRET, state, "VER", "0000-0001-5109-3700")
    )
    r = c.get("/auth/openrouter/callback", params={"code": "GOODCODE", "state": state})
    assert r.headers["location"] == "https://doculib.example/settings?openrouter=failed"
    assert stored(tiny_corpus, "openrouter") is None
    other = keys.load(tiny_corpus[1], keys.cipher(SECRET), "0000-0001-5109-3700")
    assert other == {}


def test_me_shows_a_key_that_wont_decrypt_as_not_saved(make, tiny_corpus):
    keys.save(tiny_corpus[1], keys.cipher("another secret"), VIEWER, "openai", "sk-other-1234")
    r = make().get("/v1/me")
    assert r.status_code == 200 and r.json()["keys"]["openai"] is None


def test_removing_a_key(make, tiny_corpus):
    c = make()
    c.put("/v1/keys/anthropic", json={"key": PASTED})
    assert c.delete("/v1/keys/anthropic").json() == {"route": "anthropic", "removed": True}
    assert c.delete("/v1/keys/anthropic").json() == {"route": "anthropic", "removed": False}
    assert c.get("/v1/me").json()["keys"]["anthropic"] is None


def test_an_unknown_route_is_422(make):
    assert make().put("/v1/keys/nowhere", json={"key": PASTED}).status_code == 422


def test_signed_out_none_of_the_key_routes_answer(make):
    c = make(signed_in=False)
    assert c.put("/v1/keys/anthropic", json={"key": PASTED}).status_code == 401
    assert c.delete("/v1/keys/anthropic").status_code == 401
    r = c.get("/auth/openrouter")
    assert r.status_code == 302 and r.headers["location"].startswith(
        "https://doculib.example/auth/orcid"
    )
    r = c.get("/auth/openrouter/callback", params={"code": "x", "state": "y"})
    assert r.headers["location"] == "https://doculib.example/?signin=failed"
    assert any(
        h.startswith("doculib_openrouter=") and "max-age=0" in h.lower()
        for h in r.headers.get_list("set-cookie")
    )
    assert c.get("/v1/me").json()["keys"] is None


ASK = {"claim": "Is DnaN a target in non-replicating M. tuberculosis?"}


def test_a_malformed_saved_key_reads_as_not_saved_and_an_ask_is_a_409(make, tiny_corpus):
    tiny_corpus[1].keys.insert_one({"_id": VIEWER, "openrouter": {"last4": "…1234"}})  # no enc
    agree(tiny_corpus[1], VIEWER)
    c = make(keys=None)
    assert c.get("/v1/me").json()["keys"]["openrouter"] is None
    assert c.post("/v1/claims/support/stream", json=ASK).status_code == 409


def test_a_signed_in_ask_runs_on_the_key_that_viewer_saved(make, tiny_corpus):
    db, f = tiny_corpus[1], keys.cipher(SECRET)
    keys.save(db, f, VIEWER, "openrouter", "sk-or-mine-1111")
    keys.save(db, f, "0000-0001-5109-3700", "openrouter", "sk-or-theirs-2222")
    agree(db, VIEWER)
    log, sent = [], set()

    def factory(route, key):
        log.append((route, key))
        return FakeClaude(answer)

    jev = keeping_jev()
    jev.event_hooks["request"].append(lambda r: sent.add(r.headers.get("authorization")))
    c = make(signed_in=False, keys=None, http=jev)  # the real current_viewer and get_keys
    c.app.dependency_overrides[get_calls] = lambda: factory
    c.cookies.set(orcid.SESSION_COOKIE, orcid.make_session(SECRET, VIEWER))
    r = c.post("/v1/claims/support/stream", json=ASK)
    assert r.status_code == 200 and json.loads(r.text.splitlines()[-1])["event"] == "done"
    assert set(log) == {("openrouter", "sk-or-mine-1111")}
    assert sent == {"Bearer sk-or-mine-1111"}


def test_the_terms_are_agreed_once_per_version_and_me_says_so(make, tiny_corpus):
    c = make(keys=None)
    assert c.get("/v1/me").json()["agreed"] is False
    r = c.post("/v1/agreement", json={"version": "2000-01-01"})  # a page showing older terms
    assert r.status_code == 409 and c.get("/v1/me").json()["agreed"] is False
    assert c.post("/v1/agreement", json={"version": AGREEMENT}).json() == {"version": AGREEMENT}
    assert (
        c.post("/v1/agreement", json={"version": AGREEMENT}).status_code == 200
    )  # again: one record
    assert c.get("/v1/me").json()["agreed"] is True
    assert tiny_corpus[1].agreements.count_documents({"_id": VIEWER}) == 1


def test_an_older_agreement_counts_for_nothing(make, tiny_corpus):
    tiny_corpus[1].agreements.insert_one({"_id": VIEWER, "version": "2000-01-01"})
    assert make(keys=None).get("/v1/me").json()["agreed"] is False


def test_at_the_budget_an_ask_and_an_upload_are_a_402_until_it_is_removed(make, tiny_corpus):
    from doculib import budget
    from doculib.decisions import Key, record

    db, f = tiny_corpus[1], keys.cipher(SECRET)
    keys.save(db, f, VIEWER, "openrouter", "sk-or-mine-1111")
    agree(db, VIEWER)
    budget.save(db, VIEWER, 10, "weekly", "UTC")
    record(db, [(Key("claim", "m", "p", "c"), {"payer": VIEWER}, 10.0, 1.0, "answer")])
    c = make(keys=None)
    r = c.post("/v1/claims/support/stream", json=ASK)
    assert r.status_code == 402 and r.json() == {
        "detail": "You've reached your $10 weekly budget that you have set. It resets Monday, or"
        " raise it in Settings."
    }
    assert c.put("/v1/papers/111/pdf", content=b"%PDF-1.4").status_code == 402
    budget.save(db, VIEWER, None, "weekly", "UTC")
    assert c.post("/v1/claims/support/stream", json=ASK).status_code == 200


def test_before_agreeing_an_ask_is_a_403_and_nothing_is_recorded(make, tiny_corpus):
    db, f = tiny_corpus[1], keys.cipher(SECRET)
    keys.save(db, f, VIEWER, "openrouter", "sk-or-mine-1111")
    c = make(keys=None)
    r = c.post("/v1/claims/support/stream", json=ASK)
    assert r.status_code == 403 and r.json() == {"detail": "Agree to the terms on the page first"}
    assert db.runs.count_documents({}) == 0


def test_signed_out_there_is_nothing_to_agree_to(make):
    c = make(signed_in=False, keys=None)
    assert c.post("/v1/agreement", json={"version": AGREEMENT}).status_code == 401
    assert c.get("/v1/me").json()["agreed"] is False
