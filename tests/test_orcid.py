"""ORCID sign-in's signed cookies and its two calls to ORCID."""

import httpx
import pytest

from doculib.web import orcid
from doculib.web.site import SignIn

IRIS = "0000-0002-1825-0097"  # ORCID's own documentation iD
T0 = 1_800_000_000.0
SECRET = "test-secret"
SIGNIN = SignIn(SECRET, "APP-TEST", "orcid-secret", "https://doculib.example")


def test_a_session_round_trips():
    assert orcid.read_session(SECRET, orcid.make_session(SECRET, IRIS, now=T0), now=T0 + 60) == IRIS


@pytest.mark.parametrize("name", ["Iris Quill", "Ø | ‖ 名前", ""])
def test_a_session_carries_the_name_orcid_gave(name):
    cookie = orcid.make_session(SECRET, IRIS, name, now=T0)
    assert orcid.read_session(SECRET, cookie, now=T0 + 60) == IRIS
    assert orcid.session_name(SECRET, cookie, now=T0 + 60) == name
    assert orcid.session_name(SECRET, cookie, now=T0 + orcid.SESSION_SECONDS + 1) is None
    assert orcid.session_name(SECRET, cookie.replace("|", "x", 1), now=T0) is None


@pytest.mark.parametrize(
    "mangle",
    [
        lambda c: c.replace(IRIS, "0000-0001-5109-3700"),  # someone else's iD
        lambda c: c[:-1] + ("0" if c[-1] != "0" else "1"),  # a forged signature
        lambda c: c + "|extra",
        lambda c: "",
        lambda c: "not a cookie",
        lambda c: c + "é",  # a non-ASCII cookie is no cookie, not a TypeError
    ],
)
def test_a_tampered_session_is_no_session(mangle):
    assert (
        orcid.read_session(SECRET, mangle(orcid.make_session(SECRET, IRIS, now=T0)), now=T0) is None
    )


def test_a_session_expires():
    cookie = orcid.make_session(SECRET, IRIS, now=T0)
    assert orcid.read_session(SECRET, cookie, now=T0 + orcid.SESSION_SECONDS + 1) is None


def test_a_session_signed_under_another_secret_is_no_session():
    assert orcid.read_session("another", orcid.make_session(SECRET, IRIS, now=T0), now=T0) is None


def test_a_state_is_not_a_session():  # the purpose is signed too
    state = orcid.make_state(SECRET, IRIS, str(int(T0 + 100)), now=T0)
    assert orcid.read_session(SECRET, state, now=T0) is None


@pytest.mark.parametrize(
    ("asked", "returned"),
    [
        ("/?claim=x", "/?claim=x"),
        ("/", "/"),
        ("//evil.example", "/"),
        ("https://evil.example/", "/"),
        ("/\\evil.example", "/"),
        ("/ok|forged", "/"),
        ("/tab\there", "/"),
        ("", "/"),
        (None, "/"),
    ],
)
def test_sign_in_only_returns_to_a_path_on_this_site(asked, returned):
    assert orcid.safe_next(asked) == returned


def test_oauth_state_round_trips_and_expires():
    cookie = orcid.make_state(SECRET, "nonce123", "/?x=1", now=T0)
    assert orcid.read_state(SECRET, cookie, now=T0 + 10) == ("nonce123", "/?x=1")
    assert orcid.read_state(SECRET, cookie, now=T0 + orcid.STATE_SECONDS + 1) is None


def test_authorize_url_asks_only_to_authenticate():
    url = orcid.authorize_url(SIGNIN, "n1")
    assert url.startswith("https://orcid.org/oauth/authorize?")
    assert "client_id=APP-TEST" in url and "state=n1" in url and "response_type=code" in url
    assert "scope=%2Fauthenticate" in url
    assert "redirect_uri=https%3A%2F%2Fdoculib.example%2Fauth%2Forcid%2Fcallback" in url


def answering(reply) -> httpx.Client:
    """A client whose every request gets `reply` (a Response, or an exception to raise)."""

    def handle(request: httpx.Request) -> httpx.Response:
        if isinstance(reply, Exception):
            raise reply
        return reply

    return httpx.Client(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ConnectError("down"),
        httpx.Response(401, json={"orcid": IRIS}),
        httpx.Response(200, json=[IRIS]),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"orcid": "not-an-id"}),
        httpx.Response(200, json={"orcid": 5}),
        httpx.Response(200, content=b"not json"),
    ],
)
def test_orcid_exchange_is_none_on_any_failure(reply):
    assert orcid.exchange_code(SIGNIN, "code", answering(reply)) is None


def test_orcid_exchange_returns_the_id_and_sends_the_client_and_code():
    seen = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"orcid": IRIS, "name": "x", "access_token": "t"})

    assert orcid.exchange_code(
        SIGNIN, "code", httpx.Client(transport=httpx.MockTransport(handle))
    ) == (IRIS, "x")
    [r] = seen
    assert str(r.url) == "https://orcid.org/oauth/token"
    form = r.content.decode()
    for part in (
        "client_id=APP-TEST",
        "client_secret=orcid-secret",
        "code=code",
        "grant_type=authorization_code",
        "redirect_uri=https%3A%2F%2Fdoculib.example%2Fauth%2Forcid%2Fcallback",
    ):
        assert part in form


@pytest.mark.parametrize(
    ("given", "kept"),
    [(None, ""), (5, ""), ("  Iris Quill  ", "Iris Quill"), ("y" * 300, "y" * 100)],
)
def test_orcid_exchange_keeps_a_short_clean_name_or_none(given, kept):
    reply = httpx.Response(200, json={"orcid": IRIS, "name": given})
    assert orcid.exchange_code(SIGNIN, "code", answering(reply)) == (IRIS, kept)
