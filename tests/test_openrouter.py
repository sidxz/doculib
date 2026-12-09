"""Connect OpenRouter: the PKCE pair, the authorize URL, the signed state and the key exchange."""

from urllib.parse import parse_qs, urlparse

import httpx

from doculib.web import openrouter

RFC = ("dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk", "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM")


def test_the_challenge_is_s256_of_the_verifier():
    assert openrouter.challenge(RFC[0]) == RFC[1]
    v = openrouter.verifier()
    assert len(v) >= 43 and v != openrouter.verifier()


def test_the_authorize_url_carries_the_callback_label_and_state():
    url = urlparse(openrouter.authorize_url("https://doculib.example", "CH", "ST"))
    q = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert f"{url.scheme}://{url.netloc}{url.path}" == "https://openrouter.ai/auth"
    assert q == {
        "callback_url": "https://doculib.example/auth/openrouter/callback",
        "code_challenge": "CH",
        "code_challenge_method": "S256",
        "key_label": "doculib",
        "state": "ST",
    }


def test_an_exchange_that_fails_returns_none():
    def client(status, body):
        return httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body))
        )

    assert openrouter.exchange(client(200, {"key": "sk-or-abcd"}), "c", "v") == "sk-or-abcd"
    assert openrouter.exchange(client(403, {"error": "x"}), "c", "v") is None
    assert openrouter.exchange(client(200, {"nokey": 1}), "c", "v") is None
    assert openrouter.exchange(client(200, ["key"]), "c", "v") is None


def test_the_exchange_sends_the_code_and_verifier():
    seen = []

    def handler(r: httpx.Request) -> httpx.Response:
        seen.append((str(r.url), r.read()))
        return httpx.Response(200, json={"key": "k"})

    openrouter.exchange(httpx.Client(transport=httpx.MockTransport(handler)), "CODE", "VER")
    url, body = seen[0]
    assert url == "https://openrouter.ai/api/v1/auth/keys"
    assert b'"code":"CODE"' in body.replace(b" ", b"") and b"S256" in body
    assert b'"code_verifier":"VER"' in body.replace(b" ", b"")


def test_a_state_is_for_openrouter_alone():
    from doculib.web import orcid

    s = openrouter.make_state("sec", "n", "v", "who")
    assert openrouter.read_state("sec", s) == ("n", "v", "who")
    assert openrouter.read_state("other", s) is None
    assert openrouter.read_state("sec", s, now=1e12) is None  # expired
    assert openrouter.read_state("sec", orcid.make_state("sec", "n", "/x")) is None
    assert orcid.read_state("sec", s) is None
