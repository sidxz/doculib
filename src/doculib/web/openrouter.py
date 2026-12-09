"""Connect OpenRouter: its PKCE sign-in (RFC 7636, S256), the signed state that carries it out and
back, and its one key exchange. The code, the verifier and the key are never logged."""

import base64
import hashlib
import secrets
import time
from urllib.parse import urlencode

import httpx

from doculib.web.orcid import _signed, _unsigned

STATE_COOKIE, STATE_SECONDS = "doculib_openrouter", 600.0
CALLBACK = "/auth/openrouter/callback"
AUTH_URL = "https://openrouter.ai/auth"
KEYS_URL = "https://openrouter.ai/api/v1/auth/keys"


def verifier() -> str:
    return secrets.token_urlsafe(48)


def challenge(verifier: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")


def authorize_url(public_url: str, challenge: str, state: str) -> str:
    query = urlencode(
        {
            "callback_url": public_url + CALLBACK,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "key_label": "doculib",
            "state": state,
        }
    )
    return f"{AUTH_URL}?{query}"


def make_state(
    secret: str, nonce: str, verifier: str, viewer: str, now: float | None = None
) -> str:
    now = time.time() if now is None else now
    return _signed(secret, "openrouter", nonce, verifier, viewer, str(int(now + STATE_SECONDS)))


def read_state(
    secret: str, cookie: str | None, now: float | None = None
) -> tuple[str, str, str] | None:
    """(nonce, verifier, viewer) of a live state this site signed, or None."""
    fields = _unsigned(secret, "openrouter", cookie, 4)
    if fields is None:
        return None
    nonce, code_verifier, viewer, expiry = fields
    now = time.time() if now is None else now
    if not expiry.isdigit() or int(expiry) <= now:
        return None
    return nonce, code_verifier, viewer


def exchange(http: httpx.Client, code: str, verifier: str) -> str | None:
    """The key OpenRouter issues for this code, or None on any failure."""
    try:
        response = http.post(
            KEYS_URL,
            json={"code": code, "code_verifier": verifier, "code_challenge_method": "S256"},
            timeout=10.0,
        )
        body = response.json()
    except (httpx.HTTPError, ValueError):
        return None
    key = body.get("key") if response.status_code == 200 and isinstance(body, dict) else None
    return key if isinstance(key, str) and key else None
