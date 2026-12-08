"""ORCID sign-in: a signed session cookie that names an ORCID iD, the signed state that carries a
sign-in to ORCID and back, and ORCID's two calls. Of what ORCID returns, the iD and the name are
kept, in the visitor's own cookie only; the token is discarded."""

import base64
import hashlib
import hmac
import time
from urllib.parse import urlencode

import httpx

from doculib.web.site import ORCID_ID, SignIn

SESSION_COOKIE, STATE_COOKIE = "doculib_session", "doculib_oauth_state"
SESSION_SECONDS, STATE_SECONDS = 30 * 86400.0, 600.0
CALLBACK = "/auth/orcid/callback"


def _sign(secret: str, purpose: str, payload: str) -> str:
    # The purpose is signed too, so a value made for one use can never pass as another.
    return hmac.new(secret.encode(), f"{purpose}|{payload}".encode(), hashlib.sha256).hexdigest()


def _signed(secret: str, purpose: str, *fields: str) -> str:
    payload = "|".join(fields)
    return f"{payload}|{_sign(secret, purpose, payload)}"


def _unsigned(secret: str, purpose: str, value: str | None, n: int) -> list[str] | None:
    """The n fields of a value signed here, or None for anything tampered or foreign."""
    if not value:
        return None
    parts = value.split("|")
    if len(parts) != n + 1:
        return None
    # compare_digest raises on non-ASCII str, so compare the bytes.
    expected = _sign(secret, purpose, "|".join(parts[:-1])).encode()
    if not hmac.compare_digest(expected, parts[-1].encode()):
        return None
    return parts[:-1]


def make_session(secret: str, orcid: str, name: str = "", now: float | None = None) -> str:
    now = time.time() if now is None else now
    # base64url, so a name may hold "|" and any script and still be one cookie-safe field
    coded = base64.urlsafe_b64encode(name.encode()).decode().rstrip("=")
    return _signed(secret, "session", orcid, coded, str(int(now + SESSION_SECONDS)))


def _session(secret: str, cookie: str | None, now: float | None) -> tuple[str, str] | None:
    """(iD, name) of a live session, or None: a bad cookie is no cookie, never an error."""
    fields = _unsigned(secret, "session", cookie, 3)
    if fields is None:
        return None
    orcid, coded, expiry = fields
    now = time.time() if now is None else now
    if not ORCID_ID.fullmatch(orcid) or not expiry.isdigit() or int(expiry) <= now:
        return None
    try:
        name = base64.urlsafe_b64decode(coded + "=" * (-len(coded) % 4)).decode()
    except ValueError:  # binascii.Error and UnicodeDecodeError both are
        return None
    return orcid, name


def read_session(secret: str, cookie: str | None, now: float | None = None) -> str | None:
    """The signed-in ORCID iD, or None."""
    session = _session(secret, cookie, now)
    return session[0] if session else None


def session_name(secret: str, cookie: str | None, now: float | None = None) -> str | None:
    """The signed-in name ORCID gave ("" when it gave none), or None when nobody is signed in."""
    session = _session(secret, cookie, now)
    return session[1] if session else None


def safe_next(path: str | None) -> str:
    """A path on this site to come back to after sign-in, or `/`: never an open redirect."""
    if (
        not path
        or not path.startswith("/")
        or path.startswith("//")
        or len(path) > 500
        or any(c in path for c in "\\|")
        or any(c.isspace() or not c.isprintable() for c in path)
    ):
        return "/"
    return path


def make_state(secret: str, nonce: str, next_path: str, now: float | None = None) -> str:
    now = time.time() if now is None else now
    return _signed(secret, "state", nonce, safe_next(next_path), str(int(now + STATE_SECONDS)))


def read_state(secret: str, cookie: str | None, now: float | None = None) -> tuple[str, str] | None:
    fields = _unsigned(secret, "state", cookie, 3)
    if fields is None:
        return None
    nonce, next_path, expiry = fields
    now = time.time() if now is None else now
    if not expiry.isdigit() or int(expiry) <= now:
        return None
    return nonce, next_path


def authorize_url(signin: SignIn, nonce: str) -> str:
    query = urlencode(
        {
            "client_id": signin.client_id,
            "response_type": "code",
            # /authenticate reads the iD and nothing else, and can never write
            "scope": "/authenticate",
            "redirect_uri": signin.public_url + CALLBACK,
            "state": nonce,
        }
    )
    return f"{signin.orcid_base}/oauth/authorize?{query}"


def exchange_code(signin: SignIn, code: str, http: httpx.Client) -> tuple[str, str] | None:
    """(the iD ORCID vouches for, the name it gives or ""), or None. The token is discarded."""
    try:
        response = http.post(
            f"{signin.orcid_base}/oauth/token",
            data={
                "client_id": signin.client_id,
                "client_secret": signin.client_secret,
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": signin.public_url + CALLBACK,
            },
            headers={"Accept": "application/json"},
            timeout=10.0,
        )
        body = response.json()
        ok = response.status_code == 200 and isinstance(body, dict)
        orcid, name = (body.get("orcid"), body.get("name")) if ok else (None, None)
    except Exception:  # noqa: BLE001 - any failure is no sign-in
        return None
    if not (isinstance(orcid, str) and ORCID_ID.fullmatch(orcid)):
        return None
    return orcid, name.strip()[:100] if isinstance(name, str) else ""
