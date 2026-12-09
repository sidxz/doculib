"""Each viewer's own model keys: one Mongo record per viewer, every key encrypted under a Fernet
key derived from DOCULIB_SECRET. A key is never logged or shown beyond its last four characters."""

import base64
import hashlib
import hmac
from datetime import UTC, datetime

import httpx
import structlog
from cryptography.fernet import Fernet, InvalidToken

from doculib.config import ROUTES, Route
from doculib.db import Db

slog = structlog.get_logger(__name__)

_CHECKS: dict[Route, tuple[str, str]] = {
    "openrouter": ("https://openrouter.ai/api/v1/key", "bearer"),
    "openai": ("https://api.openai.com/v1/models", "bearer"),
    "anthropic": ("https://api.anthropic.com/v1/models", "x-api-key"),
}


def cipher(secret: str) -> Fernet:
    digest = hmac.new(secret.encode(), b"doculib model keys", hashlib.sha256).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def save(db: Db, f: Fernet, viewer: str, route: Route, key: str) -> str:
    """Store the key for the viewer and return what may be shown of it."""
    last4 = "…" + key[-4:]
    entry = {"enc": f.encrypt(key.encode()), "last4": last4, "saved_at": datetime.now(UTC)}
    db.keys.update_one({"_id": viewer}, {"$set": {route: entry}}, upsert=True)
    return last4


def remove(db: Db, viewer: str, route: Route) -> bool:
    r = db.keys.update_one({"_id": viewer, route: {"$exists": True}}, {"$unset": {route: ""}})
    return r.modified_count > 0


def load(db: Db, f: Fernet, viewer: str) -> dict[Route, str]:
    """The viewer's plaintext keys; one that will not decrypt, or a malformed entry, is left out."""
    doc = db.keys.find_one({"_id": viewer}) or {}
    out: dict[Route, str] = {}
    for route in ROUTES:
        if route in doc:
            try:
                out[route] = f.decrypt(doc[route]["enc"]).decode()
            except (InvalidToken, KeyError, TypeError):
                slog.warning("saved key does not decrypt", viewer=viewer, route=route)
    return out


def shown(db: Db, f: Fernet, viewer: str) -> dict[Route, str | None]:
    doc = db.keys.find_one({"_id": viewer}) or {}
    have = load(db, f, viewer)
    return {route: doc[route]["last4"] if route in have else None for route in ROUTES}


def accepted(http: httpx.Client, route: Route, key: str) -> bool:
    """False only when the provider answers 401 or 403; anything else, or no answer, is True."""
    url, how = _CHECKS[route]
    if how == "x-api-key":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        headers = {"Authorization": f"Bearer {key}"}
    try:
        return http.get(url, headers=headers).status_code not in (401, 403)
    except httpx.HTTPError:
        return True
