"""GET /me, what this site lets the page do and who is signed in; POST /agreement, the viewer's
yes to the terms; and, where sign-in is on,
GET /auth/orcid, its callback and POST /auth/signout. Every redirect goes to the site's public
URL, never one built from the request: behind the proxy the request says http."""

import secrets
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import RedirectResponse, Response

from doculib import keys
from doculib.web import openrouter, orcid
from doculib.web.deps import (
    AGREEMENT,
    CipherDep,
    DbDep,
    HttpDep,
    MaybeViewer,
    SiteDep,
    Viewer,
    agreed,
    get_db,
    resolved,
)
from doculib.web.schemas import Agreed, AgreementIn, Me
from doculib.web.site import SignIn, Site

router = APIRouter()
auth = APIRouter(include_in_schema=False)
slog = structlog.get_logger(__name__)


@router.get("/me", response_model=Me, response_model_exclude_unset=True)
def me(request: Request, site: SiteDep, f: CipherDep) -> dict[str, Any]:
    """What this site lets the page offer, and who is signed in."""
    cookie = request.cookies.get(orcid.SESSION_COOKIE)
    signin = site.signin
    who = signin and site.approved(orcid.read_session(signin.secret, cookie))
    name = orcid.session_name(signin.secret, cookie) if signin and who else None
    return {
        "signin": site.signin is not None,
        "orcid": who or None,
        "name": name or None,
        "add_paper": site.add_paper,
        "footer_links": list(site.footer_links),
        "analytics": site.analytics,
        "keys": keys.shown(resolved(request, get_db), f, who) if who else None,
        "agreed": agreed(resolved(request, get_db), who) if who else False,
    }


@router.post("/agreement", response_model=Agreed)
def agree(body: AgreementIn, viewer: Viewer, db: DbDep) -> dict[str, str]:
    """The viewer agreed to the terms their page showed; a page showing older ones is a 409."""
    if body.version != AGREEMENT:
        raise HTTPException(409, "These terms have changed; reload the page to read them")
    db.agreements.update_one(
        {"_id": viewer}, {"$set": {"version": AGREEMENT, "at": datetime.now(UTC)}}, upsert=True
    )
    return {"version": AGREEMENT}


def _signin(site: Site) -> SignIn:
    assert site.signin is not None, "the auth routes are served only where sign-in is on"
    return site.signin


def _set_cookie(response: Response, name: str, value: str, max_age: float) -> None:
    response.set_cookie(
        name, value, max_age=int(max_age), httponly=True, secure=True, samesite="lax", path="/"
    )


@auth.get("/auth/orcid")
def orcid_start(site: SiteDep, next: str = "/") -> RedirectResponse:
    signin = _signin(site)
    nonce = secrets.token_urlsafe(16)
    response = RedirectResponse(orcid.authorize_url(signin, nonce), status_code=302)
    _set_cookie(
        response,
        orcid.STATE_COOKIE,
        orcid.make_state(signin.secret, nonce, next),
        orcid.STATE_SECONDS,
    )
    return response


@auth.get(orcid.CALLBACK)
def orcid_callback(
    request: Request, site: SiteDep, http: HttpDep, code: str = "", state: str = ""
) -> RedirectResponse:
    signin = _signin(site)
    saved = orcid.read_state(signin.secret, request.cookies.get(orcid.STATE_COOKIE))
    # compare_digest raises on non-ASCII str, so compare the bytes
    state_ok = bool(saved and secrets.compare_digest(saved[0].encode(), state.encode()))
    got = orcid.exchange_code(signin, code, http) if state_ok and code else None
    who, name = got or (None, "")
    denied = who is not None and site.approved(who) is None
    if denied:  # ORCID vouched for an iD not on the list: no session
        slog.info("signin refused: not on the list", orcid=who)
        who = None
    target = saved[1] if state_ok and saved else "/"  # a matching state returns to its page
    if who is None:
        target += ("&" if "?" in target else "?") + ("signin=denied" if denied else "signin=failed")
    response = RedirectResponse(signin.public_url + target, status_code=302)
    response.delete_cookie(orcid.STATE_COOKIE, path="/", secure=True, httponly=True, samesite="lax")
    if who:
        _set_cookie(
            response,
            orcid.SESSION_COOKIE,
            orcid.make_session(signin.secret, who, name),
            orcid.SESSION_SECONDS,
        )
    return response


@auth.get("/auth/openrouter")
def openrouter_start(site: SiteDep, viewer: MaybeViewer) -> RedirectResponse:
    signin = _signin(site)
    if viewer is None:  # sign in first, then come back to settings
        return RedirectResponse(signin.public_url + "/auth/orcid?next=/settings", status_code=302)
    nonce, code_verifier = secrets.token_urlsafe(16), openrouter.verifier()
    response = RedirectResponse(
        openrouter.authorize_url(signin.public_url, openrouter.challenge(code_verifier), nonce),
        status_code=302,
    )
    _set_cookie(
        response,
        openrouter.STATE_COOKIE,
        openrouter.make_state(signin.secret, nonce, code_verifier, viewer),
        openrouter.STATE_SECONDS,
    )
    return response


@auth.get(openrouter.CALLBACK)
def openrouter_callback(
    request: Request,
    site: SiteDep,
    http: HttpDep,
    db: DbDep,
    f: CipherDep,
    viewer: MaybeViewer,
    code: str = "",
    state: str = "",
) -> RedirectResponse:
    signin = _signin(site)
    if viewer is None:
        response = RedirectResponse(signin.public_url + "/?signin=failed", status_code=302)
        response.delete_cookie(
            openrouter.STATE_COOKIE, path="/", secure=True, httponly=True, samesite="lax"
        )
        return response
    saved = openrouter.read_state(signin.secret, request.cookies.get(openrouter.STATE_COOKIE))
    # compare_digest raises on non-ASCII str, so compare the bytes;
    # and the state was made for this viewer alone
    state_ok = bool(
        saved and saved[2] == viewer and secrets.compare_digest(saved[0].encode(), state.encode())
    )
    key = openrouter.exchange(http, code, saved[1]) if saved and state_ok and code else None
    if key:
        keys.save(db, f, viewer, "openrouter", key)
    target = "/settings" if key else "/settings?openrouter=failed"
    response = RedirectResponse(signin.public_url + target, status_code=302)
    response.delete_cookie(
        openrouter.STATE_COOKIE, path="/", secure=True, httponly=True, samesite="lax"
    )
    return response


@auth.post("/auth/signout", status_code=204)
def signout() -> Response:
    response = Response(status_code=204)
    response.delete_cookie(
        orcid.SESSION_COOKIE, path="/", secure=True, httponly=True, samesite="lax"
    )
    return response
