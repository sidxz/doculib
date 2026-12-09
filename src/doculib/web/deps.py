"""What the routes are given: the app's settings and site, who is asking, and the clients, each
built once per app on first use, except model calls: those are built per request, from the
viewer's own key. A test replaces any of them through app.dependency_overrides."""

from collections.abc import Callable, Mapping
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path
from typing import Annotated, Any

import httpx
import structlog
from cryptography.fernet import Fernet
from fastapi import Depends, HTTPException, Request

from doculib import budget
from doculib import inbox as pdf_inbox
from doculib import keys as saved_keys
from doculib.config import Route
from doculib.db import Db, connect
from doculib.llm import (
    Call,
    NoKey,
    StreamCall,
    make_call,
    make_stream_call,
    route_for,
)
from doculib.retrieve import Indexer, Search, real_indexer, real_search
from doculib.settings import Settings
from doculib.web import orcid
from doculib.web.site import Site

ReadPdf = Callable[[Path], list[dict[str, Any]]]
Calls = Callable[[Route, str], Call]
StreamCalls = Callable[[Route, str], StreamCall]


def _once[T](request: Request, name: str, build: Callable[[], T]) -> T:
    """The app's client `name`, built by `build` the first time a request needs it."""
    state = request.app.state
    with state.lock:
        if name not in state.clients:
            state.clients[name] = build()
        made: T = state.clients[name]
        return made


def resolved[T](request: Request, provider: Callable[[Request], T]) -> T:
    """provider's value, or its override's, for a route that needs it only some of the time and so
    cannot take it as a dependency."""
    override = request.app.dependency_overrides.get(provider)
    return override() if override is not None else provider(request)


def app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_site(request: Request) -> Site:
    site: Site = request.app.state.site
    return site


def get_db(request: Request) -> Db:
    """The configured database (connecting is cheap once its indexes exist)."""
    s = app_settings(request)
    return connect(s.mongo, s.mongo_db)


def get_root(request: Request) -> Path:
    return app_settings(request).papers


def get_inbox(request: Request) -> Path:
    return app_settings(request).inbox


def get_http(request: Request) -> httpx.Client:
    """The client for PubMed, iCite, Crossref, ORCID, Jev, key checks and OpenRouter's key exchange,
    shared by every viewer, so it keeps no cookie a provider sets."""
    no_cookies = CookieJar(DefaultCookiePolicy(allowed_domains=[]))
    return _once(request, "http", lambda: httpx.Client(timeout=30, cookies=no_cookies))


def get_calls(request: Request) -> Calls:
    """The factory of a model call for a route and key. Never cached: a client made with one
    viewer's key must not serve another's."""
    return make_call


def get_stream_calls(request: Request) -> StreamCalls:
    return make_stream_call


def route_of(model: str, step: str, keys: Mapping[Route, str], asked: Route | None) -> Route:
    """The route `step` runs `model` by, on a key the viewer has saved: 409 when that key is
    missing, 422 when the route does not serve the model. Called before a run is recorded."""
    try:
        return route_for(model, step, keys, asked)
    except NoKey as e:
        raise HTTPException(409, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


def get_search(request: Request, db: Annotated[Db, Depends(get_db)]) -> Search:
    s = app_settings(request)
    return real_search(db, qdrant_url=s.qdrant_url, qdrant_key=s.qdrant_api_key)


def get_indexer(request: Request) -> Indexer:
    s = app_settings(request)
    return _once(
        request,
        "indexer",
        lambda: real_indexer(qdrant_url=s.qdrant_url, qdrant_key=s.qdrant_api_key),
    )


def get_read_pdf() -> ReadPdf:
    return pdf_inbox.read_pdf


async def current_viewer(request: Request) -> str:
    """Who is asking: the session's iD; signed out, or a site without sign-in, is a 401. Async so
    the viewer it binds to the log context reaches the endpoint: a sync dependency runs, and
    binds, in a thread of its own."""
    site = get_site(request)
    viewer = None
    if site.signin:
        cookie = request.cookies.get(orcid.SESSION_COOKIE)
        viewer = site.approved(orcid.read_session(site.signin.secret, cookie))  # listed only
    if viewer is None:
        raise HTTPException(401, "sign in with ORCID")
    structlog.contextvars.bind_contextvars(viewer=viewer)
    return viewer


async def maybe_viewer(request: Request) -> str | None:
    """The signed-in viewer, or None where current_viewer would answer 401."""
    try:
        return await resolved(request, current_viewer)
    except HTTPException:
        return None


def get_cipher(request: Request) -> Fernet:
    site, settings = get_site(request), app_settings(request)
    secret = site.signin.secret if site.signin else settings.secret.get_secret_value()
    return _once(request, "cipher", lambda: saved_keys.cipher(secret))


def get_keys(
    viewer: Annotated[str, Depends(current_viewer)],
    db: Annotated[Db, Depends(get_db)],
    f: Annotated[Fernet, Depends(get_cipher)],
) -> dict[Route, str]:
    """The viewer's own saved keys, by route; a route they have not saved is absent. Every ask,
    summary, review and upload loads them, so here is where one waits for the agreement, and
    stops at the budget the viewer set."""
    if not agreed(db, viewer):
        raise HTTPException(403, "Agree to the terms on the page first")
    if why := budget.refusal(db, viewer):
        raise HTTPException(402, why)
    return saved_keys.load(db, f, viewer)


AGREEMENT = "2026-12-09"  # the page's "Before you start" (its data-version); a new one asks again


def agreed(db: Db, viewer: str) -> bool:
    """Whether the viewer agreed to the current version of the terms."""
    return db.agreements.find_one({"_id": viewer, "version": AGREEMENT}) is not None


SettingsDep = Annotated[Settings, Depends(app_settings)]
SiteDep = Annotated[Site, Depends(get_site)]
DbDep = Annotated[Db, Depends(get_db)]
RootDep = Annotated[Path, Depends(get_root)]
InboxDep = Annotated[Path, Depends(get_inbox)]
HttpDep = Annotated[httpx.Client, Depends(get_http)]
CallsDep = Annotated[Calls, Depends(get_calls)]
StreamCallsDep = Annotated[StreamCalls, Depends(get_stream_calls)]
SearchDep = Annotated[Search, Depends(get_search)]
IndexerDep = Annotated[Indexer, Depends(get_indexer)]
ReadPdfDep = Annotated[ReadPdf, Depends(get_read_pdf)]
Viewer = Annotated[str, Depends(current_viewer)]
CipherDep = Annotated[Fernet, Depends(get_cipher)]
KeysDep = Annotated[dict[Route, str], Depends(get_keys)]
MaybeViewer = Annotated[str | None, Depends(maybe_viewer)]
