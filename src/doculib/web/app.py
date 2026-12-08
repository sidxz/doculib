"""The app: its routers, included as the Site's flags say (site.py), on the process's settings.
Run it with uvicorn's factory: doculib.web.app:create_app."""

import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pymongo.errors import PyMongoError

from doculib.llm import load_env
from doculib.settings import Settings, env_file, get_settings
from doculib.web import page
from doculib.web.deps import DbDep
from doculib.web.errors import failure
from doculib.web.routes import account, claims, models, papers, pdfs, review
from doculib.web.site import Site


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """At start the model keys from the env file; at shutdown the HTTP client, if one was built.
    MongoDB is not touched: the page is served while it is down."""
    load_env(env_file())
    yield
    if (http := app.state.clients.get("http")) is not None:
        http.close()


def create_app(settings: Settings | None = None, site: Site | None = None) -> FastAPI:
    """The app on `settings`, else the process's, for `site`, else the one they describe."""
    settings = settings if settings is not None else get_settings()
    site = site if site is not None else Site.from_settings(settings)
    # a public site does not describe its API
    no_docs: dict[str, Any] = {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="doculib", lifespan=lifespan, **(no_docs if site.signin else {}))
    app.state.settings = settings
    app.state.site = site
    app.state.policy = page.page_policy(page.PAGE.read_text(encoding="utf-8"), site.analytics)
    app.state.clients = {}  # deps: each client built once, on first use
    app.state.lock = threading.Lock()
    # ponytail: one in-process lock, as the API is one process; a counter in MongoDB if it ever
    # runs more
    app.state.counting = threading.Lock()
    app.state.one_paper = threading.Lock()  # one add or remove at a time

    @app.middleware("http")
    async def bind_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=uuid.uuid4().hex, path=request.url.path)
        return await call_next(request)

    @app.exception_handler(PyMongoError)
    def database_down(request: Request, e: PyMongoError) -> JSONResponse:
        status, detail = failure(e)
        return JSONResponse({"detail": detail}, status)

    @app.get("/health")
    def health(db: DbDep) -> dict[str, Any]:
        db.command("ping")  # a database that does not answer is the 503 above
        return {"status": "ok"}

    app.include_router(page.router)
    if not site.signin:  # a public site's page does not use them
        app.include_router(papers.router)
        app.include_router(claims.direct)
    app.include_router(claims.router)
    if site.review:
        app.include_router(review.router)
    if site.add_paper:
        app.include_router(pdfs.router)
    app.include_router(pdfs.link)
    if site.settings:
        app.include_router(models.router)
    app.include_router(account.router)
    if site.signin:
        app.include_router(account.auth)
    return app
