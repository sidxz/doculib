"""The app: its routers, included as the Site's flags say (site.py), on the process's settings.
The API is under /v1; the page, /health and ORCID sign-in are at the root, as ORCID redirects to
the callback it has registered. Run it with uvicorn's factory: doculib.web.app:create_app."""

import importlib.metadata
import math
import os
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pymongo.errors import PyMongoError

from doculib.llm import load_env
from doculib.settings import Settings, env_file, get_settings
from doculib.web import page
from doculib.web.deps import DbDep
from doculib.web.errors import failure
from doculib.web.openapi import openapi_with_events
from doculib.web.routes import account, budget, claims, keys, models, papers, pdfs, review
from doculib.web.schemas import Health
from doculib.web.site import Site

API = "/v1"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """At shutdown the HTTP client, if one was built. MongoDB is not touched at start: the page is
    served while it is down."""
    yield
    if (http := app.state.clients.get("http")) is not None:
        http.close()


def create_app(settings: Settings | None = None, site: Site | None = None) -> FastAPI:
    """The app on `settings`, else the process's, for `site`, else the one they describe. It will
    not start with any ANTHROPIC_*, OPENAI_* or OPENROUTER_* variable in the environment or the
    env file: the SDKs read them (a key, a base URL a key is sent to, extra headers), and each
    person's own saved key is used, as is."""
    load_env(env_file())
    for name, value in os.environ.items():
        if value and name.startswith(("ANTHROPIC_", "OPENAI_", "OPENROUTER_")):
            raise RuntimeError(
                f"{name} is set; remove it from the env file and the environment: "
                "doculib uses each person's own saved keys and nothing else"
            )
    settings = settings if settings is not None else get_settings()
    site = site if site is not None else Site.from_settings(settings)
    # a site with sign-in does not describe its API
    no_docs: dict[str, Any] = {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(
        title="doculib",
        version=importlib.metadata.version("doculib"),
        lifespan=lifespan,
        **(no_docs if site.signin else {}),
    )
    # FastAPI's documented way to extend its schema: replace the method on the app
    app.openapi = partial(openapi_with_events, app)  # type: ignore[method-assign]
    app.state.settings = settings
    app.state.site = site
    app.state.policy = page.page_policy(page.PAGE.read_text(encoding="utf-8"), site.analytics)
    app.state.clients = {}  # deps: each client built once, on first use
    app.state.lock = threading.Lock()
    app.state.one_paper = threading.Lock()  # one add or remove at a time

    @app.middleware("http")
    async def bind_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=uuid.uuid4().hex, path=request.url.path)
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    def unprocessable(request: Request, e: RequestValidationError) -> JSONResponse:
        """FastAPI's own 422, except that it repeats a NaN or Infinity sent as text: as a number
        it is not JSON, and the 422 would fail to be written."""
        finite = {float: lambda x: x if math.isfinite(x) else str(x)}
        return JSONResponse({"detail": jsonable_encoder(e.errors(), custom_encoder=finite)}, 422)

    @app.exception_handler(PyMongoError)
    def database_down(request: Request, e: PyMongoError) -> JSONResponse:
        status, detail = failure(e)
        return JSONResponse({"detail": detail}, status)

    @app.get("/health", response_model=Health)
    def health(db: DbDep) -> dict[str, Any]:
        db.command("ping")  # a database that does not answer is the 503 above
        return {"status": "ok"}

    app.include_router(page.router)
    if site.signin:
        app.include_router(account.auth)
    api = (
        (papers.router, not site.signin),  # only openapi.contract() has no sign-in
        (claims.direct, not site.signin),
        (claims.router, True),
        (review.router, True),
        (pdfs.router, site.add_paper),
        (pdfs.link, True),
        (models.router, True),
        (keys.router, True),
        (account.router, True),
        (budget.router, True),
    )
    for router, on in api:
        if on:
            app.include_router(router, prefix=API)
    return app
