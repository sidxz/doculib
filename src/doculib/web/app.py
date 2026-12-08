"""GET / (the page), /search, /papers/{id}; POST /claims/support[/stream], /claims/summarize,
/claims/review (each run of the first recorded in runs, with its summaries and reviews);
GET, PUT and DELETE /papers/{pmid}/pdf and PUT /papers/{pmid}/pdf/stream (the user's own PDFs);
GET /papers/{pmid}/pdf-link (where to find a PDF); GET /me (what this site lets the page do) and
/health. The Site decides which of them are served (site.py)."""

import base64
import hashlib
import json
import math
import queue
import re
import secrets
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator, Sequence
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import anthropic
import httpx
import structlog
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, Field
from pymongo.errors import PyMongoError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from doculib import inbox as pdf_inbox
from doculib import links, runs
from doculib.claims import ClaimError, search_query
from doculib.config import DROP, EFFORT, PRICE, STEP_MODELS, SUMMARY_EFFORT, check_viewer
from doculib.db import Db, connect
from doculib.folders import read_blocks, read_lines, read_meta
from doculib.judge import Events, Item, Judgement, ReferenceClaim, judge, judge_events
from doculib.llm import Call, ModelError, StreamCall, load_env, make_call, make_stream_call
from doculib.logs import cause
from doculib.retrieve import (
    Indexer,
    Search,
    candidates,
    paper_dict,
    real_indexer,
    real_search,
    visible,
)
from doculib.review import ReviewError, ReviewRequest, review
from doculib.settings import Settings, env_file, get_settings
from doculib.summary import ClaimModel, JudgeModel, SummaryRequest, from_run, summarize
from doculib.web import orcid
from doculib.web.site import SignIn, Site, allowance, per_day, wait_text

Edition = Literal["personal", "public"]
_ID = re.compile(r"(PMC|PMID)[0-9]+|UP[0-9]+-[0-9a-f]{12}")
LISTS = ("supports", "refutes", "near_misses", "neutral", "provisional")
INDEX_DOWN = (ResponseHandlingException, UnexpectedResponse)  # no reply, or one it cannot use
FAILURES = (
    ClaimError,
    ReferenceClaim,
    RuntimeError,
    httpx.HTTPError,
    anthropic.APIError,
    ModelError,
    *INDEX_DOWN,
    PyMongoError,
)
CLEANUP = "claims-stream-cleanup"  # the thread that finishes a stream its reader left
PAGE = Path(__file__).parent.parent / "static" / "index.html"


def page_policy(html: str, analytics: dict[str, Any] | None) -> str:
    """The page's Content-Security-Policy: its one inline script, by hash, Umami's host only where
    the site counts visits, and everything else from this site alone."""
    m = re.search(r"<script>(.*?)</script>", html, re.DOTALL)
    assert m is not None, "the page has its one inline script"
    script = m.group(1)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    umami = ""
    if analytics:
        src = urlsplit(analytics["src"])
        umami = f" {src.scheme}://{src.netloc}"
    # ponytail: inline styles allowed; hash the <style> and drop the svg's style= to tighten
    return (
        f"default-src 'self'; script-src 'sha256-{digest}'{umami}; "
        f"connect-src 'self'{umami}; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )


# the paths each part of the page needs, left out of an app whose Site turns that part off
SETTINGS_PATHS = {"/models"}
ADD_PAPER_PATHS = {"/papers/{pmid}/pdf", "/papers/{pmid}/pdf/stream"}
REVIEW_PATHS = {"/claims/review"}
SIGNIN_PATHS = {"/search", "/papers/{paper_id}", "/claims/support"}  # the page does not use them
MAX_PDF_BYTES = 100 * 2**20
BUSY = "another paper is being added or removed; try again when it is done"
slog = structlog.get_logger(__name__)


async def current_viewer(request: Request) -> str:
    """Who is asking: with ORCID sign-in on, the session's iD (signed out is a 401); without it,
    the setting DOCULIB_USER, checked again here. Async so the viewer it binds to the log
    context reaches the endpoint: a sync dependency runs, and binds, in a thread of its own."""
    site: Site = request.app.state.site
    if site.signin:
        viewer = orcid.read_session(site.signin.secret, request.cookies.get(orcid.SESSION_COOKIE))
        if viewer is None:
            raise HTTPException(401, "sign in with ORCID")
    else:
        try:
            viewer = check_viewer(request.app.state.settings.user)
        except ValueError:
            raise HTTPException(403, "not a valid user id") from None
    structlog.contextvars.bind_contextvars(viewer=viewer)
    return viewer


Viewer = Annotated[str, Depends(current_viewer)]


class SupportRequest(BaseModel):
    claim: str = Field(min_length=3, max_length=590)
    edition: Edition = "personal"
    limit: int = Field(25, ge=1, le=200)
    include_context: bool = False
    claim_model: ClaimModel | None = None  # the server's setting when absent
    judge_model: JudgeModel | None = None
    fresh: bool = False  # skip the cache: ask every step again, store the answers in its place
    reread_flagged: bool = False  # experimental: judge each flagged passage again, whole paper
    # Jev drops a passage it finds less relevant than this; None is the server's, 0 drops nothing
    jev_threshold: float | None = Field(None, ge=0, le=1)

    def models(self, s: Settings) -> dict[str, Any]:
        """judge's keyword arguments for the models this request chose, the re-read, and Jev's
        drop: the server's, at this request's threshold when it chose one."""
        drop = (
            DROP if self.jev_threshold is None or DROP is None else (self.jev_threshold, *DROP[1:])
        )
        return {
            "claim_model": self.claim_model or s.claim_model,
            "model": self.judge_model or s.judge_model,
            "reread": self.reread_flagged,
            "drop": drop,
        }

    def as_run(self, s: Settings) -> dict[str, Any]:
        """The request as its run's record keeps it, the server's models filled in."""
        m = self.models(s)
        return self.model_dump() | {"claim_model": m["claim_model"], "judge_model": m["model"]}


def pinned_support(req: SupportRequest, site: Site) -> SupportRequest:
    """`req`, or with Settings off a copy that leaves every choice the panel makes to the server:
    its models and Jev's threshold, the cache always used, the re-read on."""
    if site.settings:
        return req
    return req.model_copy(
        update={
            "claim_model": None,
            "judge_model": None,
            "fresh": False,
            "reread_flagged": True,
            "jev_threshold": None,
        }
    )


def pinned_summary(req: SummaryRequest, site: Site) -> SummaryRequest:
    """As pinned_support, for a summary: the server's model and effort, the cache always used."""
    if site.settings:
        return req
    return req.model_copy(update={"model": None, "effort": None, "fresh": False})


def evidence(item: Item, include_context: bool, root: Path) -> dict[str, Any]:
    """One item as the API shows it; what Claude did not decide comes from Jev's answers."""
    v, jev = item.verdict or {}, item.jev or {}
    return {
        "passage_id": item.passage_id,
        "evidence": " ".join(item.evidence_text) or None,
        "evidence_lines": item.evidence,
        "lines": item.lines,
        "context": item.text if include_context else None,
        "section": item.section,
        "kind": item.kind,
        "bucket": item.bucket,
        "reason": item.reason,
        "flagged": item.flagged,
        "provisional": item.provisional,
        "decided_by": item.decided_by,
        "strength": v.get("strength"),
        "evidence_kind": v.get("evidence_kind", jev.get("evidence_kind")),
        "entity_match": v.get("entity_match", jev.get("same_entity")),
        "organism_match": v.get("organism_match", jev.get("same_organism")),
        "condition_match": v.get("condition_match", jev.get("meets_conditions")),
        "note": v.get("note"),
        "weight": item.weight,
        "reread": item.reread,
        "paper": item.paper | {"authors": read_meta(item.paper["id"], root)["authors"]},
    }


def support_body(
    j: Judgement, req: SupportRequest, root: Path, s: Settings, run_id: str | None = None
) -> dict[str, Any]:
    """The answer to POST /claims/support: each list cut to the limit, the counts before the cut;
    its id is the run's."""
    return {
        "id": run_id or str(uuid.uuid4()),
        "object": "claim_evidence",
        "claim": req.claim,
        "typed_claim": j.claim.model_dump(),
        "edition": req.edition,
        "model_version": j.model,
        "models": {
            "claim": req.models(s)["claim_model"],
            "judge": j.model,
            "summary": s.summary_model,
        },
        "gate": j.gate,
        "counts": {"retrieved": j.counts["candidates"]}
        | {k: v for k, v in j.counts.items() if k != "candidates"},
        **{
            k: [evidence(i, req.include_context, root) for i in getattr(j, k)[: req.limit]]
            for k in LISTS
        },
        "timing_ms": j.timing_ms,
        "cost": j.cost,
    }


def kept(j: Judgement, body: dict[str, Any]) -> dict[str, Any]:
    """What a finished run's record keeps: the answer without passage text (its id finds it)."""
    return {
        "typed_claim": body["typed_claim"],
        "query": search_query(j.claim),
        "retrieved": j.retrieved,
        "response": body | {k: [e | {"context": None} for e in body[k]] for k in LISTS},
    }


def error_of(e: Exception, status: int, detail: str) -> dict[str, Any]:
    return {"error": {"status": status, "detail": detail, "type": type(e).__name__}}


def failure(e: Exception) -> tuple[int, str]:
    """The status and a reason a person can act on, for each of FAILURES; a 5xx is logged with
    its cause (and its traceback, unless the database or index simply did not answer)."""
    status, detail = _failure(e)
    if status >= 500:
        slog.error("request failed", response=status, **cause(e))
    return status, detail


def _failure(e: Exception) -> tuple[int, str]:
    if isinstance(e, ReferenceClaim):
        return 409, str(e)
    if isinstance(e, ClaimError):
        if str(e).startswith("refused"):
            return 422, f"The model declined to read the claim: {e}; rephrase it"
        return 502, f"The model could not type the claim: {e}; try again"
    if isinstance(e, INDEX_DOWN):
        return 503, "the search index is not reachable; start the doculib-qdrant container"
    if isinstance(e, PyMongoError):
        return 503, "the database is not reachable; start the doculib-mongo container"
    if isinstance(e, RuntimeError):
        return 503, str(e)  # llm.require: names the missing key and the file it goes in
    return 502, f"a model service failed ({type(e).__name__}: {e}); try again"


def _line(**event: Any) -> str:
    return json.dumps(event) + "\n"


def _release(events: Events, left: Callable[[], None] | None = None) -> None:
    """Record that the reader `left`, if so; then close the events, which waits for the Claude
    calls in flight and stores them."""
    if left is not None:
        left()
    events.close()


def support_lines(
    events: Events,
    req: SupportRequest,
    root: Path,
    s: Settings,
    run_id: str | None = None,
    finish: Callable[..., None] = lambda status, **fields: None,
) -> Iterator[str]:
    """judge_events as NDJSON lines, after a `run` line with the run's id when there is one; a
    failure is the last line, an `error` event. `finish(status, **fields)` records how it ended."""
    got: dict[
        str, Any
    ] = {}  # what the run got to, kept if it ends early: its typed claim and query
    ended = False
    x: Any  # an event's payload, whose type goes with its name (judge.Events)
    try:
        try:
            if run_id:
                yield _line(event="run", id=run_id)
            for name, x in events:
                if name == "claim":
                    got = {"typed_claim": x.model_dump(), "query": search_query(x)}
                    yield _line(event="claim", typed_claim=got["typed_claim"])
                elif name == "provisional":
                    yield _line(
                        event="provisional",
                        **x
                        | {"items": [evidence(i, req.include_context, root) for i in x["items"]]},
                    )
                elif name in ("verdict", "reread"):
                    yield _line(
                        event=name,
                        bucket=x.bucket,
                        passage_id=x.passage_id,
                        item=evidence(x, req.include_context, root),
                    )
                elif name == "rereading":
                    yield _line(event="rereading", **x)
                elif name == "done":
                    body = support_body(x, req, root, s, run_id)
                    ended = True
                    finish("done", **kept(x, body))
                    yield _line(event="done", response=body)
        except FAILURES as e:
            status, detail = failure(e)
            ended = True
            finish("error", **got, **error_of(e, status, detail))
            yield _line(event="error", status=status, detail=detail)
        except Exception as e:  # the headers are sent: end on the contract's last line regardless,  # noqa: BLE001 - logged with its cause
            slog.error(
                "claims stream failed", **cause(e)
            )  # and keep what broke in the server log, not the body
            ended = True
            finish("error", **got, **error_of(e, 500, "internal error"))
            yield _line(event="error", status=500, detail="internal error; see the server log")
    except GeneratorExit:  # the reader went away; Starlette drops us, possibly on the event loop
        # ponytail: one thread per abandoned request, no cap; it waits for the Claude calls in
        # flight and stores them. A bounded pool is the upgrade if abandoned requests pile up.
        left = None if ended else partial(finish, "abandoned", **got)
        threading.Thread(target=_release, args=(events, left), name=CLEANUP, daemon=False).start()
        raise
    _release(events)


def summary_lines(
    events: Events, note: Callable[[dict[str, Any]], None] = lambda got: None
) -> Iterator[str]:
    """summarize's events as NDJSON lines; it ends on `done` or on an `error` line. `note` gets
    how it went: outcome (answer, error or abandoned), label, text, cost or error, and time."""
    t0 = time.perf_counter()
    got: dict[str, Any] = {"outcome": "abandoned", "label": None, "text": ""}
    x: Any  # an event's payload, whose type goes with its name (summary.summarize)
    try:
        for name, x in events:
            if name == "delta":
                got["text"] += x
                yield _line(event="delta", text=x)
            elif name == "label":
                got["label"] = x
                yield _line(event="label", label=x)
            elif name == "done":
                got |= {"outcome": "answer"} | x
                yield _line(event="done", **x)
            else:
                status = 422 if x.startswith("refused") else 502
                got |= {"outcome": "error", "error": {"status": status, "detail": x}}
                yield _line(event="error", status=status, detail=x)
    except FAILURES as e:
        status, detail = failure(e)
        got |= {"outcome": "error"} | error_of(e, status, detail)
        yield _line(event="error", status=status, detail=detail)
    except Exception as e:  # as in support_lines: the contract's last line, the cause in the log  # noqa: BLE001 - logged with its cause
        slog.error("summary stream failed", **cause(e))
        got |= {"outcome": "error"} | error_of(e, 500, "internal error")
        yield _line(event="error", status=500, detail="internal error; see the server log")
    finally:  # a reader who left: closing the events closes the stream to Claude
        _release(events)
        note(got | {"latency_ms": round((time.perf_counter() - t0) * 1000)})


def create_app(
    search_fn: Search | None = None,
    db: Db | None = None,
    root: Path | None = None,
    call: Call | None = None,
    http: httpx.Client | None = None,
    stream_call: StreamCall | None = None,
    indexer: Indexer | None = None,
    read_pdf: Callable[[Path], list[dict[str, Any]]] | None = None,
    inbox: Path | None = None,
    site: Site | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """The app, on `settings` (else the process's); each argument left out is the real one, built
    from them."""
    settings = settings if settings is not None else get_settings()
    root = root if root is not None else settings.papers
    inbox = inbox if inbox is not None else settings.inbox
    site = site if site is not None else Site.from_settings(settings)
    # a public site does not describe its API
    no_docs: dict[str, Any] = {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="doculib", **(no_docs if site.signin else {}))
    app.state.site = site
    app.state.settings = settings

    @app.middleware("http")
    async def bind_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=uuid.uuid4().hex, path=request.url.path)
        return await call_next(request)

    real: dict[str, Any] = {}
    lock = threading.Lock()
    # ponytail: one in-process lock, as the API is one process; a counter in MongoDB if it ever
    # runs more
    counting = threading.Lock()
    one_paper = threading.Lock()  # one add or remove at a time

    @app.exception_handler(PyMongoError)
    def database_down(request: Request, e: PyMongoError) -> JSONResponse:
        status, detail = failure(e)
        return JSONResponse({"detail": detail}, status)

    def store() -> Db:
        """`db`, else the configured database (connecting is cheap once its indexes exist)."""
        return db if db is not None else connect(settings.mongo, settings.mongo_db)

    def searcher() -> Search:
        if search_fn is not None:
            return search_fn
        return real_search(
            store(), qdrant_url=settings.qdrant_url, qdrant_key=settings.qdrant_api_key
        )

    def calling() -> Call:
        """The model Call; the real one is built once, if needed."""
        with lock:
            if "call" not in real:
                if call is None:
                    load_env(env_file())
                real["call"] = call or make_call()
        made: Call = real["call"]
        return made

    def judging() -> dict[str, Any]:
        """judge's keyword arguments; the real model and Jev clients are built once, if needed."""
        return {
            "search_fn": searcher(),
            "db": store(),
            "root": root,
            "call": calling(),
            "http": web(),
            "reference_run": settings.experiment / "run.json",
        }

    def streaming() -> StreamCall:
        """The summary's stream_call; the real one is built once, if needed."""
        with lock:
            if "stream_call" not in real:
                if stream_call is None:
                    load_env(env_file())
                real["stream_call"] = stream_call or make_stream_call()
        made: StreamCall = real["stream_call"]
        return made

    def web() -> httpx.Client:
        """The client for PubMed, iCite and Jev; built once, if needed."""
        with lock:
            if "http" not in real:
                if http is None:
                    load_env(env_file())  # Jev's key and NCBI's optional email
                real["http"] = http or httpx.Client(timeout=30)
        made: httpx.Client = real["http"]
        return made

    def inboxing() -> dict[str, Any]:
        """add_pdf's and remove_pdf's keyword arguments; the real ones are built once, if needed."""
        web()
        with lock:
            if "indexer" not in real:
                real["indexer"] = indexer or real_indexer(
                    qdrant_url=settings.qdrant_url, qdrant_key=settings.qdrant_api_key
                )
        return {"indexer": real["indexer"], "root": root, "inbox": inbox}

    def one_at_a_time(work: Callable[[Db], dict[str, Any]]) -> dict[str, Any]:
        """`work` on the database, refused while another add or remove runs."""
        if not one_paper.acquire(blocking=False):
            raise HTTPException(409, BUSY)
        try:
            return work(store())
        except pdf_inbox.InboxError as e:
            raise HTTPException(e.status, e.detail) from e
        finally:
            one_paper.release()

    policy = page_policy(PAGE.read_text(encoding="utf-8"), site.analytics)

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:  # no-cache: a redeployed page is picked up on the next load
        return FileResponse(
            PAGE,
            media_type="text/html",
            headers={"Cache-Control": "no-cache", "Content-Security-Policy": policy},
        )

    @app.get("/search")
    def search_endpoint(
        q: Annotated[str, Query(min_length=1)],
        viewer: Viewer,
        edition: Edition = "personal",
        limit: Annotated[int, Query(ge=1, le=1000)] = 20,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        fn = searcher()
        t1 = time.perf_counter()
        try:
            hits = fn(q, edition, limit, viewer)
        except INDEX_DOWN as e:
            raise HTTPException(*failure(e)) from e
        t2 = time.perf_counter()
        results = [
            {
                "passage_id": c.passage_id,
                "score": c.score,
                "section": c.section,
                "kind": c.kind,
                "lines": [c.first, c.last],
                "text": c.lines,
                "paper": c.paper,
            }
            for c in candidates(hits, edition, store(), root, viewer)
        ]
        return {
            "query": q,
            "edition": edition,
            "timing_ms": {
                "search": round((t2 - t1) * 1000),
                "total": round((time.perf_counter() - t0) * 1000),
            },
            "results": results,
        }

    @app.get("/papers/{paper_id}")
    def paper_endpoint(
        paper_id: str, viewer: Viewer, edition: Edition = "personal"
    ) -> dict[str, Any]:
        if not _ID.fullmatch(paper_id):
            raise HTTPException(404)
        d = store()
        r = visible(d, paper_id, viewer)  # another user's upload is not found, not forbidden
        if r is None or edition not in r["editions"]:
            raise HTTPException(404)
        return {
            "meta": paper_dict(r, d.paper_meta.find_one({"_id": r["pmid"]})),
            "blocks": read_blocks(paper_id, root),
            "lines": read_lines(paper_id, 1, r["n_lines"], root),
        }

    @app.get("/papers/{pmid}/pdf")
    def check_pdf_endpoint(pmid: Annotated[int, PathParam(ge=1)], viewer: Viewer) -> dict[str, Any]:
        """What we hold for paper `pmid`, before a PDF is chosen; not held up by an add."""
        try:
            return pdf_inbox.check_pmid(pmid, viewer=viewer, db=store(), http=web())
        except pdf_inbox.InboxError as e:
            raise HTTPException(e.status, e.detail) from e

    async def adding(
        pmid: int,
        request: Request,
        anyway: Sequence[str],
        viewer: str,
        step: Callable[[str], None] = lambda name: None,
    ) -> Callable[[], dict[str, Any]]:
        """The add, ready to run: the body read here (at most MAX_PDF_BYTES), the work for
        one_at_a_time."""
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_PDF_BYTES:
                raise HTTPException(413, f"the PDF is larger than {MAX_PDF_BYTES // 2**20} MB")
        kw = await run_in_threadpool(inboxing)
        read = read_pdf or pdf_inbox.read_pdf
        return lambda: one_at_a_time(
            lambda d: pdf_inbox.add_pdf(
                pmid,
                bytes(body),
                viewer=viewer,
                anyway=frozenset(anyway),
                db=d,
                http=real["http"],
                read=read,
                step=step,
                **kw,
            )
        )

    Anyway = Annotated[list[Literal["not_tb", "mismatch"]], Query()]

    @app.put("/papers/{pmid}/pdf")
    async def add_pdf_endpoint(
        pmid: Annotated[int, PathParam(ge=1)],
        request: Request,
        viewer: Viewer,
        anyway: Anyway = [],  # noqa: B006 - FastAPI copies it
    ) -> dict[str, Any]:
        """The user's PDF of paper `pmid`, as the request body; `anyway` names the refusals the
        user ticked "Add anyway" for."""
        return await run_in_threadpool(await adding(pmid, request, anyway, viewer))

    @app.put("/papers/{pmid}/pdf/stream")
    async def add_pdf_stream(
        pmid: Annotated[int, PathParam(ge=1)],
        request: Request,
        viewer: Viewer,
        anyway: Anyway = [],  # noqa: B006 - FastAPI copies it
    ) -> StreamingResponse:
        """As PUT /papers/{pmid}/pdf, in NDJSON lines: `step` as each step starts (inbox.STEPS),
        then `done` with the answer, or `error` with a status and a detail. The add runs to the
        end even if the reader leaves."""
        events: queue.Queue[str | None] = queue.Queue()
        work = await adding(
            pmid,
            request,
            anyway,
            viewer,
            step=lambda name: events.put(_line(event="step", step=name)),
        )

        def run() -> None:
            try:
                events.put(_line(event="done", **work()))
            except HTTPException as e:
                events.put(_line(event="error", status=e.status_code, detail=e.detail))
            except PyMongoError as e:
                status, detail = failure(e)
                events.put(_line(event="error", status=status, detail=detail))
            except Exception as e:  # the contract's last line; the cause goes to the log  # noqa: BLE001 - logged with its cause
                slog.error("add pdf stream failed", **cause(e))
                events.put(
                    _line(event="error", status=500, detail="internal error; see the server log")
                )
            finally:
                events.put(None)

        threading.Thread(target=run, daemon=True).start()
        return StreamingResponse(iter(events.get, None), media_type="application/x-ndjson")

    @app.get("/papers/{pmid}/pdf-link")
    def pdf_link_endpoint(pmid: Annotated[int, PathParam(ge=1)], viewer: Viewer) -> dict[str, Any]:
        """Where paper `pmid`'s PDF can be found, for the reader's browser to open with their own
        access; doculib downloads nothing."""
        found = links.pdf_link(store(), web(), pmid)
        if found is None:
            raise HTTPException(404, f"no paper with PMID {pmid} in the corpus")
        return found

    @app.delete("/papers/{pmid}/pdf")
    def remove_pdf_endpoint(
        pmid: Annotated[int, PathParam(ge=1)], viewer: Viewer
    ) -> dict[str, Any]:
        kw = inboxing()
        return one_at_a_time(lambda d: pdf_inbox.remove_pdf(pmid, viewer=viewer, db=d, **kw))

    @app.get("/models")
    def models_endpoint() -> dict[str, Any]:
        """The models a request may choose, their price, and the server's settings."""
        return {
            "models": [
                {"id": m, "usd_per_million": dict(zip(("input", "output"), PRICE[m], strict=True))}
                for m in EFFORT
            ],
            "steps": STEP_MODELS,
            "defaults": {
                "claim": settings.claim_model,
                "judge": settings.judge_model,
                "summary": settings.summary_model,
                "review": settings.review_model,
                "jev_threshold": DROP and DROP[0],
            },
        }

    def admitted(d: Db, viewer: str, start: Callable[[], str]) -> str:
        """start(), the run's id, if the viewer has a question left; else a 429. With sign-in off
        nothing is counted."""
        if not site.signin:
            return start()
        with counting:  # the count and the run it admits, so a burst cannot all pass the count
            a = allowance(d, site, viewer)
            if not a.admitted:
                wait = wait_text(a.retry_after)
                raise HTTPException(
                    429,
                    (
                        f"You have no credits left today; the next opens in {wait}."
                        if a.refused_by == "own"
                        else f"Today's credits for this site are used up; the next opens in {wait}."
                    ),
                    headers={"Retry-After": str(max(1, math.ceil(a.retry_after)))},
                )
            return start()

    @app.get("/me")
    def me(request: Request) -> dict[str, Any]:
        """What this site lets the page offer, and who is signed in."""
        cookie = request.cookies.get(orcid.SESSION_COOKIE)
        signin = site.signin
        who = signin and orcid.read_session(signin.secret, cookie)
        name = orcid.session_name(signin.secret, cookie) if signin and who else None
        return {
            "signin": site.signin is not None,
            "orcid": who or None,
            "name": name or None,
            "per_day": per_day(site, who) if who else None,
            "left": allowance(store(), site, who).left if who else None,
            "settings": site.settings,
            "add_paper": site.add_paper,
            "review": site.review,
            "footer_links": list(site.footer_links),
            "analytics": site.analytics,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        store().command("ping")  # a database that does not answer is the 503 above
        return {"status": "ok"}

    @app.post("/claims/support")
    def support_endpoint(req: SupportRequest, viewer: Viewer) -> dict[str, Any]:
        req = pinned_support(req, site)
        kw = judging()
        run_id = runs.start(kw["db"], viewer, req.as_run(settings), streamed=False)
        try:
            j = judge(
                req.claim, req.edition, fresh=req.fresh, viewer=viewer, **kw, **req.models(settings)
            )
        except Exception as e:
            status, detail = failure(e) if isinstance(e, FAILURES) else (500, "internal error")
            runs.finish(kw["db"], run_id, "error", **error_of(e, status, detail))
            if isinstance(e, FAILURES):
                raise HTTPException(status, detail) from e
            raise
        body = support_body(j, req, root, settings, run_id)
        runs.finish(kw["db"], run_id, "done", **kept(j, body))
        return body

    @app.post("/claims/support/stream")
    def support_stream(req: SupportRequest, viewer: Viewer) -> StreamingResponse:
        req = pinned_support(req, site)
        kw = judging()
        run_id = admitted(
            kw["db"],
            viewer,
            lambda: runs.start(kw["db"], viewer, req.as_run(settings), streamed=True),
        )
        events = judge_events(
            req.claim, req.edition, fresh=req.fresh, viewer=viewer, **kw, **req.models(settings)
        )
        return StreamingResponse(
            support_lines(
                events, req, root, settings, run_id, partial(runs.finish, kw["db"], run_id)
            ),
            media_type="application/x-ndjson",
        )

    @app.post("/claims/summarize")
    def summarize_endpoint(req: SummaryRequest, viewer: Viewer) -> StreamingResponse:
        req = pinned_summary(req, site)
        d = store()
        if site.signin:
            req = own_run(d, req, viewer)
        req = req.model_copy(update={"model": req.model or settings.summary_model})
        asked = {
            "at": runs.now(),
            "request": {
                "model": req.model,
                "effort": req.effort or SUMMARY_EFFORT,
                "fresh": req.fresh,
                "found": req.found,
            },
            "sources": [
                {"n": s.n, "side": s.side, "passage_id": s.passage_id} for s in req.sources
            ],
        }
        return StreamingResponse(
            summary_lines(summarize(d, streaming(), req), partial(noted, d, req, asked)),
            media_type="application/x-ndjson",
        )

    def noted(d: Db, req: SummaryRequest, asked: dict[str, Any], got: dict[str, Any]) -> None:
        runs.attach(d, req.run_id, "summaries", asked | got)
        if site.signin and req.run_id and got.get("cached") is True:  # cached: it cost nothing
            runs.give_back(d, req.run_id)

    def own_run(d: Db, req: SummaryRequest, viewer: str) -> SummaryRequest:
        """With sign-in on: `req` as a summary of the viewer's own finished run, its text all
        from the run, an attempt counted on it (two a run)."""
        if req.run_id is None:
            raise HTTPException(422, "a summary names the run it summarizes")
        run = runs.reserve_summary(d, req.run_id, viewer)
        if run is None:
            had = d.runs.find_one({"_id": req.run_id, "viewer": viewer}, {"status": 1})
            if had is None:
                raise HTTPException(404, "no such answer")
            if had["status"] != "done":
                raise HTTPException(409, "the answer is not finished")
            raise HTTPException(429, "This answer has had its two summaries.")
        try:
            return from_run(req, run, root)
        except ValueError as e:  # nothing was asked of the model
            runs.give_back(d, req.run_id)
            raise HTTPException(422, str(e)) from e

    @app.post("/claims/review")
    def review_endpoint(req: ReviewRequest, viewer: Viewer) -> dict[str, Any]:
        d, t0, at = store(), time.perf_counter(), runs.now()
        req = req.model_copy(update={"model": req.model or settings.review_model})

        def note(**got: Any) -> None:
            runs.attach(
                d,
                req.run_id,
                "reviews",
                {
                    "at": at,
                    "request": {
                        "model": req.model,
                        "web": req.web,
                        "fresh": req.fresh,
                        "label": req.label,
                    },
                    "latency_ms": round((time.perf_counter() - t0) * 1000),
                }
                | got,
            )

        try:
            out = review(d, calling(), req)
        except ReviewError as e:
            note(outcome="error", **error_of(e, e.status, str(e)))
            raise HTTPException(e.status, str(e)) from e
        except FAILURES as e:
            status, detail = failure(e)
            note(outcome="error", **error_of(e, status, detail))
            raise HTTPException(status, detail) from e
        note(outcome="answer", **out)
        return out

    if site.signin:
        signing_in(app, site.signin, web)
    off = (
        (SETTINGS_PATHS if not site.settings else set())
        | (ADD_PAPER_PATHS if not site.add_paper else set())
        | (REVIEW_PATHS if not site.review else set())
        | (SIGNIN_PATHS if site.signin else set())
    )
    app.router.routes = [r for r in app.router.routes if getattr(r, "path", None) not in off]
    return app


def _set_cookie(response: Response, name: str, value: str, max_age: float) -> None:
    response.set_cookie(
        name, value, max_age=int(max_age), httponly=True, secure=True, samesite="lax", path="/"
    )


def signing_in(app: FastAPI, signin: SignIn, web: Callable[[], httpx.Client]) -> None:
    """GET /auth/orcid and its callback, POST /auth/signout. Every redirect goes to the site's
    public URL, never one built from the request: behind the proxy the request says http."""

    @app.get("/auth/orcid", include_in_schema=False)
    def orcid_start(next: str = "/") -> RedirectResponse:
        nonce = secrets.token_urlsafe(16)
        response = RedirectResponse(orcid.authorize_url(signin, nonce), status_code=302)
        _set_cookie(
            response,
            orcid.STATE_COOKIE,
            orcid.make_state(signin.secret, nonce, next),
            orcid.STATE_SECONDS,
        )
        return response

    @app.get(orcid.CALLBACK, include_in_schema=False)
    def orcid_callback(request: Request, code: str = "", state: str = "") -> RedirectResponse:
        saved = orcid.read_state(signin.secret, request.cookies.get(orcid.STATE_COOKIE))
        # compare_digest raises on non-ASCII str, so compare the bytes
        state_ok = bool(saved and secrets.compare_digest(saved[0].encode(), state.encode()))
        got = orcid.exchange_code(signin, code, web()) if state_ok and code else None
        who, name = got or (None, "")
        target = saved[1] if state_ok and saved else "/"  # a matching state returns to its page
        if who is None:
            target += ("&" if "?" in target else "?") + "signin=failed"
        response = RedirectResponse(signin.public_url + target, status_code=302)
        response.delete_cookie(
            orcid.STATE_COOKIE, path="/", secure=True, httponly=True, samesite="lax"
        )
        if who:
            _set_cookie(
                response,
                orcid.SESSION_COOKIE,
                orcid.make_session(signin.secret, who, name),
                orcid.SESSION_SECONDS,
            )
        return response

    @app.post("/auth/signout", status_code=204, include_in_schema=False)
    def signout() -> Response:
        response = Response(status_code=204)
        response.delete_cookie(
            orcid.SESSION_COOKIE, path="/", secure=True, httponly=True, samesite="lax"
        )
        return response
