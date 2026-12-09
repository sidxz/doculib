"""GET, PUT and DELETE /papers/{pmid}/pdf and PUT /papers/{pmid}/pdf/stream: the user's own PDFs,
served where the site lets users add papers; GET /papers/{pmid}/pdf-link, where to find a PDF,
served by every site."""

import queue
import threading
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal

import structlog
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pymongo.errors import PyMongoError

from doculib import inbox as pdf_inbox
from doculib import links
from doculib.db import Db
from doculib.logs import cause
from doculib.web.deps import (
    DbDep,
    HttpDep,
    InboxDep,
    IndexerDep,
    KeysDep,
    ReadPdfDep,
    RootDep,
    Viewer,
)
from doculib.web.errors import failure
from doculib.web.schemas import (
    AddDone,
    PdfAdded,
    PdfCheck,
    PdfLink,
    PdfRemoved,
    StepEvent,
    StreamError,
    ndjson,
)
from doculib.web.streams import INTERNAL, _line

MAX_PDF_BYTES = 100 * 2**20
# the body is the PDF itself, read raw (adding), so FastAPI cannot see it
PDF_BODY = {
    "requestBody": {
        "required": True,
        "content": {"application/pdf": {"schema": {"type": "string", "format": "binary"}}},
    }
}
BUSY = "another paper is being added or removed; try again when it is done"
PMID = Annotated[int, PathParam(ge=1)]
Anyway = Annotated[list[Literal["not_tb", "mismatch"]], Query()]
router = APIRouter()
link = APIRouter()
slog = structlog.get_logger(__name__)


def one_at_a_time(request: Request, db: Db, work: Callable[[Db], dict[str, Any]]) -> dict[str, Any]:
    """`work` on the database, refused while another add or remove runs."""
    one_paper: threading.Lock = request.app.state.one_paper
    if not one_paper.acquire(blocking=False):
        raise HTTPException(409, BUSY)
    try:
        return work(db)
    except pdf_inbox.InboxError as e:
        raise HTTPException(e.status, e.detail) from e
    finally:
        one_paper.release()


@router.get("/papers/{pmid}/pdf", response_model=PdfCheck, response_model_exclude_unset=True)
def check_pdf_endpoint(pmid: PMID, viewer: Viewer, db: DbDep, http: HttpDep) -> dict[str, Any]:
    """What we hold for paper `pmid`, before a PDF is chosen; not held up by an add."""
    try:
        return pdf_inbox.check_pmid(pmid, viewer=viewer, db=db, http=http)
    except pdf_inbox.InboxError as e:
        raise HTTPException(e.status, e.detail) from e


async def adding(
    pmid: int,
    request: Request,
    anyway: Sequence[str],
    viewer: str,
    db: Db,
    kw: dict[str, Any],
    step: Callable[[str], None] = lambda name: None,
) -> Callable[[], dict[str, Any]]:
    """The add, ready to run: the body read here (at most MAX_PDF_BYTES), the work for
    one_at_a_time. `kw` is add_pdf's http, read, indexer, root, inbox and openrouter_key."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_PDF_BYTES:
            raise HTTPException(413, f"the PDF is larger than {MAX_PDF_BYTES // 2**20} MB")
    return lambda: one_at_a_time(
        request,
        db,
        lambda d: pdf_inbox.add_pdf(
            pmid,
            bytes(body),
            viewer=viewer,
            anyway=frozenset(anyway),
            db=d,
            step=step,
            **kw,
        ),
    )


@router.put(
    "/papers/{pmid}/pdf",
    response_model=PdfAdded,
    response_model_exclude_unset=True,
    openapi_extra=PDF_BODY,
)
async def add_pdf_endpoint(
    pmid: PMID,
    request: Request,
    viewer: Viewer,
    keys: KeysDep,
    db: DbDep,
    http: HttpDep,
    read: ReadPdfDep,
    indexer: IndexerDep,
    root: RootDep,
    inbox: InboxDep,
    anyway: Anyway = [],  # noqa: B006 - FastAPI copies it
) -> dict[str, Any]:
    """The user's PDF of paper `pmid`, as the request body; `anyway` names the refusals the
    user ticked "Add anyway" for."""
    kw = {
        "http": http,
        "read": read,
        "indexer": indexer,
        "root": root,
        "inbox": inbox,
        "openrouter_key": keys.get("openrouter"),
    }
    return await run_in_threadpool(await adding(pmid, request, anyway, viewer, db, kw))


@router.put("/papers/{pmid}/pdf/stream", **ndjson("AddPdfEvent"), openapi_extra=PDF_BODY)
async def add_pdf_stream(
    pmid: PMID,
    request: Request,
    viewer: Viewer,
    keys: KeysDep,
    db: DbDep,
    http: HttpDep,
    read: ReadPdfDep,
    indexer: IndexerDep,
    root: RootDep,
    inbox: InboxDep,
    anyway: Anyway = [],  # noqa: B006 - FastAPI copies it
) -> StreamingResponse:
    """As PUT /v1/papers/{pmid}/pdf, in NDJSON lines: `step` as each step starts (inbox.STEPS),
    then `done` with the answer, or `error` with a status and a detail. The add runs to the
    end even if the reader leaves."""
    events: queue.Queue[str | None] = queue.Queue()
    kw = {
        "http": http,
        "read": read,
        "indexer": indexer,
        "root": root,
        "inbox": inbox,
        "openrouter_key": keys.get("openrouter"),
    }
    work = await adding(
        pmid,
        request,
        anyway,
        viewer,
        db,
        kw,
        step=lambda name: events.put(_line(StepEvent(event="step", step=name))),
    )

    def run() -> None:
        try:
            events.put(_line(AddDone(event="done", **work())))
        except HTTPException as e:
            events.put(_line(StreamError(event="error", status=e.status_code, detail=e.detail)))
        except PyMongoError as e:
            status, detail = failure(e)
            events.put(_line(StreamError(event="error", status=status, detail=detail)))
        except Exception as e:  # the contract's last line; the cause goes to the log  # noqa: BLE001 - logged with its cause
            slog.error("add pdf stream failed", **cause(e))
            events.put(_line(INTERNAL))
        finally:
            events.put(None)

    threading.Thread(target=run, daemon=True).start()
    return StreamingResponse(iter(events.get, None), media_type="application/x-ndjson")


@router.delete("/papers/{pmid}/pdf", response_model=PdfRemoved, response_model_exclude_unset=True)
def remove_pdf_endpoint(
    pmid: PMID,
    request: Request,
    viewer: Viewer,
    db: DbDep,
    indexer: IndexerDep,
    root: RootDep,
    inbox: InboxDep,
) -> dict[str, Any]:
    return one_at_a_time(
        request,
        db,
        lambda d: pdf_inbox.remove_pdf(
            pmid, viewer=viewer, db=d, indexer=indexer, root=root, inbox=inbox
        ),
    )


@link.get("/papers/{pmid}/pdf-link", response_model=PdfLink, response_model_exclude_unset=True)
def pdf_link_endpoint(pmid: PMID, viewer: Viewer, db: DbDep, http: HttpDep) -> dict[str, Any]:
    """Where paper `pmid`'s PDF can be found, for the reader's browser to open with their own
    access; doculib downloads nothing."""
    found = links.pdf_link(db, http, pmid)
    if found is None:
        raise HTTPException(404, f"no paper with PMID {pmid} in the corpus")
    return found
