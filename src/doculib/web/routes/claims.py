"""POST /claims/support/stream and /claims/summarize, served by every site; POST /claims/support,
the same answer in one body, which a public site does not serve. Each run is recorded in runs,
with its summaries."""

import math
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from doculib import runs
from doculib.config import SUMMARY_EFFORT
from doculib.db import Db
from doculib.judge import judge, judge_events
from doculib.summary import SummaryRequest, from_run, summarize
from doculib.web.answers import SupportRequest, kept, pinned_summary, pinned_support, support_body
from doculib.web.deps import (
    CallDep,
    DbDep,
    HttpDep,
    RootDep,
    SearchDep,
    SettingsDep,
    SiteDep,
    StreamCallDep,
    Viewer,
)
from doculib.web.errors import FAILURES, error_of, failure
from doculib.web.schemas import SupportAnswer, ndjson
from doculib.web.site import Site, allowance, wait_text
from doculib.web.streams import summary_lines, support_lines

router = APIRouter()
direct = APIRouter()


def admitted(
    site: Site, counting: threading.Lock, db: Db, viewer: str, start: Callable[[], str]
) -> str:
    """start(), the run's id, if the viewer has a question left; else a 429. With sign-in off
    nothing is counted."""
    if not site.signin:
        return start()
    with counting:  # the count and the run it admits, so a burst cannot all pass the count
        a = allowance(db, site, viewer)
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


@direct.post("/claims/support", response_model=SupportAnswer, response_model_exclude_unset=True)
def support_endpoint(
    req: SupportRequest,
    viewer: Viewer,
    settings: SettingsDep,
    site: SiteDep,
    db: DbDep,
    root: RootDep,
    search_fn: SearchDep,
    call: CallDep,
    http: HttpDep,
) -> dict[str, Any]:
    req = pinned_support(req, site)
    run_id = runs.start(db, viewer, req.as_run(settings), streamed=False)
    try:
        j = judge(
            req.claim,
            req.edition,
            fresh=req.fresh,
            viewer=viewer,
            search_fn=search_fn,
            db=db,
            root=root,
            call=call,
            http=http,
            reference_run=settings.experiment / "run.json",
            **req.models(settings),
        )
    except Exception as e:
        status, detail = failure(e) if isinstance(e, FAILURES) else (500, "internal error")
        runs.finish(db, run_id, "error", **error_of(e, status, detail))
        if isinstance(e, FAILURES):
            raise HTTPException(status, detail) from e
        raise
    body = support_body(j, req, root, settings, run_id)
    runs.finish(db, run_id, "done", **kept(j, body))
    return body


@router.post("/claims/support/stream", **ndjson("SupportEvent"))
def support_stream(
    req: SupportRequest,
    request: Request,
    viewer: Viewer,
    settings: SettingsDep,
    site: SiteDep,
    db: DbDep,
    root: RootDep,
    search_fn: SearchDep,
    call: CallDep,
    http: HttpDep,
) -> StreamingResponse:
    req = pinned_support(req, site)
    run_id = admitted(
        site,
        request.app.state.counting,
        db,
        viewer,
        lambda: runs.start(db, viewer, req.as_run(settings), streamed=True),
    )
    events = judge_events(
        req.claim,
        req.edition,
        fresh=req.fresh,
        viewer=viewer,
        search_fn=search_fn,
        db=db,
        root=root,
        call=call,
        http=http,
        reference_run=settings.experiment / "run.json",
        **req.models(settings),
    )
    return StreamingResponse(
        support_lines(events, req, root, settings, run_id, partial(runs.finish, db, run_id)),
        media_type="application/x-ndjson",
    )


# FastAPI's 422 lists what failed validation; own_run's says in a sentence which run it cannot use
SUMMARY_422 = {
    "description": "Invalid, or not a run it can summarize",
    "content": {
        "application/json": {
            "schema": {
                "anyOf": [
                    {"$ref": "#/components/schemas/HTTPValidationError"},
                    {"$ref": "#/components/schemas/ErrorDetail"},
                ]
            }
        }
    },
}


@router.post("/claims/summarize", **ndjson("SummaryEvent", {422: SUMMARY_422}))
def summarize_endpoint(
    req: SummaryRequest,
    viewer: Viewer,
    settings: SettingsDep,
    site: SiteDep,
    db: DbDep,
    root: RootDep,
    stream_call: StreamCallDep,
) -> StreamingResponse:
    req = pinned_summary(req, site)
    if site.signin:
        req = own_run(db, req, viewer, root)
    req = req.model_copy(update={"model": req.model or settings.summary_model})
    asked = {
        "at": runs.now(),
        "request": {
            "model": req.model,
            "effort": req.effort or SUMMARY_EFFORT,
            "fresh": req.fresh,
            "found": req.found,
        },
        "sources": [{"n": s.n, "side": s.side, "passage_id": s.passage_id} for s in req.sources],
    }
    return StreamingResponse(
        summary_lines(summarize(db, stream_call, req), partial(noted, db, site, req, asked)),
        media_type="application/x-ndjson",
    )


def noted(
    db: Db, site: Site, req: SummaryRequest, asked: dict[str, Any], got: dict[str, Any]
) -> None:
    runs.attach(db, req.run_id, "summaries", asked | got)
    if site.signin and req.run_id and got.get("cached") is True:  # cached: it cost nothing
        runs.give_back(db, req.run_id)


def own_run(db: Db, req: SummaryRequest, viewer: str, root: Path) -> SummaryRequest:
    """With sign-in on: `req` as a summary of the viewer's own finished run, its text all from
    the run, an attempt counted on it (two a run)."""
    if req.run_id is None:
        raise HTTPException(422, "a summary names the run it summarizes")
    run = runs.reserve_summary(db, req.run_id, viewer)
    if run is None:
        had = db.runs.find_one({"_id": req.run_id, "viewer": viewer}, {"status": 1})
        if had is None:
            raise HTTPException(404, "no such answer")
        if had["status"] != "done":
            raise HTTPException(409, "the answer is not finished")
        raise HTTPException(429, "This answer has had its two summaries.")
    try:
        return from_run(req, run, root)
    except ValueError as e:  # nothing was asked of the model
        runs.give_back(db, req.run_id)
        raise HTTPException(422, str(e)) from e
