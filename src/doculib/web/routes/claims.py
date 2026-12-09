"""POST /claims/support/stream and /claims/summarize, served by every site; POST /claims/support,
the same answer in one body, which only openapi.contract() serves. Each run is recorded in runs,
with its summaries."""

from functools import partial
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from doculib import runs
from doculib.config import SUMMARY_EFFORT
from doculib.db import Db
from doculib.judge import judge, judge_events
from doculib.summary import SummaryRequest, from_run, summarize
from doculib.web.answers import SupportRequest, kept, support_body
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
from doculib.web.streams import summary_lines, support_lines

router = APIRouter()
direct = APIRouter()


@direct.post("/claims/support", response_model=SupportAnswer, response_model_exclude_unset=True)
def support_endpoint(
    req: SupportRequest,
    viewer: Viewer,
    settings: SettingsDep,
    db: DbDep,
    root: RootDep,
    search_fn: SearchDep,
    call: CallDep,
    http: HttpDep,
) -> dict[str, Any]:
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
    viewer: Viewer,
    settings: SettingsDep,
    db: DbDep,
    root: RootDep,
    search_fn: SearchDep,
    call: CallDep,
    http: HttpDep,
) -> StreamingResponse:
    run_id = runs.start(db, viewer, req.as_run(settings), streamed=True)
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
        summary_lines(summarize(db, stream_call, req), partial(noted, db, req, asked)),
        media_type="application/x-ndjson",
    )


def noted(db: Db, req: SummaryRequest, asked: dict[str, Any], got: dict[str, Any]) -> None:
    runs.attach(db, req.run_id, "summaries", asked | got)


def own_run(db: Db, req: SummaryRequest, viewer: str, root: Path) -> SummaryRequest:
    """With sign-in on: `req` as a summary of the viewer's own finished run, its text all from
    the run."""
    if req.run_id is None:
        raise HTTPException(422, "a summary names the run it summarizes")
    run = db.runs.find_one({"_id": req.run_id, "viewer": viewer})
    if run is None:
        raise HTTPException(404, "no such answer")
    if run["status"] != "done":
        raise HTTPException(409, "the answer is not finished")
    try:
        return from_run(req, run, root)
    except ValueError as e:  # nothing was asked of the model
        raise HTTPException(422, str(e)) from e
