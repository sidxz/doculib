"""POST /claims/support/stream and /claims/summarize, served by every site; POST /claims/support,
the same answer in one body, which only openapi.contract() serves. Each run is recorded in runs,
with its summaries, and GET /runs, /runs/{run_id} and its PDF give the viewer's own back."""

import re
from functools import partial
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import Response, StreamingResponse

from doculib import runs
from doculib.config import SUMMARY_EFFORT, Route
from doculib.db import Db
from doculib.folders import read_lines
from doculib.judge import judge, judge_events
from doculib.llm import paid_by, paid_by_stream
from doculib.settings import Settings
from doculib.summary import SummaryRequest, from_run, summarize
from doculib.web import orcid, report
from doculib.web.answers import LISTS, SupportRequest, kept, support_body
from doculib.web.deps import (
    Calls,
    CallsDep,
    DbDep,
    HttpDep,
    KeysDep,
    RootDep,
    SearchDep,
    SettingsDep,
    SiteDep,
    StreamCallsDep,
    Viewer,
    route_of,
)
from doculib.web.errors import FAILURES, error_of, failure
from doculib.web.schemas import PastRun, PastRuns, SupportAnswer, ndjson
from doculib.web.streams import summary_lines, support_lines

router = APIRouter()
direct = APIRouter()


def support_routes(
    req: SupportRequest, settings: Settings, keys: dict[Route, str], calls: Calls, viewer: str
) -> tuple[dict[str, Route], dict[str, Any]]:
    """(the route of each stage, judge's keyword arguments for its calls) on the viewer's own
    keys, each call recorded as theirs; 409 or 422 before anything is recorded."""
    m = req.models(settings)
    routes = {
        "claim": route_of(m["claim_model"], "claim", keys, req.claim_route),
        "judge": route_of(m["model"], "judge", keys, req.judge_route),
    }
    return routes, {
        "claim_call": paid_by(calls(routes["claim"], keys[routes["claim"]]), viewer),
        "call": paid_by(calls(routes["judge"], keys[routes["judge"]]), viewer),
        "openrouter_key": keys.get("openrouter"),
    }


ERROR = {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorDetail"}}}
KEY_FAILED: dict[int | str, dict[str, Any]] = {
    402: {"description": "A model provider says the account has no credit", "content": ERROR},
    409: {
        "description": "A model key the ask needs is not saved, or its provider refused it; or a"
        " fresh ask of an experiment claim",
        "content": ERROR,
    },
}


@direct.post(
    "/claims/support",
    response_model=SupportAnswer,
    response_model_exclude_unset=True,
    responses=KEY_FAILED,
)
def support_endpoint(
    req: SupportRequest,
    viewer: Viewer,
    settings: SettingsDep,
    db: DbDep,
    root: RootDep,
    search_fn: SearchDep,
    calls: CallsDep,
    keys: KeysDep,
    http: HttpDep,
) -> dict[str, Any]:
    routes, kw = support_routes(req, settings, keys, calls, viewer)
    run_id = runs.start(db, viewer, req.as_run(settings, routes), streamed=False)
    try:
        j = judge(
            req.claim,
            req.edition,
            fresh=req.fresh,
            viewer=viewer,
            search_fn=search_fn,
            db=db,
            root=root,
            http=http,
            reference_run=settings.experiment / "run.json",
            **req.models(settings),
            **kw,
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
    calls: CallsDep,
    keys: KeysDep,
    http: HttpDep,
) -> StreamingResponse:
    routes, kw = support_routes(req, settings, keys, calls, viewer)
    run_id = runs.start(db, viewer, req.as_run(settings, routes), streamed=True)
    events = judge_events(
        req.claim,
        req.edition,
        fresh=req.fresh,
        viewer=viewer,
        search_fn=search_fn,
        db=db,
        root=root,
        http=http,
        reference_run=settings.experiment / "run.json",
        **req.models(settings),
        **kw,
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
    stream_calls: StreamCallsDep,
    keys: KeysDep,
) -> StreamingResponse:
    if site.signin:
        req = own_run(db, req, viewer, root)
    model = req.model or settings.summary_model
    route = route_of(model, "summary", keys, req.route)
    req = req.model_copy(update={"model": model, "route": route})
    asked = {
        "at": runs.now(),
        "request": {
            "model": req.model,
            "route": route,
            "effort": req.effort or SUMMARY_EFFORT,
            "fresh": req.fresh,
            "found": req.found,
        },
        "sources": [{"n": s.n, "side": s.side, "passage_id": s.passage_id} for s in req.sources],
    }
    return StreamingResponse(
        summary_lines(
            summarize(db, paid_by_stream(stream_calls(route, keys[route]), viewer), req),
            partial(noted, db, req, viewer, asked),
        ),
        media_type="application/x-ndjson",
    )


def noted(
    db: Db, req: SummaryRequest, viewer: str, asked: dict[str, Any], got: dict[str, Any]
) -> None:
    runs.attach(db, req.run_id, viewer, "summaries", asked | got)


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


@router.get("/runs", response_model=PastRuns)
def past_runs(
    viewer: Viewer, db: DbDep, q: Annotated[str, Query(max_length=200)] = ""
) -> dict[str, Any]:
    """The viewer's last 50 answered claims, newest first; with q, those containing it."""
    mine: dict[str, Any] = {"viewer": viewer, "status": "done"}
    if q.strip():
        mine["request.claim"] = {"$regex": re.escape(q.strip()), "$options": "i"}
    found = (
        db.runs.find(mine, {"request.claim": 1, "started_at": 1}).sort("started_at", -1).limit(50)
    )
    return {
        "runs": [
            {"id": r["_id"], "claim": r["request"]["claim"], "at": r["started_at"]} for r in found
        ]
    }


RunId = Annotated[str, PathParam(pattern=runs.RUN_ID)]


@router.get("/runs/{run_id}", response_model=PastRun, response_model_exclude_unset=True)
def past_run(run_id: RunId, viewer: Viewer, db: DbDep, root: RootDep) -> dict[str, Any]:
    """The viewer's own answered run as the page shows it again; nothing is asked anew."""
    run = answered(db, viewer, run_id, root)
    return {k: run[k] for k in ("response", "summary", "review")}


@router.get(
    "/runs/{run_id}/pdf",
    response_class=Response,
    responses={200: {"description": "The answer as a PDF", "content": {"application/pdf": {}}}},
)
def past_run_pdf(
    run_id: RunId,
    request: Request,
    viewer: Viewer,
    site: SiteDep,
    db: DbDep,
    root: RootDep,
    tz: Annotated[str, Query(max_length=64)] = "UTC",
) -> Response:
    """The viewer's own answered run as a PDF: its claim, how it was read, the summary, the
    evidence by year and each side's passages, then the run's id and models; exported by the
    viewer's name, at a time in their time zone `tz`."""
    run = answered(db, viewer, run_id, root)
    cookie = request.cookies.get(orcid.SESSION_COOKIE)
    name = site.signin and orcid.session_name(site.signin.secret, cookie)
    disposition = f'attachment; filename="{report.filename(run)}"'
    return Response(
        report.pdf(run, name or viewer, tz),
        media_type="application/pdf",
        headers={"Content-Disposition": disposition},
    )


def answered(db: Db, viewer: str, run_id: str, root: Path) -> dict[str, Any]:
    """The viewer's answered run, its passages' lines read back, with `summary` and `review`,
    the last of each that came back; a 404 when there is none."""
    run = db.runs.find_one({"_id": run_id, "viewer": viewer, "status": "done"})
    if run is None:
        raise HTTPException(404, "no such answer")
    response = run["response"]
    for item in (i for k in LISTS for i in response[k]):
        pid, span = item["passage_id"].rsplit(":", 1)
        first, last = map(int, span.split("-"))
        try:
            item["context"] = read_lines(pid, first, last, root)
        except OSError:  # an upload removed since: the evidence sentences still show
            item["context"] = None

    def last_answer(xs: list[dict[str, Any]]) -> dict[str, Any] | None:
        return next((x for x in reversed(xs) if x.get("outcome") == "answer"), None)

    return run | {"summary": last_answer(run["summaries"]), "review": last_answer(run["reviews"])}
