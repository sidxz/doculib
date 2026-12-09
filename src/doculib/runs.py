"""One record per run of the evidence API, for analysing how it performs: what was asked, the
typed claim, every passage retrieved, the answer, and each summary and cross validation asked for
it. Written as the run goes, so a run that fails or whose reader leaves is kept too. Its viewer
opens an answered one again from the page's History (GET /v1/runs)."""

import uuid
from datetime import UTC, datetime
from typing import Any

import structlog
from pymongo.errors import PyMongoError

from doculib.db import Db
from doculib.logs import cause

RUN_ID = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
log = structlog.get_logger(__name__)


def now() -> str:
    return datetime.now(UTC).isoformat()


def start(db: Db, viewer: str, request: dict[str, Any], streamed: bool) -> str:
    """A new run's id, its record written as running."""
    run_id = str(uuid.uuid4())
    db.runs.insert_one(
        {
            "_id": run_id,
            "status": "running",
            "started_at": now(),
            "finished_at": None,
            "viewer": viewer,
            "streamed": streamed,
            "request": request,
            "summaries": [],
            "reviews": [],
        }
    )
    return run_id


def finish(db: Db, run_id: str, status: str, **fields: Any) -> None:
    """The run's end: done, error or abandoned, with what it got to (typed_claim, query,
    retrieved, response, error). A failed write is logged: the record never costs the answer."""
    try:
        db.runs.update_one(
            {"_id": run_id}, {"$set": {"status": status, "finished_at": now(), **fields}}
        )
    except PyMongoError as e:
        log.warning("run not recorded", run_id=run_id, **cause(e))


def attach(db: Db, run_id: str | None, viewer: str, field: str, entry: dict[str, Any]) -> None:
    """One summary or review added to `field` of run `run_id`, if it is `viewer`'s; None, a
    request naming no run."""
    if run_id is None:
        return
    try:
        mine = {"_id": run_id, "viewer": viewer}
        if not db.runs.update_one(mine, {"$push": {field: entry}}).matched_count:
            log.warning("no such run", run_id=run_id, field=field)
    except PyMongoError as e:
        log.warning("run not recorded", run_id=run_id, field=field, **cause(e))
