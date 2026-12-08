"""One record per run of the evidence API, for analysing how it performs: what was asked, the
typed claim, every passage retrieved, the answer, and each summary and cross validation asked for
it. Written as the run goes, so a run that fails or whose reader leaves is kept too. Nobody can
open a past run from the page (until there are logins)."""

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
            "summary_attempts": 0,
        }
    )
    return run_id


def reserve_summary(db: Db, run_id: str, viewer: str, most: int = 2) -> dict[str, Any] | None:
    """Run `run_id`, one more summary attempt counted on it, if it is `viewer`'s, done, and has
    had fewer than `most`; else None. One update, so two at once cannot both take the last."""
    return db.runs.find_one_and_update(
        {"_id": run_id, "viewer": viewer, "status": "done", "summary_attempts": {"$lt": most}},
        {"$inc": {"summary_attempts": 1}},
    )


def give_back(db: Db, run_id: str) -> None:
    """An attempt that cost nothing, not counted after all."""
    db.runs.update_one({"_id": run_id}, {"$inc": {"summary_attempts": -1}})


def finish(db: Db, run_id: str, status: str, **fields: Any) -> None:
    """The run's end: done, error or abandoned, with what it got to (typed_claim, query,
    retrieved, response, error). A failed write is logged: the record never costs the answer."""
    try:
        db.runs.update_one(
            {"_id": run_id}, {"$set": {"status": status, "finished_at": now(), **fields}}
        )
    except PyMongoError as e:
        log.warning("run not recorded", run_id=run_id, **cause(e))


def attach(db: Db, run_id: str | None, field: str, entry: dict[str, Any]) -> None:
    """One summary or review added to run `run_id`'s `field`; None, a request naming no run."""
    if run_id is None:
        return
    try:
        if not db.runs.update_one({"_id": run_id}, {"$push": {field: entry}}).matched_count:
            log.warning("no such run", run_id=run_id, field=field)
    except PyMongoError as e:
        log.warning("run not recorded", run_id=run_id, field=field, **cause(e))
