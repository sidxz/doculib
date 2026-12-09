"""POST /claims/review: a second model's opinion of a summary, kept with its run. Advisory only;
nothing it says changes the answer."""

import time
from typing import Any

from fastapi import APIRouter, HTTPException

from doculib import runs
from doculib.llm import paid_by
from doculib.review import ReviewError, ReviewRequest, review
from doculib.web.deps import CallsDep, DbDep, KeysDep, SettingsDep, Viewer, route_of
from doculib.web.errors import FAILURES, error_of, failure
from doculib.web.schemas import ReviewAnswer

router = APIRouter()


@router.post("/claims/review", response_model=ReviewAnswer, response_model_exclude_unset=True)
def review_endpoint(
    req: ReviewRequest,
    viewer: Viewer,
    settings: SettingsDep,
    db: DbDep,
    calls: CallsDep,
    keys: KeysDep,
) -> dict[str, Any]:
    t0, at = time.perf_counter(), runs.now()
    model = req.model or settings.review_model
    route = route_of(model, "review", keys, req.route)
    req = req.model_copy(update={"model": model, "route": route})

    def note(**got: Any) -> None:
        runs.attach(
            db,
            req.run_id,
            viewer,
            "reviews",
            {
                "at": at,
                "request": {
                    "model": req.model,
                    "route": route,
                    "web": req.web,
                    "fresh": req.fresh,
                    "label": req.label,
                },
                "latency_ms": round((time.perf_counter() - t0) * 1000),
            }
            | got,
        )

    try:
        out = review(db, paid_by(calls(route, keys[route]), viewer), req)
    except ReviewError as e:
        note(outcome="error", **error_of(e, e.status, str(e)))
        raise HTTPException(e.status, str(e)) from e
    except FAILURES as e:
        status, detail = failure(e)
        note(outcome="error", **error_of(e, status, detail))
        raise HTTPException(status, detail) from e
    note(outcome="answer", **out)
    return out
