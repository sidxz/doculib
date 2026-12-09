"""PUT and DELETE /keys/{route}: paste a model key, checked with its provider before it is kept, or
remove it. A key is never in a log line, an error detail or a response beyond its last four."""

from fastapi import APIRouter, HTTPException

from doculib import keys
from doculib.config import ROUTE_NAMES, Route
from doculib.web.deps import CipherDep, DbDep, HttpDep, Viewer
from doculib.web.schemas import KeyIn, KeyRemoved, KeyShown

router = APIRouter()


@router.put("/keys/{route}", response_model=KeyShown)
def put_key(
    route: Route, body: KeyIn, viewer: Viewer, db: DbDep, f: CipherDep, http: HttpDep
) -> dict[str, str]:
    """Keep the viewer's key for this route, if its provider accepts it."""
    key = body.key.strip()
    # whitespace inside, or anything but printable ASCII, is never a key (and would break the check)
    ok = (
        8 <= len(key) <= 500
        and key.isascii()
        and key.isprintable()
        and not any(c.isspace() for c in key)
    )
    if not ok or not keys.accepted(http, route, key):
        raise HTTPException(
            422, f"{ROUTE_NAMES[route]} did not accept this key, so check it and try again"
        )
    return {"route": route, "shown": keys.save(db, f, viewer, route, key)}


@router.delete("/keys/{route}", response_model=KeyRemoved)
def delete_key(route: Route, viewer: Viewer, db: DbDep) -> dict[str, object]:
    return {"route": route, "removed": keys.remove(db, viewer, route)}
