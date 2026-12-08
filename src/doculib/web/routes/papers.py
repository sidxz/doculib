"""GET /search and /papers/{paper_id}: passages found for a query, and one paper whole. A public
site does not serve them; its page does not use them."""

import re
import time
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query

from doculib.folders import read_blocks, read_lines
from doculib.retrieve import candidates, paper_dict, visible
from doculib.web.answers import Edition
from doculib.web.deps import DbDep, RootDep, SearchDep, Viewer
from doculib.web.errors import INDEX_DOWN, failure
from doculib.web.schemas import PaperText, SearchAnswer

_ID = re.compile(r"(PMC|PMID)[0-9]+|UP[0-9]+-[0-9a-f]{12}")
router = APIRouter()


@router.get("/search", response_model=SearchAnswer, response_model_exclude_unset=True)
def search_endpoint(
    q: Annotated[str, Query(min_length=1)],
    viewer: Viewer,
    db: DbDep,
    root: RootDep,
    search_fn: SearchDep,
    edition: Edition = "personal",
    limit: Annotated[int, Query(ge=1, le=1000)] = 20,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        hits = search_fn(q, edition, limit, viewer)
    except INDEX_DOWN as e:
        raise HTTPException(*failure(e)) from e
    t1 = time.perf_counter()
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
        for c in candidates(hits, edition, db, root, viewer)
    ]
    return {
        "query": q,
        "edition": edition,
        "timing_ms": {
            "search": round((t1 - t0) * 1000),
            "total": round((time.perf_counter() - t0) * 1000),
        },
        "results": results,
    }


@router.get("/papers/{paper_id}", response_model=PaperText, response_model_exclude_unset=True)
def paper_endpoint(
    paper_id: str, viewer: Viewer, db: DbDep, root: RootDep, edition: Edition = "personal"
) -> dict[str, Any]:
    if not _ID.fullmatch(paper_id):
        raise HTTPException(404)
    r = visible(db, paper_id, viewer)  # another user's upload is not found, not forbidden
    if r is None or edition not in r["editions"]:
        raise HTTPException(404)
    return {
        "meta": paper_dict(r, db.paper_meta.find_one({"_id": r["pmid"]})),
        "blocks": read_blocks(paper_id, root),
        "lines": read_lines(paper_id, 1, r["n_lines"], root),
    }
