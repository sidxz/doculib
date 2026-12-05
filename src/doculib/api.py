"""GET /search and GET /papers/{id}."""

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query

from doculib.config import DB, PAPERS
from doculib.db import connect
from doculib.folders import read_blocks, read_lines
from doculib.retrieve import PAPER_COLS, PAPER_FROM, Search, candidates, paper_dict, real_search

Edition = Literal["personal", "public"]
_ID = re.compile(r"(PMC|PMID)[0-9]+")


def create_app(search_fn: Search | None = None, db_path: Path = DB, root: Path = PAPERS) -> FastAPI:
    app = FastAPI(title="doculib")

    def searcher() -> Search:
        return search_fn if search_fn is not None else real_search()

    def db() -> sqlite3.Connection:
        con = connect(db_path)  # one per request
        con.row_factory = sqlite3.Row
        return con

    @app.get("/search")
    def search_endpoint(q: Annotated[str, Query(min_length=1)], edition: Edition = "personal",
                        limit: Annotated[int, Query(ge=1, le=1000)] = 20) -> dict:
        t0 = time.perf_counter()
        fn = searcher()
        t1 = time.perf_counter()
        hits = fn(q, edition, limit)
        t2 = time.perf_counter()
        results = [{"passage_id": c.passage_id, "score": c.score, "section": c.section,
                    "kind": c.kind, "lines": [c.first, c.last], "text": c.lines, "paper": c.paper}
                   for c in candidates(hits, edition, db_path, root)]
        return {"query": q, "edition": edition,
                "timing_ms": {"search": round((t2 - t1) * 1000),
                              "total": round((time.perf_counter() - t0) * 1000)},
                "results": results}

    @app.get("/papers/{paper_id}")
    def paper_endpoint(paper_id: str, edition: Edition = "personal") -> dict:
        if not _ID.fullmatch(paper_id):
            raise HTTPException(404)
        con = db()
        try:
            r = con.execute(f"SELECT {PAPER_COLS} FROM {PAPER_FROM} WHERE d.id = ?",
                            (paper_id,)).fetchone()
        finally:
            con.close()
        if r is None or edition not in json.loads(r["editions"]):
            raise HTTPException(404)
        return {"meta": paper_dict(r), "blocks": read_blocks(paper_id, root),
                "lines": read_lines(paper_id, 1, r["n_lines"], root)}

    return app


app = create_app()
