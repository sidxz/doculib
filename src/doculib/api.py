"""GET /search and GET /papers/{id}."""

import json
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query

from doculib.config import DB, PAPERS, QDRANT_URL
from doculib.db import connect
from doculib.folders import read_blocks, read_lines

Edition = Literal["personal", "public"]
_ID = re.compile(r"(PMC|PMID)[0-9]+")


def _paper(r: sqlite3.Row) -> dict:
    return {"id": r["id"], "title": r["title"], "journal": r["journal"], "year": r["year"],
            "date": r["date"], "doi": r["doi"], "pmid": r["pmid"], "pmcid": r["pmcid"],
            "license_code": r["license_code"], "has_fulltext": bool(r["has_fulltext"]),
            "is_retracted": bool(r["is_retracted"]), "pub_types": json.loads(r["pub_types"])}


def create_app(search_fn: Callable[[str, str, int], list[dict]] | None = None,
               db_path: Path = DB, root: Path = PAPERS) -> FastAPI:
    app = FastAPI(title="doculib")
    real: dict = {}
    lock = threading.Lock()

    def searcher() -> Callable[[str, str, int], list[dict]]:
        if search_fn is not None:
            return search_fn
        with lock:  # the models load once, on the first request
            if "fn" not in real:
                from qdrant_client import QdrantClient

                from doculib.index import load_models, search

                dense, sparse = load_models()
                client = QdrantClient(QDRANT_URL)
                real["fn"] = lambda q, edition, limit: search(client, dense, sparse, q, edition, limit)
        return real["fn"]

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
        ids = list({h["passage_id"] for h in hits})
        con = db()
        try:
            rows = {r["pid"]: r for r in con.execute(
                "SELECT p.id AS pid, d.* FROM passages p JOIN documents d ON d.id = p.paper_id"
                f" WHERE p.id IN ({','.join('?' * len(ids))})", ids)}
        finally:
            con.close()
        results = []
        for h in hits:
            r = rows.get(h["passage_id"])
            if r is None or edition not in json.loads(r["editions"]):
                continue  # the vector index is ahead of or behind SQLite: never serve it
            results.append({
                "passage_id": h["passage_id"], "score": h["score"], "section": h["section"],
                "kind": h["kind"], "lines": [h["first"], h["last"]],
                "text": read_lines(h["paper_id"], h["first"], h["last"], root),
                "paper": _paper(r)})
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
            r = con.execute("SELECT * FROM documents WHERE id = ?", (paper_id,)).fetchone()
        finally:
            con.close()
        if r is None or edition not in json.loads(r["editions"]):
            raise HTTPException(404)
        return {"meta": _paper(r), "blocks": read_blocks(paper_id, root),
                "lines": read_lines(paper_id, 1, r["n_lines"], root)}

    return app


app = create_app()
