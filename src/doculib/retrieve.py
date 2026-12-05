"""The one guarded way from search hits to candidate passages, shared by /search and the judge."""

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from doculib.config import DB, PAPERS, QDRANT_URL
from doculib.db import connect
from doculib.folders import read_lines
from doculib.rank import design_from_types

Search = Callable[[str, str, int], list[dict]]


@dataclass(frozen=True)
class Candidate:
    passage_id: str
    paper_id: str
    first: int
    last: int
    section: str
    kind: str
    score: float
    sha: str
    lines: list[str]
    paper: dict


PAPER_FROM = "documents d LEFT JOIN paper_meta m ON m.pmid = d.pmid"
PAPER_COLS = "d.*, m.design AS jev_design, m.citations AS citations"


def paper_dict(r: sqlite3.Row) -> dict:
    """A paper's public fields, from a row selected as PAPER_COLS FROM PAPER_FROM."""
    pub_types = json.loads(r["pub_types"])
    pubmed = design_from_types(pub_types)
    return {"id": r["id"], "title": r["title"], "journal": r["journal"], "year": r["year"],
            "date": r["date"], "doi": r["doi"], "pmid": r["pmid"], "pmcid": r["pmcid"],
            "license_code": r["license_code"], "has_fulltext": bool(r["has_fulltext"]),
            "is_retracted": bool(r["is_retracted"]), "pub_types": pub_types,
            "source": r["source"], "design": pubmed or r["jev_design"],
            "design_source": "pubmed" if pubmed else "jev" if r["jev_design"] else None,
            "citations": r["citations"]}


def candidates(hits: list[dict], edition: str, db_path: Path = DB,
               root: Path = PAPERS) -> list[Candidate]:
    """Hits SQLite backs, in the edition, whose text still matches its sha; in hit order."""
    ids = list({h["passage_id"] for h in hits})
    con = connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = {r["pid"]: r for r in con.execute(
            f"SELECT p.id AS pid, p.sha AS psha, {PAPER_COLS} FROM {PAPER_FROM}"
            " JOIN passages p ON p.paper_id = d.id"
            f" WHERE p.id IN ({','.join('?' * len(ids))})", ids)}
    finally:
        con.close()
    out = []
    for h in hits:
        r = rows.get(h["passage_id"])
        if r is None or edition not in json.loads(r["editions"]):
            continue  # the vector index is ahead of or behind SQLite: never serve it
        lines = read_lines(h["paper_id"], h["first"], h["last"], root)
        sha = hashlib.sha1("\n".join(lines).encode()).hexdigest()[:16]  # passages.py's formula
        if sha != r["psha"]:
            continue  # the text on disk is not the text SQLite recorded
        out.append(Candidate(h["passage_id"], h["paper_id"], h["first"], h["last"], h["section"],
                             h["kind"], h["score"], sha, lines, paper_dict(r)))
    return out


_real: dict = {}
_lock = threading.Lock()
Indexer = Callable[[sqlite3.Connection, str, Path], int]  # (con, paper id, root) -> points written


def _load() -> dict:
    """The models and the Qdrant client, loaded once and shared by search and indexing."""
    with _lock:
        if "client" not in _real:
            from qdrant_client import QdrantClient

            from doculib.index import load_models

            _real["dense"], _real["sparse"] = load_models()
            _real["client"] = QdrantClient(QDRANT_URL)
    return _real


def real_search() -> Search:
    """Plan 1's hybrid search."""
    from doculib.index import search

    r = _load()
    return lambda q, edition, limit: search(r["client"], r["dense"], r["sparse"], q, edition, limit)


def real_indexer() -> Indexer:
    """Index one paper's passages, then drop its points SQLite no longer holds."""
    from doculib.index import index_passages, prune

    r = _load()

    def index_one(con: sqlite3.Connection, pid: str, root: Path) -> int:
        n = index_passages(r["client"], con, r["dense"], r["sparse"], root, paper_id=pid)
        prune(r["client"], con, paper_id=pid)
        return n

    return index_one
