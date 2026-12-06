"""The one guarded way from search hits to candidate passages, shared by /search and the judge."""

import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from doculib.config import PAPERS, QDRANT_URL
from doculib.db import Db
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


def paper_dict(doc: dict, meta: dict | None) -> dict:
    """A paper's public fields, from its record and its paper_meta (None when it has none)."""
    pubmed = design_from_types(doc["pub_types"])
    jev = (meta or {}).get("design")
    return {"id": doc["id"], "title": doc["title"], "journal": doc["journal"], "year": doc["year"],
            "date": doc["date"], "doi": doc["doi"], "pmid": doc["pmid"], "pmcid": doc["pmcid"],
            "license_code": doc["license_code"], "has_fulltext": bool(doc["has_fulltext"]),
            "is_retracted": bool(doc["is_retracted"]), "pub_types": doc["pub_types"],
            "source": doc["source"], "design": pubmed or jev,
            "design_source": "pubmed" if pubmed else "jev" if jev else None,
            "citations": (meta or {}).get("citations")}


def candidates(hits: list[dict], edition: str, db: Db, root: Path = PAPERS) -> list[Candidate]:
    """Hits the database backs, in the edition, whose text still matches its sha; in hit
    order."""
    pids = list({h["passage_id"].partition(":")[0] for h in hits})  # <paper id>:<first>-<last>
    docs = list(db.papers.find({"_id": {"$in": pids}}))
    pmids = list({d["pmid"] for d in docs})
    meta = {m["_id"]: m for m in db.paper_meta.find({"_id": {"$in": pmids}})}
    passages = {p["id"]: (p, d) for d in docs for p in d["passages"]}
    out = []
    for h in hits:
        p, d = passages.get(h["passage_id"], (None, None))
        if p is None or edition not in d["editions"]:
            continue  # the vector index is ahead of or behind the database: never serve it
        lines = read_lines(h["paper_id"], h["first"], h["last"], root)
        sha = hashlib.sha1("\n".join(lines).encode()).hexdigest()[:16]  # passages.py's formula
        if sha != p["sha"]:
            continue  # the text on disk is not the text the database recorded
        out.append(Candidate(h["passage_id"], h["paper_id"], h["first"], h["last"], h["section"],
                             h["kind"], h["score"], sha, lines,
                             paper_dict(d, meta.get(d["pmid"]))))
    return out


_real: dict = {}
_lock = threading.Lock()
Indexer = Callable[[Db, str, Path], int]  # (db, paper id, root) -> points written


def _load() -> dict:
    """The models and the Qdrant client, loaded once and shared by search and indexing."""
    with _lock:
        if "client" not in _real:
            from qdrant_client import QdrantClient

            from doculib.index import load_models

            _real["dense"], _real["sparse"] = load_models()
            _real["client"] = QdrantClient(QDRANT_URL)
    return _real


def real_search(db: Db) -> Search:
    """Plan 1's hybrid search."""
    from doculib.index import search

    r = _load()
    return lambda q, edition, limit: search(r["client"], r["dense"], r["sparse"], q, edition, limit)


def real_indexer() -> Indexer:
    """Index one paper's passages, then drop its points the database no longer holds."""
    from doculib.index import index_passages, prune

    r = _load()

    def index_one(db: Db, pid: str, root: Path) -> int:
        n = index_passages(r["client"], db, r["dense"], r["sparse"], root, paper_id=pid)
        prune(r["client"], db, paper_id=pid)
        return n

    return index_one
