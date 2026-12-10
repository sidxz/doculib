"""The one guarded way from search hits to candidate passages, shared by /search and the judge."""

import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doculib.db import Db, uploads_of
from doculib.folders import paper_dir, read_lines, read_meta
from doculib.rank import design_from_types

Search = Callable[
    [str, str, int, str | None], list[dict[str, Any]]
]  # (query, edition, limit, viewer)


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
    paper: dict[str, Any]


def paper_dict(doc: dict[str, Any], meta: dict[str, Any] | None) -> dict[str, Any]:
    """A paper's public fields, from its record and its paper_meta (None when it has none)."""
    pubmed = design_from_types(doc["pub_types"])
    jev = (meta or {}).get("design")
    return {
        "id": doc["id"],
        "title": doc["title"],
        "journal": doc["journal"],
        "year": doc["year"],
        "date": doc["date"],
        "doi": doc["doi"],
        "pmid": doc["pmid"],
        "pmcid": doc["pmcid"],
        "license_code": doc["license_code"],
        "has_fulltext": bool(doc["has_fulltext"]),
        "is_retracted": bool(doc["is_retracted"]),
        "pub_types": doc["pub_types"],
        "source": doc["source"],
        "design": pubmed or jev,
        "design_source": "pubmed" if pubmed else "jev" if jev else None,
        "citations": (meta or {}).get("citations"),
    }


def _visible(db: Db, pids: list[str], viewer: str | None) -> dict[str, dict[str, Any]]:
    """The records of the papers in `pids` that `viewer` may see: a corpus paper always, an
    upload only when `viewer` is one of its owners. With no viewer, the corpus only."""
    ups = [p for p in pids if p.startswith("UP")]
    docs = list(db.papers.find({"_id": {"$in": [p for p in pids if not p.startswith("UP")]}}))
    if viewer is not None and ups:
        docs += db.uploads.find({"_id": {"$in": ups}, "owners": viewer})
    return {d["_id"]: d for d in docs}


def visible(db: Db, pid: str, viewer: str | None) -> dict[str, Any] | None:
    """Paper `pid`'s record if `viewer` may see it, else None: the one rule every route that
    reads a paper follows."""
    return _visible(db, [pid], viewer).get(pid)


def candidates(
    hits: list[dict[str, Any]], edition: str, db: Db, root: Path, viewer: str | None = None
) -> list[Candidate]:
    """Hits on papers `viewer` may see, the database backs, in the edition, whose folder is
    still there and whose text still matches its sha; in hit order. What the index says about
    owners is never trusted."""
    pids = list({h["passage_id"].partition(":")[0] for h in hits})  # <paper id>:<first>-<last>
    docs = list(_visible(db, pids, viewer).values())
    pmids = list({d["pmid"] for d in docs})
    meta = {m["_id"]: m for m in db.paper_meta.find({"_id": {"$in": pmids}})}
    passages = {p["id"]: (p, d) for d in docs for p in d["passages"]}
    out = []
    for h in hits:
        found = passages.get(h["passage_id"])
        if found is None or edition not in found[1]["editions"]:
            continue  # the vector index is ahead of or behind the database: never serve it
        p, d = found
        try:
            lines = read_lines(h["paper_id"], h["first"], h["last"], root)
        except FileNotFoundError:
            continue  # an upload removed since the search
        sha = hashlib.sha1("\n".join(lines).encode(), usedforsecurity=False).hexdigest()[
            :16
        ]  # passages.py's formula
        if sha != p["sha"]:
            continue  # the text on disk is not the text the database recorded
        out.append(
            Candidate(
                h["passage_id"],
                h["paper_id"],
                h["first"],
                h["last"],
                h["section"],
                h["kind"],
                h["score"],
                sha,
                lines,
                paper_dict(d, meta.get(d["pmid"])),
            )
        )
    return out


_real: dict[str, Any] = {}
_lock = threading.Lock()
Indexer = Callable[[Db, str, Path], int]  # (db, paper id, root) -> points written


def _load(qdrant_url: str, qdrant_key: str | None) -> dict[str, Any]:
    """The models and the Qdrant client, loaded once and shared by search and indexing (the
    first caller's Qdrant is the process's)."""
    with _lock:
        if "client" not in _real:
            from qdrant_client import QdrantClient

            from doculib.index import load_models

            _real["dense"], _real["sparse"] = load_models()
            # a cold index on network storage can take 45 s to answer; the default is 5 s
            _real["client"] = QdrantClient(qdrant_url, api_key=qdrant_key, timeout=60)
    return _real


def real_search(db: Db, *, qdrant_url: str, qdrant_key: str | None) -> Search:
    """Plan 1's hybrid search, over the corpus and the viewer's own uploads; the abstract of a
    paper the viewer has a copy of is left out."""
    from doculib.index import search

    r = _load(qdrant_url, qdrant_key)

    def run(q: str, edition: str, limit: int, viewer: str | None) -> list[dict[str, Any]]:
        hidden = [] if viewer is None else [f"PMID{u['pmid']}" for u in uploads_of(db, viewer)]
        return search(r["client"], r["dense"], r["sparse"], q, edition, limit, viewer, hidden)

    return run


def real_indexer(*, qdrant_url: str, qdrant_key: str | None) -> Indexer:
    """Index one paper's passages, then drop its points the database no longer holds; an
    upload's points then get the owners both its record and its meta.json name. The record
    grants (it is what the guard reads) and an owner change writes meta.json first, so a point
    never carries an owner the record does not have, and a leaving owner is off the points
    before the record lets them go."""
    from doculib.index import index_passages, prune, set_owners

    r = _load(qdrant_url, qdrant_key)

    def index_one(db: Db, pid: str, root: Path) -> int:
        n = index_passages(r["client"], db, r["dense"], r["sparse"], root, paper_id=pid)
        prune(r["client"], db, paper_id=pid)
        if (
            pid.startswith("UP")
            and (u := db.uploads.find_one({"_id": pid}, {"owners": 1}))
            and (paper_dir(pid, root) / "meta.json").exists()
        ):
            mirrored = set(read_meta(pid, root)["owners"])
            set_owners(r["client"], pid, [o for o in u["owners"] if o in mirrored])
        return n

    return index_one
