"""MongoDB: one record per corpus paper and per upload (an index over the folders, which stay
the source of truth), ranking metadata, cached decisions, paid calls and runs (runs.py)."""

import threading
from pathlib import Path
from typing import Any

from pymongo import MongoClient
from pymongo.database import Database

from doculib.config import MONGO_DB, MONGO_URL, PAPERS
from doculib.folders import paper_dir, read_blocks, read_lines, read_meta
from doculib.passages import make_passages

Db = Database[dict[str, Any]]
_DOC = (
    "id",
    "pmid",
    "pmcid",
    "doi",
    "title",
    "journal",
    "year",
    "date",
    "source",
    "has_fulltext",
    "license_code",
    "is_manuscript",
    "is_retracted",
)
_UPLOAD = ("owners", "pdf_shas", "anyway", "content_sha", "added_at", "was_abstract")
_clients: dict[str, MongoClient[dict[str, Any]]] = {}
_ensured: set[tuple[str, str]] = set()
_lock = threading.Lock()


def client(url: str = MONGO_URL) -> MongoClient[dict[str, Any]]:
    """One client per url per process; a server that does not answer fails a query in 3 s."""
    with _lock:
        if url not in _clients:
            _clients[url] = MongoClient(url, serverSelectionTimeoutMS=3000)
        return _clients[url]


def connect(url: str = MONGO_URL, name: str = MONGO_DB) -> Db:
    """The database `name`, its indexes ensured once per process. A server that does not answer
    raises PyMongoError within 3 s: nothing runs without the unique decisions key, on which
    put_many's "the first answer stands" depends."""
    db = client(url)[name]
    if (url, name) not in _ensured:
        db.papers.create_index("pmid")
        db.uploads.create_index("pmid")
        db.uploads.create_index("owners")
        db.decisions.create_index(
            [
                (f, 1)
                for f in ("stage", "model", "prompt_sha", "claim_sha", "passage_id", "passage_sha")
            ],
            unique=True,
        )
        db.calls.create_index([(f, 1) for f in ("stage", "model", "claim_sha", "created_at")])
        db.runs.create_index([("viewer", 1), ("started_at", 1)])  # the allowance's count
        _ensured.add((url, name))
    return db


def record_of(pid: str, root: Path) -> dict[str, Any]:
    """A paper folder as its record: meta.json's fields (an upload's owners among them) and its
    passages' line ranges."""
    m = read_meta(pid, root)
    ps = make_passages(pid, read_blocks(pid, root), read_lines(pid, 1, m["n_lines"], root))
    return {
        "_id": pid,
        **{k: m[k] for k in _DOC},
        "pub_types": m["pub_types"],
        "editions": m["editions"],
        "n_lines": m["n_lines"],
        **{k: m[k] for k in _UPLOAD if pid.startswith("UP")},
        "passages": [
            {
                "id": p.id,
                "first": p.first,
                "last": p.last,
                "section": p.section,
                "kind": p.kind,
                "n_words": p.n_words,
                "sha": p.sha,
            }
            for p in ps
        ],
    }


def put_paper(db: Db, pid: str, root: Path = PAPERS) -> int:
    """Replace one paper's record (in uploads for an upload, else in papers) with its folder's,
    in one write; a paper whose folder is gone loses its record. Returns how many passages it
    now has."""
    coll = db.uploads if pid.startswith("UP") else db.papers
    if not (paper_dir(pid, root) / "meta.json").exists():
        coll.delete_one({"_id": pid})
        return 0
    rec = record_of(pid, root)
    coll.replace_one({"_id": pid}, rec, upsert=True)
    return len(rec["passages"])


def rebuild(db: Db, root: Path = PAPERS, batch: int = 1000) -> tuple[int, int]:
    """Every complete folder under `root` into papers_next, then renamed over papers, so papers
    is never half written. A papers_next left by a crashed rebuild is dropped first. No other
    collection is touched."""
    db.drop_collection("papers_next")
    nxt = db.create_collection("papers_next")
    nxt.create_index("pmid")
    n_docs = n_passages = 0
    recs = []
    for d in sorted(root.iterdir()) if root.exists() else []:
        if not (d / "meta.json").exists():
            continue  # incomplete folder
        recs.append(record_of(d.name, root))
        n_docs, n_passages = n_docs + 1, n_passages + len(recs[-1]["passages"])
        if len(recs) == batch:
            nxt.insert_many(recs)
            recs = []
    if recs:
        nxt.insert_many(recs)
    nxt.rename("papers", dropTarget=True)
    return n_docs, n_passages


def corpus_by_pmid(db: Db, pmid: int) -> dict[str, Any] | None:
    """The corpus paper with PMID `pmid`, without its passages."""
    return db.papers.find_one({"pmid": pmid}, {"passages": 0})


def uploads_of(db: Db, viewer: str) -> list[dict[str, Any]]:
    """The uploads `viewer` owns, without their passages."""
    return list(db.uploads.find({"owners": viewer}, {"passages": 0}))


def copy_for(db: Db, pmid: int, viewer: str) -> dict[str, Any] | None:
    """`viewer`'s upload of PMID `pmid`, without its passages."""
    return db.uploads.find_one({"pmid": pmid, "owners": viewer}, {"passages": 0})
