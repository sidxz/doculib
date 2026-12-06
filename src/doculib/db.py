"""MongoDB: one record per corpus paper (an index over the folders, which stay the source of
truth), ranking metadata, cached decisions and paid calls."""

import logging
import threading
from pathlib import Path

from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from doculib.config import MONGO_DB, MONGO_URL, PAPERS
from doculib.folders import paper_dir, read_blocks, read_lines, read_meta
from doculib.passages import make_passages

Db = Database
_DOC = ("id", "pmid", "pmcid", "doi", "title", "journal", "year", "date", "source",
        "has_fulltext", "license_code", "is_manuscript", "is_retracted")
_clients: dict[str, MongoClient] = {}
_ensured: set[tuple[str, str]] = set()
_lock = threading.Lock()
log = logging.getLogger(__name__)


def client(url: str = MONGO_URL) -> MongoClient:
    """One client per url per process; a server that does not answer fails a query in 3 s."""
    with _lock:
        if url not in _clients:
            _clients[url] = MongoClient(url, serverSelectionTimeoutMS=3000)
        return _clients[url]


def connect(url: str = MONGO_URL, name: str = MONGO_DB) -> Db:
    """The database `name`, its indexes ensured once. Never fails: a server that does not answer
    fails the first query, and the indexes are tried again on the next connect."""
    db = client(url)[name]
    if (url, name) not in _ensured:
        try:
            db.papers.create_index("pmid")
            db.decisions.create_index([(f, 1) for f in (
                "stage", "model", "prompt_sha", "claim_sha", "passage_id", "passage_sha")],
                unique=True)
            db.calls.create_index([(f, 1) for f in ("stage", "model", "claim_sha", "created_at")])
            _ensured.add((url, name))
        except PyMongoError as e:
            log.warning("the indexes of %s were not ensured: %s", name, e)
    return db


def record_of(pid: str, root: Path) -> dict:
    """A paper folder as its record: meta.json's fields and its passages' line ranges."""
    m = read_meta(pid, root)
    ps = make_passages(pid, read_blocks(pid, root), read_lines(pid, 1, m["n_lines"], root))
    return {"_id": pid, **{k: m[k] for k in _DOC}, "pub_types": m["pub_types"],
            "editions": m["editions"], "n_lines": m["n_lines"],
            "passages": [{"id": p.id, "first": p.first, "last": p.last, "section": p.section,
                          "kind": p.kind, "n_words": p.n_words, "sha": p.sha} for p in ps]}


def put_paper(db: Db, pid: str, root: Path = PAPERS) -> int:
    """Replace one paper's record with its folder's, in one write; a paper whose folder is gone
    loses its record. Returns how many passages it now has."""
    if not (paper_dir(pid, root) / "meta.json").exists():
        db.papers.delete_one({"_id": pid})
        return 0
    rec = record_of(pid, root)
    db.papers.replace_one({"_id": pid}, rec, upsert=True)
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


def find_paper(db: Db, pid: str) -> dict | None:
    return db.papers.find_one({"_id": pid})


def corpus_by_pmid(db: Db, pmid: int) -> dict | None:
    """The corpus paper with PMID `pmid`, without its passages."""
    return db.papers.find_one({"pmid": pmid}, {"passages": 0})
