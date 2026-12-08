"""The one-time move from SQLite (main's corpus.sqlite) to MongoDB and the uploads layout. Every
step can be run again: one stopped partway is finished by the next run, and nothing is written
twice. The SQLite file is only read.

    python -m doculib.tools.migrate STEP --sqlite PATH [--user ID]

STEP, in order: copy, uploads, papers, qdrant, check; or all of them."""

import argparse
import json
import shutil
import sqlite3
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pymongo import ReplaceOne
from pymongo.collection import Collection
from pymongo.errors import BulkWriteError
from qdrant_client import QdrantClient

from doculib.config import check_viewer
from doculib.db import Db, connect, put_paper, rebuild, record_of
from doculib.folders import (
    _content_sha,
    _put_meta,
    build_paper,
    paper_dir,
    read_lines,
    read_meta,
    upload_id,
)
from doculib.index import ensure_collection
from doculib.logs import configure
from doculib.reread import read_paper
from doculib.retrieve import Indexer, Search, real_indexer, real_search, visible
from doculib.settings import get_settings

STEPS = ("copy", "uploads", "papers", "qdrant", "check")
_KEY = ("stage", "model", "prompt_sha", "claim_sha", "passage_id", "passage_sha")
_DECISION = (*_KEY, "response", "latency_s", "cost_usd", "created_at")
_CALL = (
    *_KEY,
    "served_by",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "latency_s",
    "outcome",
    "created_at",
)
_NOT_UP = {"passage_id": {"$not": {"$regex": "^UP"}}}  # SQLite never held an upload's passage
PROBE = "probe"  # a viewer who owns nothing


def _decision(row: tuple[Any, ...]) -> dict[str, Any]:
    return dict(zip(_DECISION, row, strict=True)) | {"response": json.loads(row[6])}


# SQLite table and Mongo collection: (its rows, one row as a record, how to find that record)
Doc = dict[str, Any]
# table -> (its rows' query, a row as a document, the document's unique key)
TABLES: dict[str, tuple[str, Callable[[Any], Doc], Callable[[Doc], Doc]]] = {
    "decisions": (
        f"SELECT {', '.join(_DECISION)} FROM decisions",  # noqa: S608 - the names are this module's constants
        _decision,
        lambda d: {k: d[k] for k in _KEY},
    ),
    "calls": (
        f"SELECT rowid, {', '.join(_CALL)} FROM calls",  # noqa: S608 - the names are this module's constants
        lambda r: {"_id": f"sqlite-{r[0]}", **dict(zip(_CALL, r[1:], strict=True))},
        lambda d: {"_id": d["_id"]},
    ),
    "paper_meta": (
        "SELECT pmid, design, design_p, citations FROM paper_meta",
        lambda r: dict(zip(("_id", "design", "design_p", "citations"), r, strict=True)),
        lambda d: {"_id": d["_id"]},
    ),
}


def _insert_new(coll: Collection[dict[str, Any]], docs: list[dict[str, Any]]) -> None:
    """`docs` inserted, unordered; one already there (by its unique key) is skipped."""
    if not docs:
        return
    try:
        coll.insert_many(docs, ordered=False)
    except BulkWriteError as e:  # rows are never shown: they hold claim and passage text
        other = [x["code"] for x in e.details["writeErrors"] if x["code"] != 11000]
        if other or e.details.get("writeConcernErrors"):
            raise RuntimeError(
                f"{coll.name}: {len(other)} rows not written, error codes {sorted(set(other))}"
            ) from None


def _report(rows: Sequence[tuple[str, object, object]]) -> bool:
    """A table of (what, expected, found); True if every row is as expected."""
    w = max(len(r[0]) for r in rows)
    print(f"{'':<{w}}  {'expected':>10}  {'found':>10}")
    for what, want, got in rows:
        print(f"{what:<{w}}  {want!s:>10}  {got!s:>10}  {'ok' if want == got else 'FAIL'}")
    return all(want == got for _, want, got in rows)


def _counts(con: sqlite3.Connection, db: Db) -> list[tuple[str, int, int]]:
    return [
        (
            name,
            con.execute(f"SELECT count(*) FROM {name}").fetchone()[0],  # noqa: S608 - the names are this module's constants
            db[name].count_documents(_NOT_UP if name == "decisions" else {}),
        )
        for name in TABLES
    ]


def copy(con: sqlite3.Connection, db: Db, sample: int = 500, batch: int = 5000) -> bool:
    """decisions (response as a document), calls (keyed sqlite-<rowid>) and paper_meta (keyed
    by PMID) into MongoDB; a row already there is left as it is. Then the counts, and `sample`
    random rows of each table field by field."""
    for name, (sql, doc, _) in TABLES.items():
        cur = con.execute(sql)
        while rows := cur.fetchmany(batch):
            docs = [doc(r) for r in rows]
            if name == "paper_meta":
                db.paper_meta.bulk_write(
                    [ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs]
                )
            else:
                _insert_new(db[name], docs)
    same = []
    for name, (sql, doc, key) in TABLES.items():
        rows = [doc(r) for r in con.execute(f"{sql} ORDER BY random() LIMIT ?", (sample,))]
        hide = {"_id": 0} if name == "decisions" else None  # Mongo's own id
        same.append(
            (
                f"{name}: random rows equal",
                len(rows),
                sum(db[name].find_one(key(d), hide) == d for d in rows),
            )
        )
    return _report(_counts(con, db) + same)


def _pdf_papers(con: sqlite3.Connection) -> list[tuple[str, int]]:
    return con.execute("SELECT id, pmid FROM documents WHERE source = 'pdf' ORDER BY id").fetchall()


def _is_pdf(pid: str, root: Path) -> bool:
    """Paper `pid`'s corpus folder is still the one read from its PDF."""
    return (paper_dir(pid, root) / "meta.json").exists() and read_meta(pid, root)["source"] == "pdf"


def _carried(con: sqlite3.Connection, old: str, new: str, root: Path) -> list[dict[str, Any]]:
    """The decisions on paper `old`'s passages that hold for copy `new`, under its passage ids:
    those on a passage of the copy, made on the text it holds. claude, jev and gate key a
    decision on its passage's sha (the same lines, the same text); reread on the whole paper's,
    as reread computes it (the whole text the same)."""
    shas = {p["id"]: p["sha"] for p in record_of(new, root)["passages"]}
    paper = read_paper(new, root).sha
    out = []
    for r in con.execute(f"{TABLES['decisions'][0]} WHERE passage_id GLOB ?", (f"{old}:*",)):
        d = _decision(r)
        d["passage_id"] = new + d["passage_id"][len(old) :]
        made_on = paper if d["stage"] == "reread" else shas.get(d["passage_id"])
        if d["passage_id"] in shas and d["passage_sha"] == made_on:
            out.append(d)
    return out


def _move(pid: str, pmid: int, user: str, root: Path, inbox: Path) -> str:
    """PDF paper `pid` as an upload copy owned by `user`, and its corpus folder the abstract
    again (or gone, if it was not in the corpus before its PDF); returns the copy's id. The PDF
    folder goes only once the copy is whole; the abstract's record is read before it goes."""
    old = paper_dir(pid, root)
    if _is_pdf(pid, root):
        m = read_meta(pid, root)
        lines = read_lines(pid, 1, m["n_lines"], root)
        new = upload_id(pmid, lines)
        d = paper_dir(new, root)
        shutil.copytree(old, d, ignore=shutil.ignore_patterns("meta.json*"), dirs_exist_ok=True)
        # Ruling 18: no PDF bytes are trusted unread, as the ticks they passed were never kept
        _put_meta(
            d,
            {k: v for k, v in m.items() if k != "pdf_sha256"}
            | {
                "id": new,
                "owners": [user],
                "pdf_shas": [],
                "anyway": [],
                "content_sha": _content_sha(lines),
            },
        )
    else:  # moved by an earlier run
        copies = [
            d.name
            for d in sorted((root.parent / "uploads").glob(f"UP{pmid}-*"))
            if (d / "meta.json").exists()
        ]
        if len(copies) != 1:
            raise RuntimeError(f"{pid}: no PDF folder in papers/, and {len(copies)} copies")
        new = copies[0]
    was_abstract = read_meta(new, root)["was_abstract"]
    if _is_pdf(pid, root) or not (old / "meta.json").exists():
        rec = (
            json.loads((inbox / f"{pmid}.json").read_text(encoding="utf-8"))
            if was_abstract
            else None
        )
        if old.exists():
            (old / "meta.json").unlink(missing_ok=True)  # incomplete from here, if stopped
            shutil.rmtree(old)
        if rec is not None:
            build_paper(rec, None, None, root)
    return new


def uploads(con: sqlite3.Connection, db: Db, user: str, data: Path) -> bool:
    """Every PDF and record in inbox/ into inbox/<user>/; each paper SQLite says was read from a
    PDF into uploads/<copy id>/, owned by `user`, with the decisions that hold for it; the map
    from old id to copy id in migration/id-map.json."""
    root, inbox = data / "papers", data / "inbox"
    mine = inbox / check_viewer(user)
    mine.mkdir(parents=True, exist_ok=True)
    for f in [*inbox.glob("*.pdf"), *inbox.glob("*.json")]:  # Ruling 19: undo copies too
        if f.is_file():
            f.replace(mine / f.name)
    id_map = {}
    for pid, pmid in _pdf_papers(con):
        id_map[pid] = new = _move(pid, pmid, user, root, mine)
        carried = _carried(con, pid, new, root)
        _insert_new(db.decisions, carried)
        print(f"{pid} -> {new}: {len(carried)} decisions hold for the copy")
    out = data / "migration" / "id-map.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".tmp").write_text(json.dumps(id_map, indent=1))
    out.with_suffix(".tmp").replace(out)
    return True


def papers(con: sqlite3.Connection, db: Db, data: Path) -> bool:
    """papers rebuilt from papers/, then an uploads record for every folder in uploads/. Refused
    while a PDF paper is still in papers/: everyone would see it."""
    root = data / "papers"
    if left := [pid for pid, _ in _pdf_papers(con) if _is_pdf(pid, root)]:
        print(f"{len(left)} PDF papers are still in papers/ ({', '.join(left)}): run uploads")
        return False
    n_docs, n_passages = rebuild(db, root)
    ups = sorted((data / "uploads").iterdir()) if (data / "uploads").exists() else []
    n_up = sum(put_paper(db, d.name, root) for d in ups)
    print(f"papers: {n_docs} ({n_passages} passages); uploads: {len(ups)} ({n_up} passages)")
    return True


def _id_map(data: Path) -> dict[str, str]:
    id_map: dict[str, str] = json.loads((data / "migration" / "id-map.json").read_text())
    return id_map


def qdrant(
    db: Db, data: Path, client: QdrantClient, index_one: Indexer, datatype: str = "float32"
) -> bool:
    """The owners index, then the moved papers' abstracts and copies indexed (their old points
    pruned, the copies' points tagged with their owners); no other point is touched."""
    ensure_collection(client, datatype=datatype)
    for old, new in _id_map(data).items():
        print(
            f"{old}: {index_one(db, old, data / 'papers')} points written; "
            f"{new}: {index_one(db, new, data / 'papers')}"
        )
    return True


def _folders(d: Path) -> int:
    return sum((x / "meta.json").exists() for x in d.iterdir()) if d.exists() else 0


def check(con: sqlite3.Connection, db: Db, user: str, data: Path, search_fn: Search) -> bool:
    """Counts against SQLite and the folders, and each copy seen by `user` and by no one else,
    not even through search; prints a table."""
    root, id_map = data / "papers", _id_map(data)
    rows = [
        *_counts(con, db),
        (
            "decisions carried to copies",
            sum(len(_carried(con, o, n, root)) for o, n in id_map.items()),
            db.decisions.count_documents({"passage_id": {"$regex": "^UP"}}),
        ),
        ("papers = folders", _folders(root), db.papers.count_documents({})),
        ("uploads = folders", _folders(data / "uploads"), db.uploads.count_documents({})),
    ]
    for new in id_map.values():
        rec = db.uploads.find_one({"_id": new}, {"title": 1}) or {}
        hits = search_fn(rec["title"], "personal", 20, PROBE) if rec.get("title") else []
        rows += [
            (f"{new} seen by {user}", True, visible(db, new, user) is not None),
            (f"{new} unseen by {PROBE}", True, visible(db, new, PROBE) is None),
            (
                f"{new} title search by {PROBE}: uploads",
                0,
                sum(h["paper_id"].startswith("UP") for h in hits),
            ),
        ]
    return _report(rows)


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    configure(s.log_level)
    ap = argparse.ArgumentParser(
        prog="python -m doculib.tools.migrate",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("step", choices=(*STEPS, "all"))
    ap.add_argument("--sqlite", type=Path, required=True)
    ap.add_argument("--user", type=check_viewer, default=s.user, help="the uploads' owner")
    a = ap.parse_args(argv)
    if not a.sqlite.is_file():
        ap.error(f"no SQLite file at {a.sqlite}")
    con = sqlite3.connect(f"{a.sqlite.resolve().as_uri()}?mode=ro", uri=True)  # never written
    db = connect(s.mongo, s.mongo_db)
    for step in STEPS if a.step == "all" else (a.step,):
        print(f"== {step}", flush=True)
        if step == "copy":
            ok = copy(con, db)
        elif step == "uploads":
            ok = uploads(con, db, a.user, s.data)
        elif step == "papers":
            ok = papers(con, db, s.data)
        elif step == "qdrant":
            client = QdrantClient(s.qdrant_url, api_key=s.qdrant_api_key, timeout=300)
            indexer = real_indexer(qdrant_url=s.qdrant_url, qdrant_key=s.qdrant_api_key)
            ok = qdrant(db, s.data, client, indexer, s.dense_datatype)
        else:
            search_fn = real_search(db, qdrant_url=s.qdrant_url, qdrant_key=s.qdrant_api_key)
            ok = check(con, db, a.user, s.data, search_fn)
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
