"""The one-time move from SQLite: the rows into MongoDB, the PDF papers into uploads."""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from conftest import QDRANT, REC, TEST, VERDICT, mongo_db
from qdrant_client import QdrantClient
from test_api_inbox import PDF, web
from test_index import dense, sparse

from doculib.db import rebuild, record_of
from doculib.folders import _layout, _record_meta, _with_front, _write, build_paper, read_meta
from doculib.inbox import Unreadable, add_pdf
from doculib.index import ensure_collection, index_passages, set_owners
from doculib.jats import Block
from doculib.reread import read_paper
from doculib.retrieve import real_indexer, real_search
from doculib.tools import migrate

# today's tables, as main (7666abf) creates them in src/doculib/db.py and decisions.py
SCHEMA = [
    """CREATE TABLE documents (
  id TEXT PRIMARY KEY, pmid INTEGER, pmcid TEXT, doi TEXT, title TEXT, journal TEXT,
  year INTEGER, date TEXT, source TEXT, has_fulltext INTEGER, license_code TEXT,
  is_manuscript INTEGER, is_retracted INTEGER, pub_types TEXT, editions TEXT, n_lines INTEGER)""",
    """CREATE TABLE passages (
  id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, first_line INTEGER, last_line INTEGER,
  section TEXT, kind TEXT, n_words INTEGER, sha TEXT)""",
    "CREATE INDEX passages_paper ON passages(paper_id)",
    (
        "CREATE TABLE IF NOT EXISTS paper_meta"
        " (pmid INTEGER PRIMARY KEY, design TEXT, design_p REAL, citations INTEGER)"
    ),
    """CREATE TABLE IF NOT EXISTS decisions (
  stage TEXT, model TEXT, prompt_sha TEXT, claim_sha TEXT, passage_id TEXT, passage_sha TEXT,
  response TEXT NOT NULL, latency_s REAL, cost_usd REAL, created_at TEXT NOT NULL,
  PRIMARY KEY (stage, model, prompt_sha, claim_sha, passage_id, passage_sha))""",
    """CREATE TABLE IF NOT EXISTS calls (
  stage TEXT, model TEXT, prompt_sha TEXT, claim_sha TEXT, passage_id TEXT, passage_sha TEXT,
  served_by TEXT, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, latency_s REAL,
  outcome TEXT NOT NULL, created_at TEXT NOT NULL)""",
    "CREATE INDEX IF NOT EXISTS calls_ask ON calls (stage, model, claim_sha, created_at)",
]
DOC = (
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
ADDED = "2026-11-02T10:00:00+00:00"


def pdf_paper(papers, rec, was_abstract):
    """PMID<n> as main's inbox wrote a paper read from a PDF: a corpus folder, source pdf."""
    blocks = [Block("para", ("Results",), "Cells grew slowly in the medium. They died.")]
    _write(
        {
            "id": f"PMID{rec['pmid']}",
            **_record_meta(rec),
            "source": "pdf",
            "has_fulltext": True,
            "license_code": None,
            "is_manuscript": False,
            "is_retracted": False,
            "version": None,
            "editions": ["personal"],
            "pdf_sha256": "a" * 64,
            "added_at": ADDED,
            "was_abstract": was_abstract,
        },
        *_layout(_with_front(rec, blocks)),
        papers,
    )


@pytest.fixture
def old(tmp_path):
    """The live layout in small: PMID222 an abstract; PMID111 an abstract, then added from a
    PDF; PMID444 new, added from a PDF; in the inbox their PDFs and records and those of 555, an
    add since removed. SQLite holds three decisions (one that holds for the copy, a refusal made
    on other text at the same lines, one on no passage), two calls and one paper_meta row."""
    data = tmp_path / "data"
    papers, inbox = data / "papers", data / "inbox"
    build_paper(REC | {"pmid": 222}, None, None, papers)
    pdf_paper(papers, REC, was_abstract=True)
    pdf_paper(papers, REC | {"pmid": 444}, was_abstract=False)
    inbox.mkdir(parents=True)
    for n in (111, 444, 555):
        (inbox / f"{n}.pdf").write_bytes(PDF)
        (inbox / f"{n}.json").write_text(json.dumps(REC | {"pmid": n}))
    body = next(p for p in record_of("PMID111", papers)["passages"] if p["kind"] == "body")
    path = tmp_path / "corpus.sqlite"
    con = sqlite3.connect(path)
    for s in SCHEMA:
        con.execute(s)
    for pid in ("PMID111", "PMID222", "PMID444"):
        m = read_meta(pid, papers)
        con.execute(
            f"INSERT INTO documents VALUES ({','.join('?' * 16)})",  # noqa: S608 - placeholders only
            [m[k] for k in DOC]
            + [json.dumps(m["pub_types"]), json.dumps(m["editions"]), m["n_lines"]],
        )
    con.executemany(
        "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (
                "claim",
                "claude-opus-5-5",
                "p1",
                "c1",
                "",
                "",
                json.dumps({"text": "Is it?"}),
                1.5,
                0.02,
                ADDED,
            ),
            (
                "claude",
                "claude-opus-5-5",
                "p2",
                "c1",
                body["id"],
                body["sha"],
                json.dumps({"verdict": VERDICT}),
                2.0,
                0.01,
                ADDED,
            ),
            (
                "claude",
                "gpt-6-luna",
                "p2",
                "c1",
                body["id"],
                "0" * 16,
                json.dumps({"refused": "bio"}),
                0.5,
                None,
                ADDED,
            ),
        ],
    )
    con.executemany(
        "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                "claude",
                "claude-opus-5-5",
                "p2",
                "c1",
                body["id"],
                body["sha"],
                "claude-opus-5-5",
                100,
                50,
                0.01,
                2.0,
                "answer",
                ADDED,
            ),
            (
                "claude",
                "gpt-6-luna",
                "p2",
                "c1",
                body["id"],
                "0" * 16,
                None,
                None,
                None,
                None,
                0.5,
                "refused",
                ADDED,
            ),
        ],
    )
    con.execute("INSERT INTO paper_meta VALUES (111, 'rct', 0.9, 12)")
    con.commit()
    con.close()
    ro = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    yield SimpleNamespace(
        sqlite=path,
        con=ro,
        data=data,
        papers=papers,
        inbox=inbox,
        db=mongo_db(tmp_path),
        body=body,
        lines=(papers / "PMID111" / "content.lines").read_text(),
    )
    ro.close()


def id_map(old) -> dict:
    return json.loads((old.data / "migration" / "id-map.json").read_text())


def test_copy_moves_every_row_and_is_rerunnable(old):
    for _ in range(2):
        assert migrate.copy(old.con, old.db)
        assert [old.db[t].count_documents({}) for t in ("decisions", "calls", "paper_meta")] == [
            3,
            2,
            1,
        ]
    assert old.db.decisions.find_one({"model": "gpt-6-luna"})["response"] == {"refused": "bio"}
    assert sorted(c["_id"] for c in old.db.calls.find()) == ["sqlite-1", "sqlite-2"]
    assert old.db.paper_meta.find_one({"_id": 111}) == {
        "_id": 111,
        "design": "rct",
        "design_p": 0.9,
        "citations": 12,
    }
    old.db.calls.update_one({"_id": "sqlite-1"}, {"$set": {"cost_usd": 9.0}})
    assert not migrate.copy(old.con, old.db)  # a row that differs is found, and not overwritten


def test_uploads_step_moves_the_pdf_paper(old):
    assert migrate.uploads(old.con, old.db, "local", old.data)
    uid = id_map(old)["PMID111"]
    m = read_meta(uid, old.papers)
    assert uid.startswith("UP111-") and uid == f"UP111-{m['content_sha'][:12]}"
    assert (m["owners"], m["added_at"], m["was_abstract"], m["source"]) == (
        ["local"],
        ADDED,
        True,
        "pdf",
    )
    assert (old.data / "uploads" / uid / "content.lines").read_text() == old.lines
    assert read_meta("PMID111", old.papers)["source"] == "pubmed"  # the abstract again
    assert (old.inbox / "local" / "111.pdf").read_bytes() == PDF
    assert (old.inbox / "local" / "111.json").exists()
    # the verdict on the same lines with the same text is carried; the other one is not
    rng = old.body["id"].partition(":")[2]
    carried = list(old.db.decisions.find({}, {"_id": 0}))
    assert [(d["passage_id"], d["model"], d["response"]) for d in carried] == [
        (f"{uid}:{rng}", "claude-opus-5-5", {"verdict": VERDICT})
    ]


def test_a_reread_is_carried_only_when_the_whole_paper_is_the_same(old):
    """A re-read is keyed on its whole paper's sha, not its passage's: carried when the copy's
    text is the paper it read, and counted so by check."""
    paper = read_paper("PMID111", old.papers).sha
    rw = sqlite3.connect(old.sqlite)
    rw.executemany(
        "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)",
        [
            (
                "reread",
                "claude-opus-5-5",
                "p3",
                cs,
                old.body["id"],
                s,
                json.dumps({"verdict": VERDICT}),
                30.0,
                0.5,
                ADDED,
            )
            for cs, s in (("c1", paper), ("c2", "1" * 16))
        ],
    )  # c2: read another text of the paper
    rw.commit()
    rw.close()
    assert migrate.copy(old.con, old.db)
    assert migrate.uploads(old.con, old.db, "local", old.data)
    assert migrate.papers(old.con, old.db, old.data)
    uid = id_map(old)["PMID111"]
    assert [
        (d["passage_id"], d["passage_sha"])
        for d in old.db.decisions.find({"stage": "reread", "passage_id": {"$regex": "^UP"}})
    ] == [(uid + old.body["id"][len("PMID111") :], paper)]
    assert migrate.check(old.con, old.db, "local", old.data, lambda *a: [])


def test_migrated_copies_trust_no_pdf_bytes(old):
    """Ruling 18: the old add kept no record of the ticks it took, so a later adder of the same
    bytes is read and checked as anyone else is; the owner still finds their copy."""
    migrate.uploads(old.con, old.db, "local", old.data)
    migrate.papers(old.con, old.db, old.data)
    uid = id_map(old)["PMID111"]
    m, rec = read_meta(uid, old.papers), old.db.uploads.find_one(uid)
    assert (m["pdf_shas"], m["anyway"], rec["pdf_shas"], rec["anyway"]) == ([], [], [], [])
    assert "pdf_sha256" not in m
    read = []

    def reader(path):
        read.append(path)
        raise Unreadable("stop here")

    kw = {
        "db": old.db,
        "http": web(),
        "indexer": lambda *a: 0,
        "read": reader,
        "root": old.papers,
        "inbox": old.inbox,
    }
    assert add_pdf(111, PDF, viewer="bob", **kw)["outcome"] == "unreadable" and read
    assert add_pdf(111, PDF, viewer="local", **kw) == {
        "outcome": "already_full_text",
        "pmid": 111,
        "id": uid,
        "source": "pdf",
        "removable": True,
    }


def test_every_inbox_file_moves_and_a_new_paper_leaves_the_corpus(old):
    """Ruling 19: every PDF and record in the inbox moves, an undo copy too; a paper that was
    not in the corpus before its PDF gets no corpus folder back."""
    assert not migrate.papers(old.con, old.db, old.data)  # the PDF papers are still in papers/
    assert old.db.papers.count_documents({}) == 0
    migrate.uploads(old.con, old.db, "local", old.data)
    assert sorted(p.name for p in (old.inbox / "local").iterdir()) == [
        f"{n}.{x}" for n in (111, 444, 555) for x in ("json", "pdf")
    ]
    assert [p.name for p in old.inbox.iterdir()] == ["local"]
    uid = id_map(old)["PMID444"]
    assert uid.startswith("UP444-") and read_meta(uid, old.papers)["was_abstract"] is False
    assert not (old.papers / "PMID444").exists()
    assert migrate.papers(old.con, old.db, old.data)
    assert sorted(d["_id"] for d in old.db.papers.find()) == ["PMID111", "PMID222"]
    assert old.db.uploads.find_one(uid)["owners"] == ["local"]


@pytest.mark.parametrize("stop", ["_put_meta", "build_paper"])
def test_uploads_finishes_once_after_a_stop(old, monkeypatch, stop):
    """Stopped while writing the first copy, or after its PDF folder is gone and before its
    abstract is back: running again finishes the job and duplicates nothing."""

    def boom(*a, **kw):
        raise RuntimeError("stopped")

    with monkeypatch.context() as m:
        m.setattr(f"doculib.tools.migrate.{stop}", boom)
        with pytest.raises(RuntimeError):
            migrate.uploads(old.con, old.db, "local", old.data)
    for _ in range(2):
        assert migrate.uploads(old.con, old.db, "local", old.data)
    ids = id_map(old)
    assert sorted(ids) == ["PMID111", "PMID444"]
    assert sorted(p.name for p in (old.data / "uploads").iterdir()) == sorted(ids.values())
    assert read_meta(ids["PMID111"], old.papers)["owners"] == ["local"]
    assert (old.data / "uploads" / ids["PMID111"] / "content.lines").read_text() == old.lines
    assert read_meta("PMID111", old.papers)["source"] == "pubmed"
    assert not (old.papers / "PMID444").exists()
    assert old.db.decisions.count_documents({}) == 1


@pytest.fixture
def qdrant(old, monkeypatch):
    """An in-memory Qdrant indexed from the old layout (the PDF papers' full text in the corpus),
    behind the real indexer and search."""
    rebuild(old.db, old.papers)
    client = QdrantClient(":memory:")
    ensure_collection(client)
    index_passages(client, old.db, dense, sparse, old.papers)
    monkeypatch.setattr(
        "doculib.retrieve._real", {"client": client, "dense": dense, "sparse": sparse}
    )
    return client


def migrate_all(old, client):
    assert migrate.copy(old.con, old.db)
    assert migrate.uploads(old.con, old.db, "local", old.data)
    assert migrate.papers(old.con, old.db, old.data)
    assert migrate.qdrant(old.db, old.data, client, real_indexer(**QDRANT))


def test_every_step_then_check_passes(old, qdrant):
    before = old.sqlite.read_bytes()
    migrate_all(old, qdrant)
    assert migrate.check(old.con, old.db, "local", old.data, real_search(old.db, **QDRANT))
    ids = id_map(old)
    points = {
        p.payload["passage_id"]: p.payload.get("owners")
        for p in qdrant.scroll("passages", limit=1000)[0]
    }
    assert old.body["id"] not in points  # the PDF's text no longer sits under PMID111
    assert "PMID111:2-4" in points and not any(k.startswith("PMID444") for k in points)
    assert {tuple(o) for k, o in points.items() if k.startswith("UP")} == {("local",)}
    assert {k.partition(":")[0] for k in points if k.startswith("UP")} == set(ids.values())
    assert old.sqlite.read_bytes() == before  # SQLite was only read
    set_owners(qdrant, ids["PMID111"], [])  # points that lost their tag: the search check sees it
    assert not migrate.check(old.con, old.db, "local", old.data, real_search(old.db, **QDRANT))


def test_check_fails_on_a_missing_row(old, qdrant, monkeypatch):
    migrate_all(old, qdrant)
    on_old = TEST.model_copy(update={"data": old.data, "mongo_db": old.db.name})
    monkeypatch.setattr("doculib.tools.migrate.get_settings", lambda: on_old)
    argv = ["check", "--sqlite", str(old.sqlite), "--user", "local"]
    migrate.main(argv)
    old.db.decisions.delete_one({"stage": "claim"})
    with pytest.raises(SystemExit) as e:
        migrate.main(argv)
    assert e.value.code == 1
