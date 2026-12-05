"""SQLite documents and passages, rebuilt from the paper folders."""

import json
import sqlite3
from pathlib import Path

from doculib.config import DB, PAPERS
from doculib.folders import read_blocks, read_lines, read_meta
from doculib.passages import make_passages

_SCHEMA = [
    "DROP TABLE IF EXISTS passages",
    "DROP TABLE IF EXISTS documents",
    """CREATE TABLE documents (
  id TEXT PRIMARY KEY, pmid INTEGER, pmcid TEXT, doi TEXT, title TEXT, journal TEXT,
  year INTEGER, date TEXT, source TEXT, has_fulltext INTEGER, license_code TEXT,
  is_manuscript INTEGER, is_retracted INTEGER, pub_types TEXT, editions TEXT, n_lines INTEGER)""",
    """CREATE TABLE passages (
  id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, first_line INTEGER, last_line INTEGER,
  section TEXT, kind TEXT, n_words INTEGER, sha TEXT)""",
    "CREATE INDEX passages_paper ON passages(paper_id)",
]
_DOC = ("id", "pmid", "pmcid", "doi", "title", "journal", "year", "date", "source",
        "has_fulltext", "license_code", "is_manuscript", "is_retracted")


def connect(db_path: Path = DB, check_same_thread: bool = True) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # a 30 s wait: db.rebuild holds a long write on the same file
    con = sqlite3.connect(db_path, timeout=30, check_same_thread=check_same_thread)
    # WAL, so a long read (an experiment scanning `decisions`) never blocks the server's writes.
    # The mode is stored in the file, so only the first switch does work; if another connection
    # holds the file then, it waits out the timeout and raises, and a later connect switches.
    try:
        con.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:
        pass
    # keyed on PMID: a paper's id changes from PMID... to PMC... when it gains full text
    con.execute("CREATE TABLE IF NOT EXISTS paper_meta"
                " (pmid INTEGER PRIMARY KEY, design TEXT, design_p REAL, citations INTEGER)")
    return con


def _insert(con: sqlite3.Connection, pid: str, root: Path) -> int:
    """One folder's documents row and passages rows; returns how many passages."""
    m = read_meta(pid, root)
    con.execute(f"INSERT INTO documents VALUES ({','.join('?' * 16)})",
                [m[k] for k in _DOC]
                + [json.dumps(m["pub_types"]), json.dumps(m["editions"]), m["n_lines"]])
    ps = make_passages(pid, read_blocks(pid, root), read_lines(pid, 1, m["n_lines"], root))
    con.executemany(
        "INSERT INTO passages VALUES (?,?,?,?,?,?,?,?)",
        [(p.id, p.paper_id, p.first, p.last, p.section, p.kind, p.n_words, p.sha) for p in ps])
    return len(ps)


def put_paper(con: sqlite3.Connection, pid: str, root: Path = PAPERS) -> int:
    """Replace one paper's rows with its folder's, in one transaction; a paper whose folder is
    gone loses its rows. Returns how many passages it now has."""
    with con:
        con.execute("DELETE FROM passages WHERE paper_id = ?", (pid,))
        con.execute("DELETE FROM documents WHERE id = ?", (pid,))
        return _insert(con, pid, root) if (root / pid / "meta.json").exists() else 0


def rebuild(db_path: Path = DB, root: Path = PAPERS) -> tuple[int, int]:
    """Drop and refill documents and passages in one transaction. No other table is touched."""
    con = connect(db_path)
    con.isolation_level = None  # explicit BEGIN, so the DDL is inside the transaction too
    n_docs = n_passages = 0
    try:
        con.execute("BEGIN")
        for stmt in _SCHEMA:
            con.execute(stmt)
        for d in sorted(root.iterdir()) if root.exists() else []:
            if not (d / "meta.json").exists():
                continue  # incomplete folder
            n_docs, n_passages = n_docs + 1, n_passages + _insert(con, d.name, root)
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    return n_docs, n_passages
