"""The decisions table: every judge decision, cached and logged, keyed on everything that shaped it."""

import hashlib
import json
import sqlite3
from dataclasses import astuple, dataclass
from datetime import UTC, datetime
from pathlib import Path

from doculib.config import DB
from doculib.db import connect


@dataclass(frozen=True)
class Key:
    stage: str  # "claim", "jev", "claude" or "summary"
    model: str
    prompt_sha: str
    claim_sha: str
    passage_id: str = ""
    passage_sha: str = ""


_COLS = "stage, model, prompt_sha, claim_sha, passage_id, passage_sha"
_WHERE = " AND ".join(f"{c} = ?" for c in _COLS.split(", "))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def open_decisions(db_path: Path = DB, check_same_thread: bool = True) -> sqlite3.Connection:
    con = connect(db_path, check_same_thread)
    con.execute(f"""CREATE TABLE IF NOT EXISTS decisions (
  stage TEXT, model TEXT, prompt_sha TEXT, claim_sha TEXT, passage_id TEXT, passage_sha TEXT,
  response TEXT NOT NULL, latency_s REAL, cost_usd REAL, created_at TEXT NOT NULL,
  PRIMARY KEY ({_COLS}))""")
    con.commit()
    return con


def get(con: sqlite3.Connection, key: Key) -> dict | None:
    r = con.execute(f"SELECT response, latency_s, cost_usd, created_at FROM decisions WHERE {_WHERE}",
                    astuple(key)).fetchone()
    if r is None:
        return None
    return {"response": json.loads(r[0]), "latency_s": r[1], "cost_usd": r[2], "created_at": r[3]}


def put_many(con: sqlite3.Connection,
             rows: list[tuple[Key, dict, float | None, float | None]]) -> int:
    """Store answers; the first answer to a key stands, except that an answer replaces a refusal."""
    now = datetime.now(UTC).isoformat()
    before = con.total_changes
    with con:
        con.executemany(
            f"INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT ({_COLS})"
            " DO UPDATE SET response = excluded.response, latency_s = excluded.latency_s,"
            " cost_usd = excluded.cost_usd, created_at = excluded.created_at"
            " WHERE json_extract(decisions.response, '$.refused') IS NOT NULL"
            " AND json_extract(excluded.response, '$.refused') IS NULL",
            [(*astuple(k), json.dumps(resp), lat, cost, now) for k, resp, lat, cost in rows])
    return con.total_changes - before


def put(con: sqlite3.Connection, key: Key, response: dict, latency_s: float | None,
        cost_usd: float | None) -> None:
    put_many(con, [(key, response, latency_s, cost_usd)])


def costs(con: sqlite3.Connection, keys: list[Key], since: str) -> dict:
    """What the stored rows for `keys` cost: those stored at or after `since`, and all of them."""
    # ponytail: a time window, so two simultaneous asks of one claim both count its spend, and a
    # failed call that stored nothing is not counted; meter the calls themselves if the figure is
    # ever billed to someone. An ask repeated while an abandoned one is still finishing pays again
    # for the verdicts in flight (at most CLAUDE_WORKERS of them), and that second payment is not
    # recorded, as the first stored answer stands; a registry of in-flight verdict keys that a
    # second ask waits on is the upgrade.
    rows = [r for k in keys if (r := get(con, k)) is not None]
    new = [r for r in rows if r["created_at"] >= since]
    return {"usd": round(sum(r["cost_usd"] or 0 for r in new), 6),
            "usd_if_uncached": round(sum(r["cost_usd"] or 0 for r in rows), 6),
            "calls": len(new), "cached": len(rows) - len(new)}
