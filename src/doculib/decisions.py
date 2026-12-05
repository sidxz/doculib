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
    con.execute("""CREATE TABLE IF NOT EXISTS calls (
  stage TEXT, model TEXT, prompt_sha TEXT, claim_sha TEXT, passage_id TEXT, passage_sha TEXT,
  served_by TEXT, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL, latency_s REAL,
  outcome TEXT NOT NULL, created_at TEXT NOT NULL)""")
    con.execute("CREATE INDEX IF NOT EXISTS calls_ask"
                " ON calls (stage, model, claim_sha, created_at)")
    con.commit()
    return con


def get(con: sqlite3.Connection, key: Key) -> dict | None:
    r = con.execute(f"SELECT response, latency_s, cost_usd, created_at FROM decisions WHERE {_WHERE}",
                    astuple(key)).fetchone()
    if r is None:
        return None
    return {"response": json.loads(r[0]), "latency_s": r[1], "cost_usd": r[2], "created_at": r[3]}


def put_many(con: sqlite3.Connection, rows: list[tuple[Key, dict, float | None, float | None]],
             replace: bool = False) -> int:
    """Store answers; the first answer to a key stands, except that an answer replaces a refusal,
    and with `replace` (a fresh ask) an answer replaces any stored one. A refusal replaces
    nothing."""
    now = datetime.now(UTC).isoformat()
    before = con.total_changes
    with con:
        con.executemany(
            f"INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT ({_COLS})"
            " DO UPDATE SET response = excluded.response, latency_s = excluded.latency_s,"
            " cost_usd = excluded.cost_usd, created_at = excluded.created_at"
            " WHERE json_extract(excluded.response, '$.refused') IS NULL"
            + ("" if replace else " AND json_extract(decisions.response, '$.refused') IS NOT NULL"),
            [(*astuple(k), json.dumps(resp), lat, cost, now) for k, resp, lat, cost in rows])
    return con.total_changes - before


def put(con: sqlite3.Connection, key: Key, response: dict, latency_s: float | None,
        cost_usd: float | None, replace: bool = False) -> None:
    put_many(con, [(key, response, latency_s, cost_usd)], replace)


def record(con: sqlite3.Connection,
           rows: list[tuple[Key, dict | None, float, float | None, str]]) -> None:
    """One `calls` row per paid call (key, info, cost, latency, outcome), whatever the outcome:
    answer, refused, cut_off, malformed or error. Not committed here: call it inside the caller's
    `with con:` and before any put_many there, whose commit then stores the call and its decision
    together or neither."""
    now = datetime.now(UTC).isoformat()
    con.executemany(
        "INSERT INTO calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(*astuple(k), *map((info or {}).get, ("served_by", "input_tokens", "output_tokens")),
          usd, lat, outcome, now) for k, info, usd, lat, outcome in rows])


def costs(con: sqlite3.Connection, keys: list[Key], since: str) -> dict:
    """What this ask paid: every call recorded for `keys` at or after `since`, answered or not,
    in all and by the model that served it (a fallback included); and what the stored answers
    for `keys` cost in all. `model` is the model asked, None when there are no keys; `cached_at`
    the oldest and newest date of the answers taken from the cache, None when none was."""
    # ponytail: a time window, so two simultaneous asks of one claim both count its spend; meter
    # each ask's own calls if the figure is ever billed to someone. An ask repeated while an
    # abandoned one is still finishing pays again for the verdicts in flight (at most
    # CLAUDE_WORKERS of them), and the first stored answer stands; a registry of in-flight
    # verdict keys that a second ask waits on is the upgrade.
    served: dict[str, list] = {}  # served model -> [usd, calls]
    for k in keys:
        for model, usd, n in con.execute(
                f"SELECT served_by, total(cost_usd), count(*) FROM calls WHERE {_WHERE}"
                " AND created_at >= ? GROUP BY served_by", (*astuple(k), since)):
            s = served.setdefault(model or k.model, [0.0, 0])
            s[0] += usd
            s[1] += n
    rows = [r for k in keys if (r := get(con, k)) is not None]
    old = sorted(r["created_at"] for r in rows if r["created_at"] < since)
    return {"model": keys[0].model if keys else None,
            "usd": round(sum(usd for usd, _ in served.values()), 6),
            "usd_if_uncached": round(sum(r["cost_usd"] or 0 for r in rows), 6),
            "calls": sum(n for _, n in served.values()),
            "cached": len(old), "cached_at": [old[0], old[-1]] if old else None,
            "served": {m: {"usd": round(usd, 6), "calls": n} for m, (usd, n) in served.items()}}
