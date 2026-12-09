"""Every model decision, cached, and every paid call, recorded; keyed on everything that shaped
it."""

import hashlib
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from pymongo.errors import DuplicateKeyError

from doculib.db import Db


@dataclass(frozen=True)
class Key:
    stage: str  # "claim", "jev", "claude" or "summary"
    model: str
    prompt_sha: str
    claim_sha: str
    passage_id: str = ""
    passage_sha: str = ""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def get(db: Db, key: Key) -> dict[str, Any] | None:
    r = db.decisions.find_one(asdict(key))
    return (
        None
        if r is None
        else {k: r[k] for k in ("response", "latency_s", "cost_usd", "created_at")}
    )


def put_many(
    db: Db,
    rows: list[tuple[Key, dict[str, Any], float | None, float | None]],
    replace: bool = False,
) -> int:
    """Store answers; the first answer to a key stands, except that an answer replaces a refusal,
    and with `replace` (a fresh ask) an answer replaces any stored one. A refusal replaces
    nothing. Returns how many records it changed."""
    now = datetime.now(UTC).isoformat()
    changed = 0
    for k, resp, lat, cost in rows:
        fields = {"response": resp, "latency_s": lat, "cost_usd": cost, "created_at": now}
        try:
            db.decisions.insert_one(asdict(k) | fields)
            changed += 1
        except DuplicateKeyError:
            if "refused" in resp:
                continue
            where = asdict(k) | ({} if replace else {"response.refused": {"$exists": True}})
            changed += db.decisions.update_one(where, {"$set": fields}).modified_count
    return changed


def put(
    db: Db,
    key: Key,
    response: dict[str, Any],
    latency_s: float | None,
    cost_usd: float | None,
    replace: bool = False,
) -> None:
    put_many(db, [(key, response, latency_s, cost_usd)], replace)


def record(
    db: Db, rows: list[tuple[Key, dict[str, Any] | None, float | None, float | None, str]]
) -> None:
    """One `calls` record per paid call (key, info, cost, latency, outcome), whatever the
    outcome: answer, refused, cut_off, malformed or error; a cost the service did not give is
    None. Call it before put_many: a crash
    between the two leaves a recorded call and no answer, which is asked again, as a failed call
    is."""
    now = datetime.now(UTC).isoformat()
    if rows:
        db.calls.insert_many(
            [
                asdict(k)
                | {
                    f: (info or {}).get(f)
                    for f in ("served_by", "input_tokens", "output_tokens", "payer")
                }
                | {"cost_usd": usd, "latency_s": lat, "outcome": outcome, "created_at": now}
                for k, info, usd, lat, outcome in rows
            ]
        )


def costs(db: Db, keys: list[Key], since: str) -> dict[str, Any]:
    """What this ask paid: every call recorded for `keys` at or after `since`, answered or not,
    in all and by the model that served it (a fallback included); and what the stored answers
    for `keys` cost in all. `model` is the model asked, None when there are no keys; `cached_at`
    the oldest and newest date of the answers taken from the cache, None when none was."""
    # ponytail: a time window, so two simultaneous asks of one claim both count its spend; meter
    # each ask's own calls if the figure is ever billed to someone. An ask repeated while an
    # abandoned one is still finishing pays again for the verdicts in flight (at most
    # CLAUDE_WORKERS of them), and the first stored answer stands; a registry of in-flight
    # verdict keys that a second ask waits on is the upgrade.
    served: dict[str, list[Any]] = {}  # served model -> [usd, calls]
    for k in keys:
        calls = db.calls.find(
            asdict(k) | {"created_at": {"$gte": since}}, {"served_by": 1, "cost_usd": 1}
        )
        by = sorted(calls, key=lambda c: (c.get("served_by") is not None, c.get("served_by") or ""))
        for c in by:  # in a fixed order: unnamed first, then by name
            s = served.setdefault(c.get("served_by") or k.model, [0.0, 0])
            s[0] += c.get("cost_usd") or 0.0
            s[1] += 1
    rows = [r for k in keys if (r := get(db, k)) is not None]
    old = sorted(r["created_at"] for r in rows if r["created_at"] < since)
    return {
        "model": keys[0].model if keys else None,
        "usd": round(sum(usd for usd, _ in served.values()), 6),
        "usd_if_uncached": round(sum(r["cost_usd"] or 0 for r in rows), 6),
        "calls": sum(n for _, n in served.values()),
        "cached": len(old),
        "cached_at": [old[0], old[-1]] if old else None,
        "served": {m: {"usd": round(usd, 6), "calls": n} for m, (usd, n) in served.items()},
    }
