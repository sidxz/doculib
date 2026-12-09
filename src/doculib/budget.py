"""A person's own budget for the AI calls their keys pay for: when its period starts, what they
spent in it (decisions.record's calls, by payer), and the words that stop them."""

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from doculib.db import Db

RESETS = ("weekly", "monthly", "never")
PERIOD = {"weekly": "week", "monthly": "month", "never": "all"}
WHEN = {
    "weekly": "It resets Monday, or raise it in Settings.",
    "monthly": "It resets on the 1st, or raise it in Settings.",
    "never": "Raise it in Settings.",
}


def period_start(reset: str, tz: str, now: datetime) -> str | None:
    """The instant the period holding `now` began, Monday or the 1st at midnight in `tz`, in UTC
    as decisions.record writes created_at; None when the budget never resets."""
    if reset == "never":
        return None
    zone = ZoneInfo(tz)
    today = now.astimezone(zone).date()
    day = today - timedelta(days=today.weekday()) if reset == "weekly" else today.replace(day=1)
    return datetime(day.year, day.month, day.day, tzinfo=zone).astimezone(UTC).isoformat()


def spent(db: Db, viewer: str, since: str | None) -> float:
    """What the calls `viewer`'s keys paid for cost since `since` (None: ever), failed ones too."""
    match: dict[str, Any] = {"payer": viewer}
    if since:
        match["created_at"] = {"$gte": since}
    rows = list(
        db.calls.aggregate(
            [{"$match": match}, {"$group": {"_id": None, "usd": {"$sum": "$cost_usd"}}}]
        )
    )
    return round(float(rows[0]["usd"]), 6) if rows else 0.0


def status(db: Db, viewer: str, now: datetime | None = None) -> dict[str, Any]:
    """The budget (usd and reset None when there is none) and what was spent in its period."""
    b = db.budgets.find_one({"_id": viewer})
    # ponytail: with no budget there is no saved time zone, so the month is UTC's; save one
    # with the viewer if the month's edge ever matters
    reset, tz = (b["reset"], b["tz"]) if b else ("monthly", "UTC")
    return {
        "usd": b["usd"] if b else None,
        "reset": b["reset"] if b else None,
        "spent": spent(db, viewer, period_start(reset, tz, now or datetime.now(UTC))),
        "period": PERIOD[reset],
    }


def money(usd: float) -> str:
    return f"${usd:.0f}" if usd == int(usd) else f"${usd:.2f}"


def refusal(db: Db, viewer: str, now: datetime | None = None) -> str | None:
    """Why `viewer` may not start paid work: they reached the budget they set; else None."""
    s = status(db, viewer, now)
    if s["usd"] is None or s["spent"] < s["usd"]:
        return None
    kind = "" if s["reset"] == "never" else f" {s['reset']}"
    reached = f"You've reached your {money(s['usd'])}{kind} budget that you have set."
    return f"{reached} {WHEN[s['reset']]}"


def save(db: Db, viewer: str, usd: float | None, reset: str, tz: str) -> None:
    """`viewer`'s budget of `usd` dollars, resetting as `reset` says in time zone `tz`; None
    removes it."""
    if usd is None:
        db.budgets.delete_one({"_id": viewer})
        return
    db.budgets.update_one(
        {"_id": viewer},
        {"$set": {"usd": float(usd), "reset": reset, "tz": tz, "at": datetime.now(UTC)}},
        upsert=True,
    )
