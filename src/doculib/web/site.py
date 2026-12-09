"""What this site lets a visitor do: which parts of doculib it serves, who may sign in with ORCID,
and how many questions each may ask. Every setting unset is the lab's own site as it always was."""

import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import SecretStr

from doculib.db import Db
from doculib.settings import Settings

DAY = timedelta(hours=24)  # "a day" is the last 24 hours, not a calendar day
ORCID_ID = re.compile(r"[0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X]")
_SIGNIN = (
    "DOCULIB_SECRET",
    "DOCULIB_ORCID_CLIENT_ID",
    "DOCULIB_ORCID_CLIENT_SECRET",
    "DOCULIB_PUBLIC_URL",
)


@dataclass(frozen=True)
class SignIn:
    secret: str
    client_id: str
    client_secret: str
    public_url: str  # no trailing slash
    orcid_base: str = "https://orcid.org"


@dataclass(frozen=True)
class Site:
    settings: bool = True
    add_paper: bool = True
    review: bool = True
    signin: SignIn | None = None
    ask_per_day: int = 5
    collaborator_per_day: int = 50
    open_per_day_total: int = 15
    collaborators: frozenset[str] = frozenset()  # the only iDs that sign in
    footer_links: tuple[dict[str, Any], ...] = ()  # each {"label": str, "url": str}
    analytics: dict[str, Any] | None = (
        None  # Umami's {"src": …, "website_id": …}; None counts no visit
    )

    def approved(self, who: str | None) -> str | None:
        """`who` if that iD may sign in: only the iDs on the list, DOCULIB_COLLABORATORS."""
        return who if who in self.collaborators else None

    @classmethod
    def from_settings(cls, s: Settings) -> "Site":
        """The site the settings describe; a malformed value is a ValueError naming its setting,
        so the server stops at start rather than run a site nobody asked for."""
        site = cls(
            settings=_flag(s, "DOCULIB_SETTINGS"),
            add_paper=_flag(s, "DOCULIB_ADD_PAPER"),
            review=_flag(s, "DOCULIB_REVIEW"),
            signin=_signin(s),
            ask_per_day=_count(s, "DOCULIB_ASK_PER_DAY", cls.ask_per_day),
            collaborator_per_day=_count(
                s, "DOCULIB_COLLABORATOR_PER_DAY", cls.collaborator_per_day
            ),
            open_per_day_total=_count(s, "DOCULIB_OPEN_PER_DAY_TOTAL", cls.open_per_day_total),
            collaborators=_collaborators(s),
            footer_links=_footer_links(s),
            analytics=_analytics(s),
        )
        if site.signin and site.review:  # it reads the browser's text and no allowance counts it
            raise ValueError("DOCULIB_REVIEW must be off when ORCID sign-in is on")
        return site


@dataclass(frozen=True)
class Allowance:
    admitted: bool
    refused_by: Literal["own", "open"] | None
    left: int  # questions this viewer may still ask now; 0 when refused
    retry_after: float  # seconds until the next opens; 0.0 when admitted


def per_day(site: Site, viewer: str) -> int:
    return site.collaborator_per_day if viewer in site.collaborators else site.ask_per_day


def allowance(db: Db, site: Site, viewer: str, now: datetime | None = None) -> Allowance:
    """Whether `viewer` may ask now, counted from the runs started in the last 24 hours: their
    own against per_day and, for anyone not a collaborator, the open group's (every viewer not
    a collaborator) against open_per_day_total. Every run counts, cached or failed."""
    now = now or datetime.now(UTC)
    limits: list[tuple[Literal["own", "open"], dict[str, Any], int]] = [
        ("own", {"viewer": viewer}, per_day(site, viewer))
    ]
    if viewer not in site.collaborators:
        limits.append(
            ("open", {"viewer": {"$nin": sorted(site.collaborators)}}, site.open_per_day_total)
        )
    left: list[int] = []
    refused: list[tuple[Literal["own", "open"], float]] = []
    for name, query, most in limits:
        starts = [
            r["started_at"]
            for r in db.runs.find(
                query | {"started_at": {"$gte": (now - DAY).isoformat()}}, {"started_at": 1}
            ).sort("started_at", 1)
        ]
        left.append(most - len(starts))
        if len(starts) >= most:  # one opens when enough of the oldest leave the window
            opens = datetime.fromisoformat(starts[len(starts) - most]) + DAY
            refused.append((name, (opens - now).total_seconds()))
    if refused:
        return Allowance(False, refused[0][0], 0, max(wait for _, wait in refused))
    return Allowance(True, None, min(left), 0.0)


def wait_text(seconds: float) -> str:
    """ "3 h 5 min", or "5 min" under an hour; minutes rounded up, at least 1."""
    hours, minutes = divmod(max(1, math.ceil(seconds / 60)), 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def _get(s: Settings, name: str) -> str:
    """The setting `name` (DOCULIB_REVIEW is s.review), stripped; empty when unset."""
    field = (
        "settings_panel" if name == "DOCULIB_SETTINGS" else name.removeprefix("DOCULIB_").lower()
    )
    v = getattr(s, field)
    return (v.get_secret_value() if isinstance(v, SecretStr) else v).strip()


def _flag(s: Settings, name: str) -> bool:
    value = _get(s, name) or "on"
    if value not in ("on", "off"):
        raise ValueError(f"{name} must be on or off, not {value!r}")
    return value == "on"


def _count(s: Settings, name: str, default: int) -> int:
    value = _get(s, name)
    if not value:
        return default
    if not (value.isdecimal() and int(value) > 0):
        raise ValueError(f"{name} must be a positive whole number, not {value!r}")
    return int(value)


def _signin(s: Settings) -> SignIn | None:
    values = {name: _get(s, name) for name in _SIGNIN}
    if not any(values.values()):
        return None
    if missing := [name for name, v in values.items() if not v]:
        raise ValueError(
            f"ORCID sign-in needs all of {', '.join(_SIGNIN)}; {', '.join(missing)} not set"
        )
    return SignIn(
        values["DOCULIB_SECRET"],
        values["DOCULIB_ORCID_CLIENT_ID"],
        values["DOCULIB_ORCID_CLIENT_SECRET"],
        values["DOCULIB_PUBLIC_URL"].rstrip("/"),
        orcid_base=(_get(s, "DOCULIB_ORCID_BASE") or SignIn.orcid_base).rstrip("/"),
    )


def _is_orcid(x: str) -> bool:
    """x is an ORCID iD with a check character that matches (ISO 7064 11-2), so one digit
    wrong, and most swaps, are caught."""
    if not ORCID_ID.fullmatch(x):
        return False
    total = 0
    for digit in x[:-1].replace("-", ""):
        total = (total + int(digit)) * 2
    check = (12 - total % 11) % 11
    return x[-1] == ("X" if check == 10 else str(check))


def _collaborators(s: Settings) -> frozenset[str]:
    ids = [x.strip() for x in _get(s, "DOCULIB_COLLABORATORS").split(",") if x.strip()]
    if bad := [x for x in ids if not _is_orcid(x)]:
        raise ValueError(
            f"DOCULIB_COLLABORATORS: {', '.join(bad)} is not an ORCID iD; check "
            "each digit (0000-0000-0000-000X, with a capital X)"
        )
    return frozenset(ids)


def _footer_links(s: Settings) -> tuple[dict[str, Any], ...]:
    raw = _get(s, "DOCULIB_FOOTER_LINKS")
    if not raw:
        return ()
    try:
        links = json.loads(raw)
        ok = isinstance(links, list) and all(
            isinstance(x, dict)
            and set(x) == {"label", "url"}
            and isinstance(x["label"], str)
            and x["label"].strip()
            and isinstance(x["url"], str)
            and x["url"].startswith("https://")
            for x in links
        )
    except json.JSONDecodeError:
        ok = False
    if not ok:
        raise ValueError(
            'DOCULIB_FOOTER_LINKS must be a JSON list of {"label": …, "url": "https://…"}'
        )
    return tuple({"label": x["label"], "url": x["url"]} for x in links)


def _analytics(s: Settings) -> dict[str, Any] | None:
    src, website_id = _get(s, "DOCULIB_UMAMI_SRC"), _get(s, "DOCULIB_UMAMI_WEBSITE_ID")
    if not (src or website_id):
        return None
    if not (src.startswith("https://") and website_id):
        raise ValueError(
            "Umami needs both DOCULIB_UMAMI_SRC (an https:// address) and DOCULIB_UMAMI_WEBSITE_ID"
        )
    return {"src": src, "website_id": website_id}
