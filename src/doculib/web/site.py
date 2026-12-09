"""What this site is: who may sign in with ORCID, whether it takes uploads, and the page's footer
links and analytics. There is one site: sign-in and a list of iDs are required to start it."""

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import SecretStr

from doculib.settings import Settings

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
    add_paper: bool = True
    signin: SignIn | None = None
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
        signin = _signin(s)
        collaborators = _collaborators(s)
        if not collaborators:
            raise ValueError(
                "DOCULIB_COLLABORATORS must name at least one ORCID iD that may sign in"
            )
        return cls(
            add_paper=_flag(s, "DOCULIB_ADD_PAPER"),
            signin=signin,
            collaborators=collaborators,
            footer_links=_footer_links(s),
            analytics=_analytics(s),
        )


def _get(s: Settings, name: str) -> str:
    """The setting `name` (DOCULIB_ADD_PAPER is s.add_paper), stripped; empty when unset."""
    v = getattr(s, name.removeprefix("DOCULIB_").lower())
    return (v.get_secret_value() if isinstance(v, SecretStr) else v).strip()


def _flag(s: Settings, name: str) -> bool:
    value = _get(s, name) or "on"
    if value not in ("on", "off"):
        raise ValueError(f"{name} must be on or off, not {value!r}")
    return value == "on"


def _signin(s: Settings) -> SignIn:
    values = {name: _get(s, name) for name in _SIGNIN}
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
