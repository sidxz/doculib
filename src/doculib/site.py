"""What this site lets a visitor do: which parts of doculib it serves, who may sign in with ORCID,
and how many questions each may ask. Every setting unset is the lab's own site as it always was."""

import json
import re
from dataclasses import dataclass

from doculib.config import setting

ORCID_ID = re.compile(r"[0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X]")
_SIGNIN = ("DOCULIB_SECRET", "DOCULIB_ORCID_CLIENT_ID", "DOCULIB_ORCID_CLIENT_SECRET",
           "DOCULIB_PUBLIC_URL")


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
    collaborators: frozenset[str] = frozenset()
    footer_links: tuple[dict, ...] = ()  # each {"label": str, "url": str}

    @classmethod
    def from_settings(cls) -> "Site":
        """The site the settings describe; a malformed value is a ValueError naming its setting,
        so the server stops at start rather than run a site nobody asked for."""
        return cls(settings=_flag("DOCULIB_SETTINGS"), add_paper=_flag("DOCULIB_ADD_PAPER"),
                   review=_flag("DOCULIB_REVIEW"), signin=_signin(),
                   ask_per_day=_count("DOCULIB_ASK_PER_DAY", cls.ask_per_day),
                   collaborator_per_day=_count("DOCULIB_COLLABORATOR_PER_DAY",
                                               cls.collaborator_per_day),
                   open_per_day_total=_count("DOCULIB_OPEN_PER_DAY_TOTAL", cls.open_per_day_total),
                   collaborators=_collaborators(), footer_links=_footer_links())


def _get(name: str) -> str:
    """The setting's value, stripped; an empty one is an unset one, as a blank env-file line."""
    return setting(name, "").strip()


def _flag(name: str) -> bool:
    value = _get(name) or "on"
    if value not in ("on", "off"):
        raise ValueError(f"{name} must be on or off, not {value!r}")
    return value == "on"


def _count(name: str, default: int) -> int:
    value = _get(name)
    if not value:
        return default
    if not (value.isdecimal() and int(value) > 0):
        raise ValueError(f"{name} must be a positive whole number, not {value!r}")
    return int(value)


def _signin() -> SignIn | None:
    values = {name: _get(name) for name in _SIGNIN}
    if not any(values.values()):
        return None
    if missing := [name for name, v in values.items() if not v]:
        raise ValueError(f"ORCID sign-in needs all of {', '.join(_SIGNIN)}; "
                         f"{', '.join(missing)} not set")
    return SignIn(values["DOCULIB_SECRET"], values["DOCULIB_ORCID_CLIENT_ID"],
                  values["DOCULIB_ORCID_CLIENT_SECRET"], values["DOCULIB_PUBLIC_URL"].rstrip("/"),
                  orcid_base=(_get("DOCULIB_ORCID_BASE") or SignIn.orcid_base).rstrip("/"))


def _collaborators() -> frozenset[str]:
    ids = [x.strip() for x in _get("DOCULIB_COLLABORATORS").split(",") if x.strip()]
    if bad := [x for x in ids if not ORCID_ID.fullmatch(x)]:
        raise ValueError(f"DOCULIB_COLLABORATORS: {', '.join(bad)} is not an ORCID iD "
                         "(0000-0000-0000-000X, with a capital X)")
    return frozenset(ids)


def _footer_links() -> tuple[dict, ...]:
    raw = _get("DOCULIB_FOOTER_LINKS")
    if not raw:
        return ()
    try:
        links = json.loads(raw)
        ok = isinstance(links, list) and all(
            isinstance(x, dict) and set(x) == {"label", "url"} and isinstance(x["label"], str)
            and x["label"].strip() and isinstance(x["url"], str)
            and x["url"].startswith("https://") for x in links)
    except json.JSONDecodeError:
        ok = False
    if not ok:
        raise ValueError('DOCULIB_FOOTER_LINKS must be a JSON list of {"label": …, "url": '
                         '"https://…"}')
    return tuple({"label": x["label"], "url": x["url"]} for x in links)
