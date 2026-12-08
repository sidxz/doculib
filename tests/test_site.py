import uuid
from datetime import UTC, datetime, timedelta

import pytest
from conftest import mongo_db

from doculib.settings import Settings
from doculib.web.site import SignIn, Site, allowance, per_day, wait_text

SIGNIN = {
    "DOCULIB_SECRET": "s",
    "DOCULIB_ORCID_CLIENT_ID": "id",
    "DOCULIB_ORCID_CLIENT_SECRET": "secret",
    "DOCULIB_PUBLIC_URL": "https://doculib.example/",
}


def setenv(monkeypatch, **values: str) -> None:
    for k, v in values.items():
        monkeypatch.setenv(k, v)


def test_no_settings_is_todays_site():
    assert Site.from_settings(Settings(_env_file=None)) == Site()


def test_each_flag_reads_on_and_off(monkeypatch):
    setenv(monkeypatch, DOCULIB_SETTINGS="off", DOCULIB_ADD_PAPER="off", DOCULIB_REVIEW="off")
    assert Site.from_settings(Settings(_env_file=None)) == Site(
        settings=False, add_paper=False, review=False
    )
    setenv(monkeypatch, DOCULIB_SETTINGS="on", DOCULIB_ADD_PAPER="on", DOCULIB_REVIEW="on")
    assert Site.from_settings(Settings(_env_file=None)) == Site()


def test_a_flag_other_than_on_or_off_stops_the_start(monkeypatch):
    monkeypatch.setenv("DOCULIB_REVIEW", "no")
    with pytest.raises(ValueError, match="DOCULIB_REVIEW"):
        Site.from_settings(Settings(_env_file=None))


def test_signin_is_on_with_all_four_settings(monkeypatch):
    setenv(monkeypatch, **SIGNIN, DOCULIB_REVIEW="off")
    assert Site.from_settings(Settings(_env_file=None)).signin == SignIn(
        "s", "id", "secret", "https://doculib.example"
    )


def test_signin_reads_another_orcid_base(monkeypatch):
    setenv(
        monkeypatch, **SIGNIN, DOCULIB_REVIEW="off", DOCULIB_ORCID_BASE="https://sandbox.orcid.org/"
    )
    assert (
        Site.from_settings(Settings(_env_file=None)).signin.orcid_base
        == "https://sandbox.orcid.org"
    )


def test_signin_with_review_on_stops_the_start(monkeypatch):  # a paid route nobody counts
    setenv(monkeypatch, **SIGNIN)
    with pytest.raises(ValueError, match="DOCULIB_REVIEW"):
        Site.from_settings(Settings(_env_file=None))
    monkeypatch.setenv("DOCULIB_REVIEW", "on")
    with pytest.raises(ValueError, match="DOCULIB_REVIEW"):
        Site.from_settings(Settings(_env_file=None))


def test_signin_with_some_settings_missing_stops_the_start(monkeypatch):
    setenv(monkeypatch, **{k: v for k, v in SIGNIN.items() if k != "DOCULIB_ORCID_CLIENT_SECRET"})
    with pytest.raises(ValueError, match="DOCULIB_ORCID_CLIENT_SECRET"):
        Site.from_settings(Settings(_env_file=None))


def test_collaborators_are_trimmed_orcid_ids(monkeypatch):
    monkeypatch.setenv("DOCULIB_COLLABORATORS", " 0000-0002-1825-0097 , 0000-0001-5109-376X")
    assert Site.from_settings(Settings(_env_file=None)).collaborators == frozenset(
        {"0000-0002-1825-0097", "0000-0001-5109-376X"}
    )
    for typo in ("0000-0002-1825-009x", "0000-0002-1825-0098", "0000-0002-1852-0097"):
        monkeypatch.setenv("DOCULIB_COLLABORATORS", typo)  # its case, a digit, two swapped
        with pytest.raises(ValueError, match="DOCULIB_COLLABORATORS"):
            Site.from_settings(Settings(_env_file=None))


@pytest.mark.parametrize(
    "name", ["DOCULIB_ASK_PER_DAY", "DOCULIB_COLLABORATOR_PER_DAY", "DOCULIB_OPEN_PER_DAY_TOTAL"]
)
@pytest.mark.parametrize("value", ["0", "-1", "five", "1.5"])
def test_allowances_are_positive_whole_numbers(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        Site.from_settings(Settings(_env_file=None))


def test_an_empty_setting_is_an_unset_one(monkeypatch):  # as a blank line in an env file reads
    setenv(
        monkeypatch,
        DOCULIB_ASK_PER_DAY="",
        DOCULIB_REVIEW="",
        DOCULIB_SECRET="",
        DOCULIB_COLLABORATORS="",
        DOCULIB_FOOTER_LINKS="",
        DOCULIB_UMAMI_SRC="",
        DOCULIB_UMAMI_WEBSITE_ID="",
    )
    assert Site.from_settings(Settings(_env_file=None)) == Site()


def test_allowances_are_read(monkeypatch):
    setenv(
        monkeypatch,
        DOCULIB_ASK_PER_DAY="3",
        DOCULIB_COLLABORATOR_PER_DAY="40",
        DOCULIB_OPEN_PER_DAY_TOTAL="9",
    )
    s = Site.from_settings(Settings(_env_file=None))
    assert (s.ask_per_day, s.collaborator_per_day, s.open_per_day_total) == (3, 40, 9)


def test_footer_links_are_a_json_list_of_https_links(monkeypatch):
    monkeypatch.setenv(
        "DOCULIB_FOOTER_LINKS", '[{"label": "Site policies", "url": "https://example.org/p"}]'
    )
    assert Site.from_settings(Settings(_env_file=None)).footer_links == (
        {"label": "Site policies", "url": "https://example.org/p"},
    )
    for bad in (
        "not json",
        '[{"label": "x", "url": "http://example.org"}]',
        '{"label": "x"}',
        '[{"label": "", "url": "https://example.org"}]',
    ):
        monkeypatch.setenv("DOCULIB_FOOTER_LINKS", bad)
        with pytest.raises(ValueError, match="DOCULIB_FOOTER_LINKS"):
            Site.from_settings(Settings(_env_file=None))


def test_umami_needs_an_https_script_and_a_website_id(monkeypatch):
    setenv(
        monkeypatch,
        DOCULIB_UMAMI_SRC="https://stats.example.org/s.js",
        DOCULIB_UMAMI_WEBSITE_ID="site-1",
    )
    assert Site.from_settings(Settings(_env_file=None)).analytics == {
        "src": "https://stats.example.org/s.js",
        "website_id": "site-1",
    }
    for src, website_id in (
        ("https://stats.example.org/s.js", ""),
        ("", "site-1"),
        ("http://stats.example.org/s.js", "site-1"),
    ):
        setenv(monkeypatch, DOCULIB_UMAMI_SRC=src, DOCULIB_UMAMI_WEBSITE_ID=website_id)
        with pytest.raises(ValueError, match="DOCULIB_UMAMI"):
            Site.from_settings(Settings(_env_file=None))


NOW = datetime(2026, 12, 7, 12, tzinfo=UTC)
ME, PAL = "0000-0002-1825-0097", "0000-0001-5109-376X"
ALLOW = Site(collaborators=frozenset({PAL}))


def ran(db, viewer: str, ago: timedelta = timedelta(hours=1), n: int = 1) -> None:
    db.runs.insert_many(
        [
            {"_id": str(uuid.uuid4()), "viewer": viewer, "started_at": (NOW - ago).isoformat()}
            for _ in range(n)
        ]
    )


def stranger(i: int) -> str:
    return f"0000-0000-0000-{i:04d}"


@pytest.fixture
def db(tmp_path):
    return mongo_db(tmp_path)


def test_per_day_is_the_collaborators_or_everyone_elses():
    assert (per_day(ALLOW, PAL), per_day(ALLOW, ME)) == (50, 5)


def test_a_signed_in_visitor_has_5_a_day(db):
    ran(db, ME, ago=timedelta(hours=3))
    ran(db, ME, n=3)
    a = allowance(db, ALLOW, ME, now=NOW)
    assert (a.admitted, a.refused_by, a.left, a.retry_after) == (True, None, 1, 0.0)
    ran(db, ME)
    a = allowance(db, ALLOW, ME, now=NOW)
    assert (a.admitted, a.refused_by, a.left) == (False, "own", 0)
    assert a.retry_after == pytest.approx(21 * 3600, abs=1)  # the oldest, 3 h ago, + 24 h


def test_a_collaborator_has_50_and_is_not_under_the_open_total(db):
    for i in range(15):
        ran(db, stranger(i))
    ran(db, PAL, n=49)
    a = allowance(db, ALLOW, PAL, now=NOW)
    assert (a.admitted, a.left) == (True, 1)
    ran(db, PAL)
    assert allowance(db, ALLOW, PAL, now=NOW).refused_by == "own"


def test_the_open_group_shares_15(db):
    ran(db, PAL, n=30)
    assert allowance(db, ALLOW, ME, now=NOW).left == 5
    for i in range(12):
        ran(db, stranger(i), ago=timedelta(hours=2 + i))
    assert allowance(db, ALLOW, ME, now=NOW).left == 3  # the open group's remainder is smaller
    for i in range(12, 15):
        ran(db, stranger(i))
    a = allowance(db, ALLOW, ME, now=NOW)
    assert (a.admitted, a.refused_by, a.left) == (False, "open", 0)
    assert a.retry_after == pytest.approx(11 * 3600, abs=1)  # the oldest, 13 h ago, + 24 h


def test_the_window_is_the_last_24_hours(db):
    ran(db, ME, ago=timedelta(hours=24, seconds=-1))
    ran(db, ME, ago=timedelta(hours=24, seconds=1))
    assert allowance(db, ALLOW, ME, now=NOW).left == 4


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0.2, "1 min"),
        (60, "1 min"),
        (61, "2 min"),
        (3540, "59 min"),
        (3541, "1 h 0 min"),
        (3 * 3600 + 5 * 60, "3 h 5 min"),
        (86399.5, "24 h 0 min"),
    ],
)
def test_the_wait_is_hours_and_minutes_rounded_up(seconds, text):
    assert wait_text(seconds) == text
