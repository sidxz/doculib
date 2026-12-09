import pytest

from doculib.settings import Settings
from doculib.web.site import SignIn, Site

SIGNIN = {
    "DOCULIB_SECRET": "s",
    "DOCULIB_ORCID_CLIENT_ID": "id",
    "DOCULIB_ORCID_CLIENT_SECRET": "secret",
    "DOCULIB_PUBLIC_URL": "https://doculib.example/",
}


ME, PAL = "0000-0002-1825-0097", "0000-0001-5109-376X"


def setenv(monkeypatch, **values: str) -> None:
    for k, v in values.items():
        monkeypatch.setenv(k, v)


def site_of(monkeypatch, **more: str) -> Site:
    """The site of a signed-in setup (the four sign-in settings, one collaborator) and `more`."""
    setenv(monkeypatch, **SIGNIN, **{"DOCULIB_COLLABORATORS": ME} | more)
    return Site.from_settings(Settings(_env_file=None))


def test_the_server_will_not_start_without_sign_in():
    with pytest.raises(ValueError, match="DOCULIB_SECRET"):
        Site.from_settings(Settings(_env_file=None))


def test_the_server_will_not_start_with_an_empty_list(monkeypatch):
    setenv(monkeypatch, **SIGNIN)
    with pytest.raises(ValueError, match="DOCULIB_COLLABORATORS"):
        Site.from_settings(Settings(_env_file=None))


def test_uploads_is_the_one_flag(monkeypatch):
    assert site_of(monkeypatch).add_paper is True
    assert site_of(monkeypatch, DOCULIB_ADD_PAPER="off").add_paper is False
    # the other flags and the allowance are not fields any more
    for gone in ("settings", "review", "ask_per_day", "collaborator_per_day", "open_per_day_total"):
        assert not hasattr(Site(), gone)
    for gone in ("settings_panel", "review", "user", "ask_per_day", "open_per_day_total"):
        assert gone not in Settings.model_fields


def test_a_flag_other_than_on_or_off_stops_the_start(monkeypatch):
    setenv(monkeypatch, **SIGNIN, DOCULIB_COLLABORATORS=ME, DOCULIB_ADD_PAPER="no")
    with pytest.raises(ValueError, match="DOCULIB_ADD_PAPER"):
        Site.from_settings(Settings(_env_file=None))


def test_signin_is_on_with_all_four_settings(monkeypatch):
    assert site_of(monkeypatch).signin == SignIn("s", "id", "secret", "https://doculib.example")


def test_signin_reads_another_orcid_base(monkeypatch):
    s = site_of(monkeypatch, DOCULIB_ORCID_BASE="https://sandbox.orcid.org/")
    assert s.signin.orcid_base == "https://sandbox.orcid.org"


def test_signin_with_some_settings_missing_stops_the_start(monkeypatch):
    setenv(monkeypatch, **{k: v for k, v in SIGNIN.items() if k != "DOCULIB_ORCID_CLIENT_SECRET"})
    with pytest.raises(ValueError, match="DOCULIB_ORCID_CLIENT_SECRET"):
        Site.from_settings(Settings(_env_file=None))


def test_collaborators_are_trimmed_orcid_ids(monkeypatch):
    s = site_of(monkeypatch, DOCULIB_COLLABORATORS=f" {ME} , {PAL}")
    assert s.collaborators == frozenset({ME, PAL})
    for typo in ("0000-0002-1825-009x", "0000-0002-1825-0098", "0000-0002-1852-0097"):
        monkeypatch.setenv("DOCULIB_COLLABORATORS", typo)  # its case, a digit, two swapped
        with pytest.raises(ValueError, match="DOCULIB_COLLABORATORS"):
            Site.from_settings(Settings(_env_file=None))


def test_an_empty_setting_is_an_unset_one(monkeypatch):  # as a blank line in an env file reads
    s = site_of(
        monkeypatch,
        DOCULIB_ADD_PAPER="",
        DOCULIB_FOOTER_LINKS="",
        DOCULIB_UMAMI_SRC="",
        DOCULIB_UMAMI_WEBSITE_ID="",
    )
    assert (s.add_paper, s.footer_links, s.analytics) == (True, (), None)


def test_footer_links_are_a_json_list_of_https_links(monkeypatch):
    assert site_of(
        monkeypatch,
        DOCULIB_FOOTER_LINKS='[{"label": "Site policies", "url": "https://example.org/p"}]',
    ).footer_links == ({"label": "Site policies", "url": "https://example.org/p"},)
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
    assert site_of(
        monkeypatch,
        DOCULIB_UMAMI_SRC="https://stats.example.org/s.js",
        DOCULIB_UMAMI_WEBSITE_ID="site-1",
    ).analytics == {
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
