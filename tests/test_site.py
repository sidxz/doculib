import pytest

from doculib.site import SignIn, Site

SIGNIN = {"DOCULIB_SECRET": "s", "DOCULIB_ORCID_CLIENT_ID": "id",
          "DOCULIB_ORCID_CLIENT_SECRET": "secret", "DOCULIB_PUBLIC_URL": "https://doculib.example/"}


def setenv(monkeypatch, **values: str) -> None:
    for k, v in values.items():
        monkeypatch.setenv(k, v)


def test_no_settings_is_todays_site():
    assert Site.from_settings() == Site()


def test_each_flag_reads_on_and_off(monkeypatch):
    setenv(monkeypatch, DOCULIB_SETTINGS="off", DOCULIB_ADD_PAPER="off", DOCULIB_REVIEW="off")
    assert Site.from_settings() == Site(settings=False, add_paper=False, review=False)
    setenv(monkeypatch, DOCULIB_SETTINGS="on", DOCULIB_ADD_PAPER="on", DOCULIB_REVIEW="on")
    assert Site.from_settings() == Site()


def test_a_flag_other_than_on_or_off_stops_the_start(monkeypatch):
    monkeypatch.setenv("DOCULIB_REVIEW", "no")
    with pytest.raises(ValueError, match="DOCULIB_REVIEW"):
        Site.from_settings()


def test_signin_is_on_with_all_four_settings(monkeypatch):
    setenv(monkeypatch, **SIGNIN)
    assert Site.from_settings().signin == SignIn("s", "id", "secret", "https://doculib.example")


def test_signin_reads_another_orcid_base(monkeypatch):
    setenv(monkeypatch, **SIGNIN, DOCULIB_ORCID_BASE="https://sandbox.orcid.org/")
    assert Site.from_settings().signin.orcid_base == "https://sandbox.orcid.org"


def test_signin_with_some_settings_missing_stops_the_start(monkeypatch):
    setenv(monkeypatch, **{k: v for k, v in SIGNIN.items() if k != "DOCULIB_ORCID_CLIENT_SECRET"})
    with pytest.raises(ValueError, match="DOCULIB_ORCID_CLIENT_SECRET"):
        Site.from_settings()


def test_collaborators_are_trimmed_orcid_ids(monkeypatch):
    monkeypatch.setenv("DOCULIB_COLLABORATORS", " 0000-0002-1825-0097 , 0000-0001-5109-376X")
    assert Site.from_settings().collaborators == frozenset(
        {"0000-0002-1825-0097", "0000-0001-5109-376X"})
    monkeypatch.setenv("DOCULIB_COLLABORATORS", "0000-0002-1825-009x")
    with pytest.raises(ValueError, match="DOCULIB_COLLABORATORS"):
        Site.from_settings()


@pytest.mark.parametrize("name", ["DOCULIB_ASK_PER_DAY", "DOCULIB_COLLABORATOR_PER_DAY",
                                  "DOCULIB_OPEN_PER_DAY_TOTAL"])
@pytest.mark.parametrize("value", ["0", "-1", "five", "1.5"])
def test_allowances_are_positive_whole_numbers(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        Site.from_settings()


def test_an_empty_setting_is_an_unset_one(monkeypatch):  # as a blank line in an env file reads
    setenv(monkeypatch, DOCULIB_ASK_PER_DAY="", DOCULIB_REVIEW="", DOCULIB_SECRET="",
           DOCULIB_COLLABORATORS="", DOCULIB_FOOTER_LINKS="")
    assert Site.from_settings() == Site()


def test_allowances_are_read(monkeypatch):
    setenv(monkeypatch, DOCULIB_ASK_PER_DAY="3", DOCULIB_COLLABORATOR_PER_DAY="40",
           DOCULIB_OPEN_PER_DAY_TOTAL="9")
    s = Site.from_settings()
    assert (s.ask_per_day, s.collaborator_per_day, s.open_per_day_total) == (3, 40, 9)


def test_footer_links_are_a_json_list_of_https_links(monkeypatch):
    monkeypatch.setenv("DOCULIB_FOOTER_LINKS",
                       '[{"label": "Site policies", "url": "https://example.org/p"}]')
    assert Site.from_settings().footer_links == (
        {"label": "Site policies", "url": "https://example.org/p"},)
    for bad in ("not json", '[{"label": "x", "url": "http://example.org"}]', '{"label": "x"}',
                '[{"label": "", "url": "https://example.org"}]'):
        monkeypatch.setenv("DOCULIB_FOOTER_LINKS", bad)
        with pytest.raises(ValueError, match="DOCULIB_FOOTER_LINKS"):
            Site.from_settings()
