from doculib.config import DROP, DROP_VALIDATED, editions_for
from doculib.jev import JEV_PROMPT_SHA


def test_public_needs_an_open_licence_full_text_and_no_manuscript():
    assert editions_for("CC BY", "pmc", False) == ["personal", "public"]
    assert editions_for("cc0", "pmc", False) == ["personal", "public"]
    assert editions_for("CC BY-SA", "pmc", False) == ["personal", "public"]
    assert editions_for("CC BY-ND", "pmc", False) == ["personal", "public"]
    assert editions_for("CC BY-NC", "pmc", False) == ["personal"]
    assert editions_for("CC BY-NC-ND", "pmc", False) == ["personal"]
    assert editions_for("CC BY", "pmc", True) == ["personal"]  # author manuscript
    assert editions_for("CC BY", "pubmed", False) == ["personal"]  # publisher abstract
    assert editions_for(None, "pmc", False) == ["personal"]
    assert editions_for("a licence we have not seen", "pmc", False) == ["personal"]


def test_the_gate_is_calibrated_on_the_prompt_in_the_code_and_not_yet_validated():
    assert DROP == (0.67, JEV_PROMPT_SHA, "typesafe/jev-1.13-20260917")
    assert DROP_VALIDATED is False
