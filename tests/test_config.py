from doculib.config import editions_for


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
