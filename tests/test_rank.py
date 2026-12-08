import pytest

from doculib.rank import DESIGNS, design_from_types, weight


@pytest.mark.parametrize(
    "types, design",
    [
        (["Journal Article", "Meta-Analysis", "Systematic Review"], "meta_analysis"),
        (["Randomized Controlled Trial", "Comment"], "rct"),
        (["Case Reports", "Review", "Letter"], "case_report"),
        (["Journal Article", "Systematic Review"], "review"),
        (["Practice Guideline"], "review"),
        (["Letter"], "opinion"),
        (["Editorial", "Historical Article"], "opinion"),
        (["Published Erratum"], "other"),
        (["Journal Article", "Research Support, N.I.H., Extramural"], None),
        (["Clinical Trial"], None),
        (["Observational Study"], None),
        ([], None),
    ],
)
def test_pubmed_types_decide_the_design_or_stay_silent(types, design):
    assert design_from_types(types) == design
    assert design is None or design in DESIGNS


def test_weight_follows_strength_design_and_citations():
    assert weight("strong", "meta_analysis", 9999, False) == 1.0
    assert weight("strong", "case_report", 0, False) == 0.5025
    assert weight("strong", "in_vitro", None, False) == weight("strong", "in_vitro", 0, False)
    assert weight("moderate", None, 0, False) == pytest.approx(0.7 * 0.83 * 0.75, abs=1e-4)
    assert weight(None, "rct", 50, False) == weight("weak", "rct", 50, False)
    assert weight("strong", "rct", 10**6, False) == 0.96  # citations top out
    assert weight("strong", "meta_analysis", 9999, True) == 0.0  # retracted
