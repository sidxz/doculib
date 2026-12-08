"""How much a verdict counts: its strength, the paper's study design and its citations."""

import math

DESIGNS = (
    "meta_analysis",
    "rct",
    "cohort",
    "case_control",
    "cross_sectional",
    "ecological",
    "surveillance",
    "review",
    "animal",
    "in_vitro",
    "case_report",
    "opinion",
    "other",
)

_RULES = [  # first match wins
    ({"Meta-Analysis"}, "meta_analysis"),
    ({"Randomized Controlled Trial"}, "rct"),
    ({"Case Reports"}, "case_report"),
    (
        {
            "Review",
            "Systematic Review",
            "Scoping Review",
            "Practice Guideline",
            "Guideline",
            "Consensus Statement",
        },
        "review",
    ),
    (
        {
            "Editorial",
            "Comment",
            "Letter",
            "News",
            "Newspaper Article",
            "Biography",
            "Historical Article",
            "Portrait",
            "Interview",
            "Personal Narrative",
            "Lecture",
            "Address",
        },
        "opinion",
    ),
    ({"Published Erratum", "Retraction Notice"}, "other"),
]
_STRENGTH: dict[str | None, float] = {"strong": 1.0, "moderate": 0.7, "weak": 0.4}
_DESIGN: dict[str | None, float] = {
    "meta_analysis": 1.00,
    "rct": 0.96,
    "cohort": 0.92,
    "case_control": 0.89,
    "cross_sectional": 0.86,
    "review": 0.83,
    "ecological": 0.83,
    "surveillance": 0.83,
    "other": 0.83,
    "animal": 0.75,
    "in_vitro": 0.71,
    "case_report": 0.67,
    "opinion": 0.67,
}


def design_from_types(pub_types: list[str]) -> str | None:
    """The design PubMed's publication types settle, or None when they are silent."""
    types = set(pub_types)
    return next((design for names, design in _RULES if types & names), None)


def weight(
    strength: str | None, design: str | None, citations: int | None, retracted: bool
) -> float:
    if retracted:
        return 0.0
    c = 0.75 + 0.25 * min(1, math.log10(1 + (citations or 0)) / 4)
    return round(_STRENGTH.get(strength, 0.4) * _DESIGN.get(design, 0.83) * c, 4)
