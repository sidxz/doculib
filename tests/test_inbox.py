import time

import pytest

from doculib.inbox import first_pages, fold, is_tb, matches, run_killable, to_blocks

REC = {
    "pmid": 26045430,
    "doi": "10.1126/science.aaa4690",
    "title": "Antibiotics. Targeting DnaN for tuberculosis therapy using novel griselimycins.",
    "abstract": "The cyclic depsipeptides griselimycin and methylgriselimycin were found "
    "to be active against Mycobacterium tuberculosis in vitro and in infected mice.",
}


def item(label, text="", page=1, level=0, rows=()):
    return {
        "label": label,
        "text": text,
        "level": level,
        "page": page,
        "rows": [list(r) for r in rows],
    }


ITEMS = [
    item("page_header", "RESEARCH | REPORTS"),
    item("text", "Angela Kling, Patrick Lukat, Rolf Müller"),
    item("text", REC["abstract"]),
    item("text", "Tuberculosis kills " + "many people every year " * 10 + "."),
    item("section_header", "Results", page=2, level=1),
    item("caption", "Fig. 1. Griselimycin binds DnaN.", page=2),
    item("text", "Short line after a header stays.", page=2),
    item("table", page=2, rows=[["Strain", "MIC"], ["H37Rv", "0.05"]]),
    item("section_header", "References and Notes", page=3, level=1),
    item("list_item", "1. Another paper about DnaN.", page=3),
]


def test_the_body_keeps_the_unheaded_introduction_and_drops_front_matter_abstract_and_references():
    blocks = to_blocks(ITEMS, REC)
    texts = [b.text for b in blocks]
    assert texts[0].startswith("Tuberculosis kills")  # intro with no heading is kept
    assert blocks[0].section == () and blocks[1].section == ("Results",)
    assert "Short line after a header stays." in texts
    assert not any(
        "Kling" in t
        or "griselimycin and methylgriselimycin" in t
        or "RESEARCH" in t
        or "Another paper" in t
        for t in texts
    )
    assert [b.kind for b in blocks][-2:] == ["caption", "table"]
    assert blocks[-1].text == "Strain | MIC\nH37Rv | 0.05"


def test_an_abstract_heading_is_not_a_section_and_sub_headings_nest():
    blocks = to_blocks(
        [
            item("section_header", "Abstract", level=1),
            item("text", "Cells grew slowly in the long culture. " * 7),
            item("section_header", "Methods", page=2, level=1),
            item("section_header", "Strains", page=2, level=2),
            item("text", "Grown in 7H9.", page=2),
        ],
        REC,
    )
    assert [b.section for b in blocks] == [(), ("Methods", "Strains")]


def test_fold_mends_what_pdf_text_breaks():
    assert fold("Thera-\npy with griseli­mycins, ﬁne") == [
        "therapy",
        "with",
        "griselimycins",
        "fine",
    ]


def test_a_pdf_matches_its_pmid_by_doi_even_split_across_lines_or_by_title_words():
    assert matches(REC, "doi: 10.1126/\nscience.aaa4690")
    assert matches(
        REC,
        "RESEARCH ARTICLE\nTargeting DnaN for tuberculosis thera-\npy using novel griseli­mycins",
    )
    assert not matches(REC, "Rifampicin pharmacokinetics in children")
    assert not matches(REC | {"doi": None}, "Targeting DnaN in tuberculosis")


def test_a_paper_on_the_same_topic_does_not_pass_for_the_target():
    target = {
        "doi": "10.1016/s2213-2600(15)00185-9",
        "title": "Whole-genome sequencing for "
        "prediction of Mycobacterium tuberculosis drug susceptibility and resistance: a "
        "retrospective cohort study.",
    }
    sibling = (
        "Prediction of Susceptibility to First-Line Tuberculosis Drugs by DNA Sequencing\n"
        "The CRyPTIC Consortium and the 100,000 Genomes Project. DOI: 10.1056/NEJMoa1800474\n"
        "Background: The World Health Organization recommends drug susceptibility testing of "
        "Mycobacterium tuberculosis complex for all patients. Whole-genome sequencing could "
        "replace phenotypic testing for prediction of resistance. Methods: in this "
        "retrospective analysis of a prospective cohort study, isolates were sequenced."
    )
    assert not matches(target, sibling)
    # a Greek letter the PDF mangles still matches: one word lost costs two pairs, not the title
    assert matches(
        {
            "doi": None,
            "title": "Interferon-γ release assays for latent tuberculosis infection in children",
        },
        "Interferon-c release assays for latent tuberculosis infection in children",
    )


def test_the_reference_list_cannot_make_a_citing_paper_match():
    citing = [
        item("text", "A review of new TB drugs."),
        item("section_header", "References", page=2, level=1),
        item(
            "list_item",
            "Kling A. Targeting DnaN for tuberculosis therapy using novel "
            "griselimycins. Science. doi:10.1126/science.aaa4690",
            page=2,
        ),
    ]
    assert not matches(REC, first_pages(citing))


def test_only_the_first_two_pages_are_read_for_the_match():
    assert (
        first_pages(
            [item("text", "one"), item("text", "two", page=2), item("text", "three", page=3)]
        )
        == "one\ntwo"
    )


def test_methods_after_the_references_are_kept_and_the_references_dropped():
    # Nature puts Methods after the main reference list, Cell its STAR Methods
    blocks = to_blocks(
        [
            item("section_header", "Results", level=1),
            item("text", "Hypoxia genes rose in the high-altitude strains we grew."),
            item("section_header", "References", page=8, level=1),
            item("list_item", "1. Kling A. Targeting DnaN. Science (2015).", page=8),
            item("section_header", "Methods", page=9, level=1),
            item("text", "Strains were grown in 7H9 at 37 C.", page=9),
            item("section_header", "References", page=10, level=1),
            item("list_item", "40. Another methods reference.", page=10),
        ],
        REC,
    )
    assert [(b.section, b.text) for b in blocks] == [
        (("Results",), "Hypoxia genes rose in the high-altitude strains we grew."),
        (("Methods",), "Strains were grown in 7H9 at 37 C."),
    ]


def test_the_tb_rule_is_the_corpus_query():
    assert is_tb(REC) and is_tb({"title": "Mycobacterial lipids", "abstract": ""})
    assert not is_tb({"title": "Malaria in Kenya", "abstract": "Plasmodium."})


def _sleep():
    time.sleep(5)


def _boom():
    raise ValueError("bad pdf")


def _answer(x):
    return x * 2


def test_the_reader_child_is_killed_on_a_hang_and_its_failure_reported():
    assert run_killable(_answer, (21,), 30) == 42
    with pytest.raises(TimeoutError):
        run_killable(_sleep, (), 0.5)
    with pytest.raises(RuntimeError, match="bad pdf"):
        run_killable(_boom, (), 30)


REAL = REC | {
    "title": "Multi-level genomic evidence reveals signatures of altitude-linked adaptive "
    "evolution in Mycobacterium tuberculosis.",
    "abstract": "Background: High altitude "
    "imposes hypoxia on the bacilli we sequenced from patients in Tibet and Qinghai.",
}


def test_a_journal_layout_keeps_the_science_and_drops_title_authors_history_and_back_matter():
    # as Docling reads a real 2026 paper: the title and "ABSTRACT" come as section headers, the
    # front matter is long, and the back matter has headings of its own before the references
    blocks = to_blocks(
        [
            item(
                "section_header",
                "Multi-level genomic evidence reveals signatures of altitude-linked "
                "adaptive evolution in Mycobacterium tuberculosis",
                level=1,
            ),
            item(
                "text",
                "Shaojun Pei a,g *, Jian Wang c *, Nyima Nyima d *, Jichun Wang e *, Bing Zhao b, "
                "Eryong Liu b, Cai Li f, Wei Chen a, Ming Zhou h, Lin Yang a, Hui Xu c, Fang Li d, "
                "Jun Ma e, "
                "Qing Sun g, Yan Wu b, Tao Hu f, Lei Zhang h, Xin Liu a and Bo Wang c",
            ),
            item(
                "text",
                "a School of Public Health, Peking University, Beijing, People's Republic of "
                "China; b National Key Laboratory of Intelligent Tracking and Forecasting for "
                "Infectious "
                "Diseases, Beijing, People's Republic of China; c Tibet Center for Disease Control "
                "and "
                "Prevention, Lhasa, People's Republic of China; d Qinghai Provincial People's "
                "Hospital",
            ),
            item("section_header", "ABSTRACT", level=1),
            item("text", REAL["abstract"]),
            item(
                "text",
                "ARTICLE HISTORY Received 13 July 2026; Revised 8 October 2026; Accepted 8 "
                "November 2026",
            ),
            item(
                "text",
                "KEYWORDS high altitude; Mycobacterium tuberculosis; pathogen adaptation; hypoxia",
            ),
            item("section_header", "Background", level=1),
            item(
                "text",
                "Tuberculosis (TB), caused by Mycobacterium tubercu­ losis, remains a "
                "major ﬁrst cause of death.",
            ),
            item("section_header", "Funding", page=14, level=1),
            item(
                "text",
                "This work was supported by the National Natural Science Foundation.",
                page=14,
            ),
            item("section_header", "ORCID", page=15, level=1),
            item("text", "https://orcid.org/0000-0002-1825-0097", page=15),
            item("section_header", "Competing interests", page=15, level=1),
            item("text", "The authors declare none.", page=15),
            item("section_header", "Late results", page=15, level=1),
            item("text", "Hypoxia genes rose.", page=15),
        ],
        REAL,
    )
    assert [(b.section, b.text) for b in blocks] == [
        (
            ("Background",),
            (
                "Tuberculosis (TB), caused by Mycobacterium tuberculosis, remains a "
                "major first cause of death."
            ),
        ),
        (("Late results",), "Hypoxia genes rose."),
    ]
