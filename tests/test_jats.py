import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from doculib.jats import Block, parse_jats, text_of

B = parse_jats((Path(__file__).parent / "fixtures/article.xml").read_bytes())
SEC = ("Results", "MIC determination")


def test_blocks_in_order_with_citations_and_back_matter_removed():
    assert B == [
        Block("title", (), "Griselimycin kills M. tuberculosis"),
        Block("abstract", ("Abstract",), "Background: DnaN is the sliding clamp."),
        Block("abstract", ("Abstract",), "Results: Griselimycin binds DnaN."),
        Block("para", ("Introduction",), "Tuberculosis kills many people. New drugs are needed."),
        Block("para", SEC, "The MIC was 0.02 µM (Table 1)."),
        Block("para", SEC, "Second paragraph."),
        Block("para", ("Appendix A",), "Extra methods."),
        Block("caption", SEC, "Figure 1. Kill curve. CFU over time.", "Figure 1"),
        Block(
            "caption", SEC, "Table 1. MIC values. MIC, minimum inhibitory concentration.", "Table 1"
        ),
        Block("table", SEC, "Compound | MIC (µM)\nGriselimycin | 0.02\nIsoniazid | 0.2", "Table 1"),
    ]


def test_an_article_with_no_body_gives_only_what_it_has():
    xml = (
        b"<article><front><article-meta><title-group><article-title>T</article-title>"
        b"</title-group></article-meta></front></article>"
    )
    assert parse_jats(xml) == [Block("title", (), "T")]


def test_malformed_xml_raises():
    with pytest.raises(ET.ParseError):
        parse_jats(b"<article")


def test_text_of_closes_the_gap_a_citation_leaves_and_keeps_chemistry():
    p = ET.fromstring(
        "<p>(-)-Menthol and H<sub>2</sub>O (<xref ref-type='bibr'>1</xref>"
        "–<xref ref-type='bibr'>3</xref>) remain.</p>"
    )
    assert text_of(p) == "(-)-Menthol and H2O remain."


def test_a_scanned_article_is_read_from_pmc_ocr_text():
    xml = (
        b"<article><body><preformat preformat-type='pmc-ocr-text'>Tubercle bacilli were cul-\r\n"
        b"tured for six weeks.\r\nGrowth was slow.</preformat>"
        b"<sec><title>Code</title><preformat>x = 1</preformat></sec></body></article>"
    )
    assert parse_jats(xml) == [
        Block("para", (), "Tubercle bacilli were cultured for six weeks. Growth was slow.")
    ]


def test_text_of_marks_exponents_and_keeps_charges_and_stereo_signs():
    p = ET.fromstring(
        "<p>Lungs held 10<sup>6</sup> CFU, Cl<sup>-</sup> ions and (+)/(-) forms"
        "<sup><xref ref-type='bibr'>4</xref>,<xref ref-type='bibr'>5</xref></sup>.</p>"
    )
    assert text_of(p) == "Lungs held 10^6 CFU, Cl- ions and (+)/(-) forms."


def test_table_footnotes_in_fn_stay_in_the_caption():
    xml = (
        b"<article><body><sec><title>R</title><table-wrap><label>Table 1</label>"
        b"<caption><p>MIC values.</p></caption><table><tr><td>x</td></tr></table>"
        b"<table-wrap-foot><fn id='tf1'><p>MIC, minimum inhibitory concentration.</p></fn>"
        b"</table-wrap-foot></table-wrap></sec></body></article>"
    )
    assert parse_jats(xml)[0] == Block(
        "caption", ("R",), "Table 1. MIC values. MIC, minimum inhibitory concentration.", "Table 1"
    )


def test_figures_in_a_floats_group_are_read():
    xml = (
        b"<article><body><p>Text.</p></body><back/><floats-group>"
        b"<fig><label>Figure 1</label><caption><p>Kill curve.</p></caption></fig>"
        b"</floats-group></article>"
    )
    assert parse_jats(xml) == [
        Block("para", (), "Text."),
        Block("caption", (), "Figure 1. Kill curve.", "Figure 1"),
    ]
