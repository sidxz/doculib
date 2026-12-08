from itertools import pairwise
from pathlib import Path

import pytest

from doculib.folders import (
    build_paper,
    build_upload,
    paper_dir,
    read_blocks,
    read_lines,
    read_meta,
    split_sentences,
    update_meta,
    upload_id,
)
from doculib.jats import Block, parse_jats

REC = {
    "pmid": 111,
    "pmcid": "PMC999",
    "doi": "10.1/x",
    "title": "A title.",
    "abstract": "BACKGROUND: One. Two.\nRESULTS: Three.",
    "journal": "J Test",
    "date": "2021-07-15",
    "year": 2021,
    "authors": ["Kling A"],
    "pub_types": ["Journal Article"],
    "mesh": [],
    "is_book": False,
}
PMC = {
    "pmcid": "PMC999",
    "version": 2,
    "license_code": "CC BY",
    "is_manuscript": False,
    "is_retracted": False,
}
BLOCKS = parse_jats((Path(__file__).parent / "fixtures/article.xml").read_bytes())


def test_split_sentences_on_tb_text():
    s = split_sentences
    assert s("M. tuberculosis H37Rv was used. Cells were grown.") == [
        "M. tuberculosis H37Rv was used.",
        "Cells were grown.",
    ]
    assert s("As shown by Kling et al. (2015), it binds. S. Typhimurium differs.") == [
        "As shown by Kling et al. (2015), it binds.",
        "S. Typhimurium differs.",
    ]
    assert s("See Fig. 2 and Table 1. The MIC was 0.02 µM. It rose (P < 0.05). Why?") == [
        "See Fig. 2 and Table 1.",
        "The MIC was 0.02 µM.",
        "It rose (P < 0.05).",
        "Why?",
    ]
    assert s("  one\n line\twithout an end ") == ["one line without an end"]
    assert s("") == []


def test_an_abstract_only_folder(tmp_path):
    pid = build_paper(REC, None, None, tmp_path)
    assert pid == "PMID111"
    meta = read_meta(pid, tmp_path)
    assert (meta["source"], meta["has_fulltext"], meta["editions"], meta["n_lines"]) == (
        "pubmed",
        False,
        ["personal"],
        4,
    )
    assert (
        tmp_path / pid / "content.lines"
    ).read_text() == "A title.\nBACKGROUND: One.\nTwo.\nRESULTS: Three.\n"
    assert read_blocks(pid, tmp_path) == [
        {"kind": "title", "section": [], "label": "", "first": 1, "last": 1},
        {"kind": "abstract", "section": ["Abstract"], "label": "", "first": 2, "last": 3},
        {"kind": "abstract", "section": ["Abstract"], "label": "", "first": 4, "last": 4},
    ]
    assert read_lines(pid, 2, 3, tmp_path) == ["BACKGROUND: One.", "Two."]


def test_a_full_text_folder_tiles_its_file(tmp_path):
    pid = build_paper(REC, PMC, BLOCKS, tmp_path)
    assert pid == "PMC999"
    meta = read_meta(pid, tmp_path)
    assert (meta["source"], meta["editions"], meta["version"], meta["title"]) == (
        "pmc",
        ["personal", "public"],
        2,
        "A title.",
    )
    lines = (tmp_path / pid / "content.lines").read_text().split("\n")[:-1]
    assert meta["n_lines"] == len(lines) and all(x and x == x.strip() for x in lines)
    assert lines[0] == "Griselimycin kills M. tuberculosis"
    b = read_blocks(pid, tmp_path)
    assert b[0]["first"] == 1 and b[-1]["last"] == len(lines)
    assert all(x["last"] + 1 == y["first"] for x, y in pairwise(b))  # no gap, no overlap
    assert b[-1]["kind"] == "table" and b[-1]["label"] == "Table 1"
    assert read_lines(pid, b[-1]["first"], b[-1]["last"], tmp_path) == [
        "Compound | MIC (µM)",
        "Griselimycin | 0.02",
        "Isoniazid | 0.2",
    ]


def test_full_text_replaces_an_earlier_abstract_only_folder(tmp_path):
    build_paper(REC, None, None, tmp_path)
    build_paper(REC, PMC, BLOCKS, tmp_path)
    assert not (tmp_path / "PMID111").exists()
    assert (tmp_path / "PMC999" / "meta.json").exists()


def test_retraction_is_read_from_either_source(tmp_path):
    rec = REC | {"pub_types": ["Journal Article", "Retracted Publication"]}
    assert read_meta(build_paper(rec, None, None, tmp_path), tmp_path)["is_retracted"] is True
    assert (
        read_meta(build_paper(REC, PMC | {"is_retracted": True}, BLOCKS, tmp_path), tmp_path)[
            "is_retracted"
        ]
        is True
    )


def test_paper_dir_refuses_anything_but_a_paper_id(tmp_path):
    assert paper_dir("PMC1", tmp_path / "papers") == tmp_path / "papers" / "PMC1"
    assert paper_dir("UP1-0123456789ab", tmp_path / "papers") == (
        tmp_path / "uploads" / "UP1-0123456789ab"
    )  # beside the corpus, never in it
    for bad in (
        "../etc",
        "PMC1/../../x",
        "PMID",
        "",
        "UP1-0123456789aB",
        "UP1-0123456789a",
        "UP1-0123456789ab/../x",
        "UP-0123456789ab",
    ):
        with pytest.raises(ValueError):
            paper_dir(bad, tmp_path)


def test_a_bracketed_abbreviation_does_not_end_a_sentence():
    assert split_sentences("It binds DnaN (Fig. 2). Growth stops (see Figs. 3 and 4).") == [
        "It binds DnaN (Fig. 2).",
        "Growth stops (see Figs. 3 and 4).",
    ]


def test_a_caption_label_stays_on_the_caption_first_line(tmp_path):
    pid = build_paper(REC, PMC, BLOCKS, tmp_path)
    fig = next(b for b in read_blocks(pid, tmp_path) if b["label"] == "Figure 1")
    assert read_lines(pid, fig["first"], fig["last"], tmp_path) == [
        "Figure 1. Kill curve.",
        "CFU over time.",
    ]


PDF_REC = REC | {"pmcid": None}  # a paywalled paper: no PMC copy


def test_an_upload_is_full_text_personal_only_under_its_copy_id(tmp_path):
    papers = tmp_path / "papers"
    blocks = [Block("para", ("Results",), "Griselimycin binds DnaN. It kills cells.")]
    pid = build_upload(
        PDF_REC,
        blocks,
        {
            "owners": ["local"],
            "pdf_shas": ["ab"],
            "anyway": [],
            "added_at": "t",
            "was_abstract": True,
        },
        papers,
    )
    m = read_meta(pid, papers)
    lines = read_lines(pid, 1, m["n_lines"], papers)
    assert pid == upload_id(111, lines) == f"UP111-{m['content_sha'][:12]}"
    assert (tmp_path / "uploads" / pid / "meta.json").exists() and not papers.exists()
    assert m["id"] == pid and m["source"] == "pdf" and m["has_fulltext"] is True
    assert m["editions"] == ["personal"] and m["license_code"] is None
    assert m["owners"] == ["local"] and m["pdf_shas"] == ["ab"] and m["was_abstract"] is True
    assert m["authors"] == ["Kling A"]
    kinds = [b["kind"] for b in read_blocks(pid, papers)]
    assert kinds[0] == "title" and kinds[1] == "abstract" and kinds[-1] == "para"
    assert lines[-2:] == ["Griselimycin binds DnaN.", "It kills cells."]
    other = build_upload(PDF_REC, [Block("para", (), "Other text.")], {}, papers)
    assert other != pid and other.startswith("UP111-")  # other text, another copy
    forged = build_upload(PDF_REC, blocks, {"content_sha": "f" * 64, "id": "PMID111"}, papers)
    assert forged == pid and read_meta(pid, papers)["content_sha"] == m["content_sha"]


def test_the_corpus_builds_never_touch_an_upload(tmp_path):
    papers = tmp_path / "papers"
    pid = build_upload(PDF_REC, [Block("para", (), "Body text here.")], {}, papers)
    before = {f.name: f.read_bytes() for f in (tmp_path / "uploads" / pid).iterdir()}
    assert build_paper(PDF_REC, None, None, papers) == "PMID111"
    assert read_meta("PMID111", papers)["source"] == "pubmed"
    build_paper(REC, PMC, BLOCKS, papers)  # a PMC copy replaces the abstract, not the upload
    assert not (papers / "PMID111").exists() and (papers / "PMC999").exists()
    assert {f.name: f.read_bytes() for f in (tmp_path / "uploads" / pid).iterdir()} == before


def test_update_meta_sets_fields_and_keeps_the_rest(tmp_path):
    papers = tmp_path / "papers"
    pid = build_upload(PDF_REC, [Block("para", (), "Body text here.")], {"owners": ["a"]}, papers)
    m = update_meta(pid, papers, owners=["a", "b"])
    assert m == read_meta(pid, papers) and m["owners"] == ["a", "b"] and m["id"] == pid
    assert not (tmp_path / "uploads" / pid / "meta.json.tmp").exists()
