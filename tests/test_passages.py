from doculib.passages import make_passages


def W(n):
    return " ".join(["w"] * n)


def blk(kind, section, first, last, label=""):
    return {"kind": kind, "section": section, "label": label, "first": first, "last": last}


def test_paragraphs_merge_into_the_word_window():
    lines = ["Title", W(60), W(60), W(60), W(200), W(200), W(20)]
    blocks = [
        blk("title", [], 1, 1),
        blk("para", ["Results", "MIC"], 2, 2),
        blk("para", ["Results", "MIC"], 3, 3),
        blk("para", ["Results", "MIC"], 4, 4),
        blk("para", ["Results", "MIC"], 5, 6),
        blk("para", ["Discussion"], 7, 7),
    ]
    p = make_passages("PMC1", blocks, lines)
    assert [(x.first, x.last, x.n_words, x.section, x.kind) for x in p] == [
        (2, 4, 180, "Results > MIC", "body"),  # three short paragraphs, closed at a paragraph end
        (5, 5, 200, "Results > MIC", "body"),  # the next sentence would pass 350
        (6, 6, 200, "Results > MIC", "body"),
        (7, 7, 20, "Discussion", "body"),  # a section does not merge into the next
    ]
    assert p[0].id == "PMC1:2-4" and p[0].paper_id == "PMC1" and len(p[0].sha) == 16
    assert p[1].sha == p[2].sha and p[0].sha != p[1].sha


def test_abstract_is_one_passage_captions_stand_alone_tables_cut_by_rows():
    lines = ["Title", W(200), W(200), W(30), W(300), W(300)]
    blocks = [
        blk("title", [], 1, 1),
        blk("abstract", ["Abstract"], 2, 2),
        blk("abstract", ["Abstract"], 3, 3),
        blk("caption", ["Results"], 4, 4, "Figure 1"),
        blk("table", ["Results"], 5, 6, "Table 1"),
    ]
    p = make_passages("PMID9", blocks, lines)
    assert [(x.first, x.last, x.kind, x.section) for x in p] == [
        (2, 3, "abstract", "Abstract"),
        (4, 4, "caption", "Results"),
        (5, 5, "table", "Results"),
        (6, 6, "table", "Results"),
    ]


def test_a_title_only_record_has_no_passages():
    assert make_passages("PMID1", [blk("title", [], 1, 1)], ["Title"]) == []
