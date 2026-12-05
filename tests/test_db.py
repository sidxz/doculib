import shutil

from doculib.db import connect, put_paper, rebuild
from doculib.folders import build_paper, build_pdf_paper
from doculib.jats import Block

REC = {"pmid": 111, "pmcid": None, "doi": None, "title": "A title.",
       "abstract": "BACKGROUND: One. Two.\nRESULTS: Three.", "journal": "J Test", "date": "2021-07-15",
       "year": 2021, "authors": [], "pub_types": ["Journal Article"], "mesh": [], "is_book": False}


def test_rebuild_indexes_the_folders_and_spares_other_tables(tmp_path):
    papers, db = tmp_path / "papers", tmp_path / "c.sqlite"
    build_paper(REC, None, None, papers)
    (papers / "PMC7").mkdir()
    (papers / "PMC7" / "content.lines").write_text("half written\n")  # no meta.json
    con = connect(db)
    con.execute("CREATE TABLE decisions (k TEXT)")
    con.execute("INSERT INTO decisions VALUES ('keep me')")
    con.commit()
    con.close()

    assert rebuild(db, papers) == (1, 1)
    assert rebuild(db, papers) == (1, 1)  # a second run gives the same result
    con = connect(db)
    assert con.execute("SELECT k FROM decisions").fetchall() == [("keep me",)]
    assert con.execute(
        "SELECT id, pmid, title, year, source, has_fulltext, editions, n_lines FROM documents"
    ).fetchall() == [("PMID111", 111, "A title.", 2021, "pubmed", 0, '["personal"]', 4)]
    assert con.execute(
        "SELECT id, paper_id, first_line, last_line, section, kind, n_words FROM passages"
    ).fetchall() == [("PMID111:2-4", "PMID111", 2, 4, "Abstract", "abstract", 5)]


def test_a_connection_waits_out_a_long_rebuild(tmp_path):
    assert connect(tmp_path / "c.sqlite").execute("PRAGMA busy_timeout").fetchone() == (30000,)


def test_put_paper_replaces_one_papers_rows_and_leaves_the_rest(tmp_path):
    papers, db = tmp_path / "papers", tmp_path / "c.sqlite"
    for r in (REC, REC | {"pmid": 222}):
        build_paper(r, None, None, papers)
    rebuild(db, papers)
    con = connect(db)
    build_pdf_paper(REC, [Block("para", ("Results",), " ".join(["word"] * 200) + ".")], {}, papers)
    assert put_paper(con, "PMID111", papers) == 2  # the abstract and the body
    assert con.execute("SELECT source FROM documents WHERE id = 'PMID111'").fetchone() == ("pdf",)
    assert con.execute("SELECT count(*) FROM documents").fetchone() == (2,)
    assert con.execute("SELECT count(*) FROM passages WHERE paper_id = 'PMID222'").fetchone() == (1,)
    shutil.rmtree(papers / "PMID111")
    assert put_paper(con, "PMID111", papers) == 0
    assert con.execute("SELECT count(*) FROM passages WHERE paper_id = 'PMID111'").fetchone() == (0,)
    assert con.execute("SELECT count(*) FROM documents WHERE id = 'PMID111'").fetchone() == (0,)
