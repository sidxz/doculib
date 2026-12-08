import shutil

from conftest import REC, mongo_db

from doculib.db import copy_for, put_paper, rebuild, uploads_of
from doculib.folders import build_paper, build_upload
from doculib.jats import Block


def test_rebuild_indexes_the_folders_and_spares_other_collections(tmp_path):
    papers, db = tmp_path / "papers", mongo_db(tmp_path)
    build_paper(REC, None, None, papers)
    (papers / "PMC7").mkdir()
    (papers / "PMC7" / "content.lines").write_text("half written\n")  # no meta.json
    db.decisions.insert_one({"k": "keep me"})

    assert rebuild(db, papers) == (1, 1)
    assert rebuild(db, papers) == (1, 1)  # a second run gives the same result
    assert [d["k"] for d in db.decisions.find()] == ["keep me"]
    d = db.papers.find_one()
    assert tuple(
        d[k]
        for k in ("id", "pmid", "title", "year", "source", "has_fulltext", "editions", "n_lines")
    ) == ("PMID111", 111, "A title.", 2021, "pubmed", 0, ["personal"], 4)
    assert [
        tuple(p[k] for k in ("id", "first", "last", "section", "kind", "n_words"))
        for p in d["passages"]
    ] == [("PMID111:2-4", 2, 4, "Abstract", "abstract", 5)]


def test_rebuild_writes_one_record_per_folder(tiny_corpus):
    _, db = tiny_corpus
    d = db.papers.find_one("PMID111")
    assert d["editions"] == ["personal"] and d["passages"][0]["id"] == "PMID111:2-4"
    assert d["passages"][0]["sha"] == "a107c311ece440b6"  # as SQLite held it


def test_rebuild_swaps_by_rename_and_leaves_uploads(tiny_corpus):
    papers, db = tiny_corpus
    db.uploads.insert_one({"_id": "UPx"})
    assert rebuild(db, papers) == (1, 1)
    assert list(db.uploads.find()) == [{"_id": "UPx"}]
    assert "papers_next" not in db.list_collection_names()
    assert "pmid_1" in db.papers.index_information()


def test_rebuild_after_a_crashed_one(tiny_corpus):
    papers, db = tiny_corpus
    db.papers_next.insert_one({"_id": "junk"})
    rebuild(db, papers)
    assert [d["_id"] for d in db.papers.find()] == ["PMID111"]


def test_put_paper_replaces_one_and_drops_a_gone_folder(tmp_path):
    papers, db = tmp_path / "papers", mongo_db(tmp_path)
    for r in (REC, REC | {"pmid": 222}):
        build_paper(r, None, None, papers)
    rebuild(db, papers)
    build_paper(REC | {"title": "Another title."}, None, None, papers)
    assert put_paper(db, "PMID111", papers) == 1
    assert db.papers.find_one("PMID111")["title"] == "Another title."
    assert db.papers.count_documents({}) == 2
    assert len(db.papers.find_one("PMID222")["passages"]) == 1
    shutil.rmtree(papers / "PMID111")
    assert put_paper(db, "PMID111", papers) == 0
    assert db.papers.find_one("PMID111") is None


def test_put_paper_keeps_an_upload_in_uploads_with_its_owners(tmp_path):
    papers, db = tmp_path / "papers", mongo_db(tmp_path)
    build_paper(REC, None, None, papers)
    rebuild(db, papers)
    extra = {
        "owners": ["local"],
        "pdf_shas": ["ab"],
        "anyway": ["mismatch"],
        "added_at": "t",
        "was_abstract": True,
    }
    uid = build_upload(
        REC, [Block("para", ("Results",), " ".join(["word"] * 200) + ".")], extra, papers
    )
    assert put_paper(db, uid, papers) == 2  # the abstract and the body
    rec = db.uploads.find_one(uid)
    assert {k: rec[k] for k in extra} == extra and rec["content_sha"].startswith(uid[-12:])
    assert rec["source"] == "pdf" and db.papers.count_documents({}) == 1
    assert copy_for(db, 111, "local")["_id"] == uid and "passages" not in copy_for(db, 111, "local")
    assert copy_for(db, 111, "bob") is None and copy_for(db, 222, "local") is None
    assert [u["_id"] for u in uploads_of(db, "local")] == [uid] and uploads_of(db, "bob") == []
    assert {"pmid_1", "owners_1"} <= set(db.uploads.index_information())
    shutil.rmtree(tmp_path / "uploads" / uid)
    assert put_paper(db, uid, papers) == 0 and db.uploads.find_one(uid) is None
