"""Shared test data: one abstract-only paper and a search hit on it."""

import pytest

from doculib.db import rebuild
from doculib.folders import build_paper

REC = {"pmid": 111, "pmcid": None, "doi": None, "title": "A title.",
       "abstract": "BACKGROUND: One. Two.\nRESULTS: Three.", "journal": "J Test", "date": "2021-07-15",
       "year": 2021, "authors": [], "pub_types": ["Journal Article"], "mesh": [], "is_book": False}
HIT = {"passage_id": "PMID111:2-4", "score": 0.5, "paper_id": "PMID111", "first": 2, "last": 4,
       "section": "Abstract", "kind": "abstract"}


@pytest.fixture
def tiny_corpus(tmp_path):
    """(papers root, db path) holding PMID111, built from REC."""
    papers, db = tmp_path / "papers", tmp_path / "c.sqlite"
    build_paper(REC, None, None, papers)
    rebuild(db, papers)
    return papers, db
