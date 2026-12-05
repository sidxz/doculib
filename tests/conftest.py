"""Shared test data: one abstract-only paper and a search hit on it."""

import pytest

from doculib.claims import Claim, Entity
from doculib.db import rebuild
from doculib.folders import build_paper

REC = {"pmid": 111, "pmcid": None, "doi": None, "title": "A title.",
       "abstract": "BACKGROUND: One. Two.\nRESULTS: Three.", "journal": "J Test", "date": "2021-07-15",
       "year": 2021, "authors": [], "pub_types": ["Journal Article"], "mesh": [], "is_book": False}
HIT = {"passage_id": "PMID111:2-4", "score": 0.5, "paper_id": "PMID111", "first": 2, "last": 4,
       "section": "Abstract", "kind": "abstract"}


def corpus(tmp_path, *recs):
    """(papers root, db path) holding one abstract-only paper per record."""
    papers, db = tmp_path / "papers", tmp_path / "c.sqlite"
    for r in recs:
        build_paper(r, None, None, papers)
    rebuild(db, papers)
    return papers, db


@pytest.fixture
def tiny_corpus(tmp_path):
    """(papers root, db path) holding PMID111, built from REC."""
    return corpus(tmp_path, REC)


CLAIM = Claim(
    claim="An inhibitor of DnaN is active against non-replicating M. tuberculosis.",
    is_question=True,
    entities=[Entity(name="DnaN", synonyms=["dnaN", "Rv0002", "beta clamp", "sliding clamp"])],
    organism="Mycobacterium tuberculosis",
    conditions=["non-replicating assay"],
    exclusions=["caseum or a caseum surrogate"])


class FakeClaude:
    """A `Call` that records every request and answers with `answer(params)`."""

    def __init__(self, answer, refusal=None, served=None):
        self.answer, self.refusal, self.calls = answer, refusal, []
        self.served = served  # a fallback answers under its own name, not the asked model's

    def __call__(self, p):
        self.calls.append(p)
        return self.answer(p), {"input_tokens": 100, "output_tokens": 50,
                                "served_by": self.served or p["model"],
                                "stop_reason": "refusal" if self.refusal else "end_turn",
                                "refusal": self.refusal}
