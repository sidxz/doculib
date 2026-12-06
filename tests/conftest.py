"""Shared test data: one abstract-only paper, a search hit on it, a fake Claude and a fake Jev."""

import json
import os
import tempfile
import uuid
from functools import partial
from pathlib import Path

import httpx
import pytest

# before any doculib import, as config reads the model settings at import: the suite runs on the
# default models whatever the real env file or the shell names, and never reads that file
os.environ["DOCULIB_ENV"] = str(Path(tempfile.gettempdir()) / f"doculib-no-env-{uuid.uuid4().hex}")
os.environ.pop("DOCULIB_CLAIM_MODEL", None)
os.environ.pop("DOCULIB_JUDGE_MODEL", None)
os.environ.pop("DOCULIB_SUMMARY_MODEL", None)
# fake keys: a judge's key check passes, and no real key can reach a model from a test
os.environ["ANTHROPIC_API_KEY"] = os.environ["OPENAI_API_KEY"] = "test-key"

from doculib.api import create_app
from doculib.claims import Claim, Entity
from doculib.db import rebuild
from doculib.folders import build_paper
from doculib.jats import parse_jats
from doculib.judge import judge_events
from doculib.verdict import claude_iter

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


def hits_on(*pmids: int) -> list[dict]:
    """HIT on each paper PMID<n> of a corpus built from REC | {"pmid": n}."""
    return [HIT | {"passage_id": f"PMID{n}:2-4", "paper_id": f"PMID{n}"} for n in pmids]


@pytest.fixture
def tiny_corpus(tmp_path):
    """(papers root, db path) holding PMID111, built from REC."""
    return corpus(tmp_path, REC)


# PMC999, full text from tests/fixtures/article.xml: 15 lines; lines 6-7 are a Results passage,
# line 8 ("Extra methods.", Appendix A) lies outside it
BODY_HIT = {"passage_id": "PMC999:6-7", "score": 0.5, "paper_id": "PMC999", "first": 6, "last": 7,
            "section": "Results > MIC determination", "kind": "body"}


@pytest.fixture
def full_corpus(tmp_path):
    """(papers root, db path) holding PMC999, a full-text paper."""
    papers, db = tmp_path / "papers", tmp_path / "c.sqlite"
    article = (Path(__file__).parent / "fixtures" / "article.xml").read_bytes()
    build_paper(REC | {"pmid": 999, "pmcid": "PMC999"},
                {"pmcid": "PMC999", "version": 1, "license_code": "CC BY", "is_manuscript": False,
                 "is_retracted": False}, parse_jats(article), papers)
    rebuild(db, papers)
    return papers, db


CLAIM = Claim(
    claim="An inhibitor of DnaN is active against non-replicating M. tuberculosis.",
    is_question=True,
    entities=[Entity(name="DnaN", synonyms=["dnaN", "Rv0002", "beta clamp", "sliding clamp"])],
    organism="Mycobacterium tuberculosis",
    conditions=["non-replicating assay"],
    exclusions=["caseum or a caseum surrogate"])
VERDICT = {"label": "supports", "evidence_lines": [3], "entity_match": "yes",
           "organism_match": "yes", "condition_match": "yes", "passage_entity": "DnaN",
           "passage_organism": "M. tuberculosis", "evidence_kind": "own_data",
           "strength": "strong", "note": "x"}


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


def _schema(p: dict) -> str:
    return p["output_config"]["format"]["schema"]["title"]


def answer(p, claim=CLAIM, verdict=VERDICT):
    """`claim` to the claim typer, `verdict` to the judge."""
    return claim.model_dump_json() if _schema(p) == "Claim" else json.dumps(verdict)


def verdict_calls(fake: FakeClaude) -> list[dict]:
    return [p for p in fake.calls if _schema(p) == "Verdict"]


def jev_reply(relevant: float) -> dict:
    """Jev's reply in tests/fixtures/jev.json, with `relevant` set."""
    reply = json.loads((Path(__file__).parent / "fixtures" / "jev.json").read_text())
    reply["answers"]["relevant"]["noul"] = relevant
    return reply


def keeping_jev() -> httpx.Client:
    """A Jev that finds every passage relevant (0.9), so the gate drops nothing."""
    return httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=jev_reply(0.9))))


@pytest.fixture
def claims_app(tiny_corpus, monkeypatch):
    """make(**kw): create_app over tiny_corpus, hits [HIT], FakeClaude(answer) and keeping_jev()."""
    papers, db = tiny_corpus
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def make(**kw):
        return create_app(**{"search_fn": lambda q, e, n: [HIT], "db_path": db, "root": papers,
                             "call": FakeClaude(answer), "http": keeping_jev()} | kw)

    return make


@pytest.fixture
def three_passages(tmp_path, monkeypatch):
    """(papers, db, events): events(call, con) is judge_events over three supporting passages,
    with Claude asked one passage at a time."""
    papers, db = corpus(tmp_path, *(REC | {"pmid": n} for n in (111, 222, 333)))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("doculib.judge.claude_iter", partial(claude_iter, workers=1))

    def events(call, con):
        return judge_events("Is DnaN a target?", "personal", con=con,
                            search_fn=lambda q, e, n: hits_on(111, 222, 333), http=keeping_jev(),
                            call=call, db_path=db, root=papers)

    return papers, db, events
