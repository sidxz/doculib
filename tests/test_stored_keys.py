"""The keys the store is indexed on, pinned to the values today's data was written with: a change
here makes every cached decision miss and every passage look edited."""

import json

from conftest import CLAIM

from doculib import claims, jev, meta, reread, review, summary, verdict
from doculib.claims import claim_sha
from doculib.decisions import sha


def test_a_passage_sha_is_unchanged(tiny_corpus):
    _papers, db = tiny_corpus
    passages = db.papers.find_one({"_id": "PMID111"})["passages"]
    assert [p["sha"] for p in passages] == ["a107c311ece440b6"]


def test_a_claim_sha_is_unchanged():
    assert claim_sha(CLAIM) == "abf22c7ef2d9f537"


def test_every_prompt_sha_is_unchanged():  # a prompt's text is part of its decisions' key
    m = "claude-opus-5-5"
    assert {
        "claim": claims.claim_prompt_sha(m),
        "verdict": verdict.prompt_sha(m),
        "reread": reread.reread_prompt_sha(m),
        "review": review.prompt_sha("gpt-6.2-sol", True),
        "summary": summary.prompt_sha(m, "medium"),
        "jev": jev.JEV_PROMPT_SHA,
        "design": sha(json.dumps(meta.DESIGN_QUESTION, sort_keys=True)),
    } == {
        "claim": "92f1f3053601cc60",
        "verdict": "ede802fed06e431e",
        "reread": "28028990b00eec82",
        "review": "c2ba4d40ad70efd9",
        "summary": "e5320d86f6ff17a2",
        "jev": "89931cf0afba5063",
        "design": "8f700d058165d600",
    }
