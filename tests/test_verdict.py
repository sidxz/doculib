import json
from dataclasses import replace

import pytest
from conftest import CLAIM, HIT, FakeClaude

from doculib.config import NEIGHBOUR
from doculib.decisions import open_decisions
from doculib.retrieve import candidates
from doculib.verdict import (
    Checked,
    Refusal,
    Verdict,
    check,
    claude_all,
    evidence_text,
    route,
    user_text,
    verdict_params,
)

VERDICT = {"label": "refutes", "evidence_lines": [3], "entity_match": "yes",
           "organism_match": "yes", "condition_match": "yes", "passage_entity": "DnaE1",
           "passage_organism": "M. smegmatis", "evidence_kind": "own_data", "strength": "strong",
           "note": "x"}


@pytest.fixture
def cand(tiny_corpus):
    papers, db = tiny_corpus
    return candidates([HIT], "personal", db, papers)[0]


def test_evidence_is_sliced_from_the_passage_and_stray_numbers_are_dropped(cand):
    ch = check(json.dumps(VERDICT | {"evidence_lines": [3, 9, 4, 3]}), CLAIM, cand)
    assert (ch.evidence, ch.dropped_lines) == ([3, 4], [9])
    assert evidence_text(ch, cand) == ["Two.", "RESULTS: Three."]


@pytest.mark.parametrize("label,checks,want", [
    ("neutral", ("no", "no", "no"), ("neutral", False, None)),
    ("refutes", ("yes", "yes", "no"), ("near_misses", False, "condition not met or excluded")),
    ("supports", ("no", "no", "yes"),
     ("near_misses", False, "different gene or compound (DnaE1); different organism (M. smegmatis)")),
    ("supports", ("yes", "not_stated", "yes"), ("supports", True, None)),
    ("refutes", ("yes", "yes", "yes"), ("refutes", False, None)),
])
def test_route_follows_the_three_checks(label, checks, want):
    v = Verdict(**VERDICT | {"label": label, "entity_match": checks[0],
                             "organism_match": checks[1], "condition_match": checks[2]})
    r = route(v)
    assert (r.bucket, r.flagged, r.reason) == want


def test_a_claim_with_no_organism_makes_the_organism_check_not_stated(cand):
    no_organism = CLAIM.model_copy(update={"organism": None})
    ch = check(json.dumps(VERDICT | {"organism_match": "no"}), no_organism, cand)
    assert ch.verdict.organism_match == "not_stated" and route(ch.verdict).bucket == "refutes"


def test_the_prompt_numbers_each_line_and_carries_the_definition_and_exclusion(cand):
    t, p = user_text(CLAIM, cand), verdict_params(CLAIM, cand, "claude-opus-5-5")
    assert "[2] BACKGROUND: One." in t and "[4] RESULTS: Three." in t
    assert "EXCLUSIONS: caseum or a caseum surrogate" in t and NEIGHBOUR in p["system"]
    assert p["output_config"]["effort"] == "high" and p["messages"][0]["content"] == t


def test_a_refusal_is_cached_and_a_bad_answer_is_not(tiny_corpus, cand):
    con = open_decisions(tiny_corpus[1])
    refuser = FakeClaude(lambda p: None, refusal="bio")
    for _ in range(2):
        assert claude_all(con, refuser, CLAIM, [cand], "claude-opus-5-5") == {
            "PMID111:2-4": Refusal("bio")}
    assert len(refuser.calls) == 1
    bad = FakeClaude(lambda p: '{"label": "maybe"}')
    assert claude_all(con, bad, CLAIM, [cand], "claude-haiku-5-5") == {"PMID111:2-4": None}
    assert con.execute("SELECT count(*) FROM decisions").fetchone()[0] == 1


def test_verdicts_are_reused_until_the_passage_text_changes(tiny_corpus, cand):
    con = open_decisions(tiny_corpus[1])
    fake = FakeClaude(lambda p: json.dumps(VERDICT))
    first = claude_all(con, fake, CLAIM, [cand], "claude-opus-5-5")["PMID111:2-4"]
    assert isinstance(first, Checked) and first.evidence == [3]
    assert claude_all(con, fake, CLAIM, [cand], "claude-opus-5-5")["PMID111:2-4"] == first
    assert len(fake.calls) == 1
    claude_all(con, fake, CLAIM, [replace(cand, sha="changed")], "claude-opus-5-5")
    assert len(fake.calls) == 2
    claude_all(con, fake, CLAIM, [cand], "claude-opus-5-5", use_cache=False)  # latency runs
    assert len(fake.calls) == 3
    assert con.execute("SELECT count(*) FROM decisions").fetchone()[0] == 2
