import json
from dataclasses import replace

import pytest
from conftest import BODY_HIT, CLAIM

from doculib.reread import (
    check_reread,
    needs_reread,
    paper_text,
    read_paper,
    reread_key,
    reread_params,
)
from doculib.retrieve import candidates
from doculib.verdict import (
    Checked,
    Refusal,
    Verdict,
    VerdictError,
    answer_record,
    check,
    read_record,
)

OPUS = "claude-opus-5-5"
VERDICT = {
    "label": "supports",
    "evidence_lines": [6],
    "entity_match": "yes",
    "organism_match": "yes",
    "condition_match": "yes",
    "passage_entity": "griselimycin",
    "passage_organism": "M. tuberculosis",
    "evidence_kind": "own_data",
    "strength": "strong",
    "note": "x",
}
INFO = {"input_tokens": 1, "output_tokens": 1, "served_by": OPUS}


@pytest.fixture
def body(full_corpus):
    """(the Results passage of PMC999 as a candidate, PMC999 read whole)."""
    papers, db = full_corpus
    return candidates([BODY_HIT], "personal", db, papers)[0], read_paper("PMC999", papers)


def test_the_paper_is_numbered_as_its_passages_are_with_its_section_headings(body):
    cand, paper = body
    text = paper_text(paper).split("\n")
    assert len(paper.lines) == 15
    assert text[:4] == [
        "[1] Griselimycin kills M. tuberculosis",
        "## Abstract",
        "[2] Background: DnaN is the sliding clamp.",
        "[3] Results: Griselimycin binds DnaN.",
    ]
    assert f"[6] {cand.lines[0]}" in text and f"[7] {cand.lines[1]}" in text
    at = text.index("## Appendix A")
    assert text[at + 1 : at + 3] == ["[8] Extra methods.", "## Results > MIC determination"]
    assert text.count("## Abstract") == 1  # printed where a section starts, not per block


def test_the_reread_sends_the_passage_and_then_the_whole_paper(body):
    cand, paper = body
    p = reread_params(CLAIM, cand, paper, OPUS)
    user = p["messages"][0]["content"]
    assert (
        user.index("[6] The MIC was") < user.index("WHOLE PAPER") < user.index("[8] Extra methods.")
    )
    assert p["output_config"]["format"]["schema"]["title"] == "RereadVerdict"
    assert "never from another experiment" in p["system"]


def test_context_lines_outside_the_paper_or_inside_the_passage_are_dropped(body):
    cand, paper = body
    ch = check_reread(
        json.dumps(VERDICT | {"context_lines": [8, 99, 0, 8, 2, 6]}), CLAIM, cand, len(paper.lines)
    )
    assert (ch.context, ch.evidence) == ([2, 8], [6])  # 6 is the passage's own line


@pytest.mark.parametrize("lines", [[8], []])
def test_a_support_with_no_evidence_inside_the_passage_is_kept_to_be_counted_failed(body, lines):
    ch = check_reread(
        json.dumps(VERDICT | {"evidence_lines": lines, "context_lines": [8]}), CLAIM, body[0], 15
    )
    assert ch.evidence == []  # stored, so a second ask answers the same; the judge fails it


def test_a_malformed_reread_raises(body):
    with pytest.raises(VerdictError):
        check_reread(json.dumps(VERDICT), CLAIM, body[0], 15)  # no context_lines


def test_a_neutral_reread_needs_no_evidence(body):
    ch = check_reread(
        json.dumps(VERDICT | {"label": "neutral", "evidence_lines": [], "context_lines": []}),
        CLAIM,
        body[0],
        15,
    )
    assert (ch.verdict.label, ch.context) == ("neutral", [])


@pytest.mark.parametrize(
    "change,named,full,want",
    [
        ({"condition_match": "not_stated"}, True, True, True),
        ({"organism_match": "not_stated"}, True, True, True),
        ({"organism_match": "not_stated"}, False, True, False),  # a claim naming none checks none
        ({"evidence_lines": []}, True, True, False),  # flagged only for no evidence sentence
        ({"condition_match": "not_stated", "entity_match": "no"}, True, True, False),  # near miss
        ({"label": "neutral", "condition_match": "not_stated"}, True, True, False),
        ({"condition_match": "not_stated"}, True, False, False),  # an abstract-only paper
        ({}, True, True, False),
    ],
)
def test_only_a_passage_flagged_for_an_unstated_check_is_reread(body, change, named, full, want):
    cand = replace(body[0], paper=body[0].paper | {"has_fulltext": full})
    v = Verdict(**VERDICT | change)
    assert needs_reread(cand, Checked(v, v.evidence_lines, []), named) is want


def test_a_failed_or_refused_verdict_is_not_reread(body):
    assert not needs_reread(body[0], None, True)
    assert not needs_reread(body[0], Refusal("bio"), True)


def test_a_rereads_context_is_stored_and_a_verdicts_record_is_unchanged(body):
    cand = body[0]
    ch = check_reread(json.dumps(VERDICT | {"context_lines": [8]}), CLAIM, cand, 15)
    assert read_record(answer_record(ch, INFO)) == ch
    plain = check(json.dumps(VERDICT), CLAIM, cand)
    rec = answer_record(plain, INFO)
    assert "context_lines" not in rec and read_record(rec) == plain


def test_a_rereads_key_is_its_own_stage_and_follows_the_paper(body):
    cand, paper = body
    k = reread_key(OPUS, "c", cand, paper.sha)
    assert (k.stage, k.passage_id, k.passage_sha) == ("reread", "PMC999:6-7", paper.sha)
    assert reread_key(OPUS, "c", cand, "other") != k
