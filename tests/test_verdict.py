import json
import threading
import time
from dataclasses import astuple, replace

import pytest
from conftest import CLAIM, HIT, FakeClaude

from doculib.claims import claim_sha
from doculib.config import NEIGHBOUR
from doculib.decisions import get
from doculib.llm import KeyRefused
from doculib.retrieve import candidates
from doculib.verdict import (
    Checked,
    Refusal,
    Verdict,
    check,
    claude_all,
    claude_iter,
    evidence_text,
    route,
    user_text,
    verdict_key,
    verdict_params,
)

OPUS = "claude-opus-5-5"
VERDICT = {
    "label": "refutes",
    "evidence_lines": [3],
    "entity_match": "yes",
    "organism_match": "yes",
    "condition_match": "yes",
    "passage_entity": "DnaE1",
    "passage_organism": "M. smegmatis",
    "evidence_kind": "own_data",
    "strength": "strong",
    "note": "x",
}


@pytest.fixture
def cand(tiny_corpus):
    papers, db = tiny_corpus
    return candidates([HIT], "personal", db, papers)[0]


def test_evidence_is_sliced_from_the_passage_and_stray_numbers_are_dropped(cand):
    ch = check(json.dumps(VERDICT | {"evidence_lines": [3, 9, 4, 3]}), CLAIM, cand)
    assert (ch.evidence, ch.dropped_lines) == ([3, 4], [9])
    assert evidence_text(ch, cand) == ["Two.", "RESULTS: Three."]


@pytest.mark.parametrize(
    "label,checks,want",
    [
        ("neutral", ("no", "no", "no"), ("neutral", False, None)),
        ("refutes", ("yes", "yes", "no"), ("near_misses", False, "condition not met or excluded")),
        (
            "supports",
            ("no", "no", "yes"),
            (
                "near_misses",
                False,
                "different gene or compound (DnaE1); different organism (M. smegmatis)",
            ),
        ),
        ("supports", ("yes", "not_stated", "yes"), ("supports", True, None)),
        ("refutes", ("yes", "yes", "yes"), ("refutes", False, None)),
    ],
)
def test_route_follows_the_three_checks(label, checks, want):
    v = Verdict(
        **VERDICT
        | {
            "label": label,
            "entity_match": checks[0],
            "organism_match": checks[1],
            "condition_match": checks[2],
        }
    )
    r = route(v)
    assert (r.bucket, r.flagged, r.reason) == want


@pytest.mark.parametrize(
    "checks,named,want",
    [
        (("yes", "not_stated", "yes"), {"organism_named": False}, ("supports", False, None)),
        (("yes", "not_stated", "yes"), {"organism_named": True}, ("supports", True, None)),
        (("yes", "not_stated", "yes"), {}, ("supports", True, None)),
        (("not_stated", "not_stated", "yes"), {"organism_named": False}, ("supports", True, None)),
        (("yes", "yes", "not_stated"), {"organism_named": False}, ("supports", True, None)),
        (("yes", "no", "yes"), {"organism_named": False}, ("supports", False, None)),
        (
            ("yes", "no", "yes"),
            {"organism_named": True},
            ("near_misses", False, "different organism (M. smegmatis)"),
        ),
    ],
)
def test_the_organism_is_checked_only_when_the_claim_names_one(checks, named, want):
    v = Verdict(
        **VERDICT
        | {
            "label": "supports",
            "entity_match": checks[0],
            "organism_match": checks[1],
            "condition_match": checks[2],
        }
    )
    r = route(v, **named)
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
    db = tiny_corpus[1]
    refuser = FakeClaude(lambda p: None, refusal="bio")
    for _ in range(2):
        assert claude_all(db, refuser, CLAIM, [cand], "claude-opus-5-5") == {
            "PMID111:2-4": Refusal("bio")
        }
    assert len(refuser.calls) == 1
    bad = FakeClaude(lambda p: '{"label": "maybe"}')
    assert claude_all(db, bad, CLAIM, [cand], "claude-haiku-5-5") == {"PMID111:2-4": None}
    assert db.decisions.count_documents({}) == 1


def test_a_refusal_marked_not_to_keep_is_not_stored_but_is_recorded(tiny_corpus, cand):
    db = tiny_corpus[1]
    refuser = FakeClaude(lambda p: None, refusal="cyber")
    inner = refuser.__call__
    call = lambda p: (lambda r: (r[0], r[1] | {"keep_refusal": False}))(inner(p))  # noqa: E731
    assert claude_all(db, call, CLAIM, [cand], OPUS) == {"PMID111:2-4": Refusal("cyber")}
    assert db.decisions.count_documents({}) == 0 and db.calls.count_documents({}) == 1


def test_verdicts_are_reused_until_the_passage_text_changes(tiny_corpus, cand):
    db = tiny_corpus[1]
    fake = FakeClaude(lambda p: json.dumps(VERDICT))
    first = claude_all(db, fake, CLAIM, [cand], "claude-opus-5-5")["PMID111:2-4"]
    assert isinstance(first, Checked) and first.evidence == [3]
    assert claude_all(db, fake, CLAIM, [cand], "claude-opus-5-5")["PMID111:2-4"] == first
    assert len(fake.calls) == 1
    claude_all(db, fake, CLAIM, [replace(cand, sha="changed")], "claude-opus-5-5")
    assert len(fake.calls) == 2
    claude_all(db, fake, CLAIM, [cand], "claude-opus-5-5", use_cache=False)  # latency runs
    assert len(fake.calls) == 3
    assert db.decisions.count_documents({}) == 2
    assert db.calls.count_documents({}) == 3  # each one paid for


CUT_OFF = {
    "input_tokens": 1000,
    "output_tokens": 500,
    "served_by": OPUS,
    "stop_reason": "max_tokens",
    "refusal": None,
}  # $0.014 at Opus's price


def recorded(db) -> list[tuple]:
    return [(c["stage"], c["outcome"], c["cost_usd"]) for c in db.calls.find().sort("_id")]


def test_a_cut_off_verdict_is_recorded_and_asked_again(tiny_corpus, cand):
    db, asked = tiny_corpus[1], []

    def cut_off(p):
        asked.append(p)
        return None, CUT_OFF

    assert claude_all(db, cut_off, CLAIM, [cand], OPUS) == {"PMID111:2-4": None}
    assert db.decisions.count_documents({}) == 0
    assert recorded(db) == [("claude", "cut_off", pytest.approx(0.014))]
    row = tuple(db.calls.find_one({}, {"_id": 0}).values())
    assert row[:9] == (*astuple(verdict_key(OPUS, claim_sha(CLAIM), cand)), OPUS, 1000, 500)
    claude_all(db, cut_off, CLAIM, [cand], OPUS)
    assert len(asked) == 2 and len(recorded(db)) == 2


def test_a_malformed_verdict_is_recorded(tiny_corpus, cand):
    db = tiny_corpus[1]
    bad = FakeClaude(lambda p: '{"label": "maybe"}')
    assert claude_all(db, bad, CLAIM, [cand], OPUS) == {"PMID111:2-4": None}
    assert recorded(db) == [("claude", "malformed", pytest.approx(0.0014))]
    assert db.decisions.count_documents({}) == 0


def test_a_refusal_and_an_answer_are_recorded(tiny_corpus, cand):
    db = tiny_corpus[1]
    claude_all(db, FakeClaude(lambda p: None, refusal="bio"), CLAIM, [cand], OPUS)
    claude_all(db, FakeClaude(lambda p: json.dumps(VERDICT)), CLAIM, [cand], OPUS, refresh=True)
    assert recorded(db) == [
        ("claude", "refused", pytest.approx(0.0014)),
        ("claude", "answer", pytest.approx(0.0014)),
    ]


def test_an_exception_records_nothing(tiny_corpus, cand):
    db = tiny_corpus[1]

    def down(p):
        raise ConnectionError("no reply, so no usage to price")

    assert claude_all(db, down, CLAIM, [cand], OPUS) == {"PMID111:2-4": None}
    assert recorded(db) == []


def _three(cand):
    """The tiny corpus's candidate and two more, told apart by their first line."""
    return [cand] + [
        replace(cand, passage_id=f"PMID111:{n}", lines=[f"Line {n}.", "Two.", "x"])
        for n in ("b", "c")
    ]


def test_verdicts_arrive_as_they_complete_and_are_stored_first(tiny_corpus, cand):
    db, (first, second, _) = tiny_corpus[1], _three(cand)
    release = threading.Event()

    def answer(p):  # the first candidate's call is still running when the second's lands
        if "Line b." not in p["messages"][0]["content"]:
            assert release.wait(5)
        return json.dumps(VERDICT)

    stream = claude_iter(db, FakeClaude(answer), CLAIM, [first, second], OPUS)
    c, result = next(stream)
    assert c is second and isinstance(result, Checked)
    assert get(db, verdict_key(OPUS, claim_sha(CLAIM), second)) is not None
    release.set()
    c, result = next(stream)
    assert c is first and isinstance(result, Checked)
    assert get(db, verdict_key(OPUS, claim_sha(CLAIM), first)) is not None


def test_closing_the_stream_keeps_what_was_paid_for(tiny_corpus, cand):
    db, cands = tiny_corpus[1], _three(cand)

    def answer(p):  # every call after the first is still running when the consumer closes
        if "Line " in p["messages"][0]["content"]:
            time.sleep(0.2)
        return json.dumps(VERDICT)

    fake = FakeClaude(answer)
    stream = claude_iter(db, fake, CLAIM, cands, OPUS, workers=1)
    assert next(stream)[0] is cands[0]
    stream.close()
    assert get(db, verdict_key(OPUS, claim_sha(CLAIM), cands[0])) is not None
    assert len(fake.calls) <= 2
    assert db.decisions.count_documents({}) == len(fake.calls)


def test_a_refused_key_stops_the_verdicts_and_keeps_what_was_paid_for(tiny_corpus, cand):
    db, cands = tiny_corpus[1], _three(cand)

    def answer(p):  # the first passage's call is answered, last; the others' key is refused
        if "Line " in p["messages"][0]["content"]:
            raise KeyRefused("openrouter", 401)
        time.sleep(0.2)
        return json.dumps(VERDICT)

    with pytest.raises(KeyRefused, match="OpenRouter refused your key"):
        claude_all(db, FakeClaude(answer), CLAIM, cands, OPUS, workers=3)
    assert get(db, verdict_key(OPUS, claim_sha(CLAIM), cands[0])) is not None
