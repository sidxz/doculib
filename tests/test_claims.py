from types import SimpleNamespace as NS

import pytest
from conftest import CLAIM, FakeClaude, mongo_db

from doculib import summary, verdict
from doculib.claims import (
    ClaimError,
    claim_key,
    claim_prompt_sha,
    claim_sha,
    parse_claim,
    search_query,
)
from doculib.decisions import get, put
from doculib.llm import cost, read_message

TEXT = (
    "Has an inhibitor of DnaN shown activity against mTB in a non-replicating assay"
    " (other than caseum)?"
)


def test_the_opus_claim_prompt_sha_is_unchanged():
    # the shas Opus's answers are stored under in the workstation's database
    # the claim prompt became v4 on 2026-12-06 (sha 92f1f3053601cc60). Before that all three
    # changed on 2026-12-05 when the examples taken from the evaluation claims were
    # replaced by the rules they stood for, each with its reason. Claims, verdicts and summaries
    # stored before it keep the old shas and are asked again; the experiment's reference
    # verdicts belong to cad1555345f43489 (the claim prompt of that time).
    assert claim_prompt_sha("claude-opus-5-5") == "92f1f3053601cc60"
    assert verdict.prompt_sha("claude-opus-5-5") == "ede802fed06e431e"
    assert summary.PROMPT_SHA == "e5320d86f6ff17a2"


def test_a_question_is_parsed_once_then_served_from_the_cache(tmp_path):
    db = mongo_db(tmp_path)
    fake = FakeClaude(lambda p: CLAIM.model_dump_json())
    assert parse_claim(db, fake, TEXT) == CLAIM
    assert parse_claim(db, fake, "  " + TEXT) == CLAIM
    assert len(fake.calls) == 1
    p = fake.calls[0]
    assert p["model"] == "claude-opus-5-5" and TEXT in p["messages"][0]["content"]
    assert p["output_config"]["format"]["schema"]["additionalProperties"] is False
    row = db.decisions.find_one()["response"]
    assert row["text"] == TEXT and row["claim_sha"] == claim_sha(CLAIM)


def test_a_malformed_answer_is_not_cached(tmp_path):
    db = mongo_db(tmp_path)
    with pytest.raises(ClaimError):
        parse_claim(db, FakeClaude(lambda p: '{"claim": "x"}'), "Is BioA essential?")
    assert db.decisions.count_documents({}) == 0


def test_a_refused_claim_is_not_cached(tmp_path):
    db = mongo_db(tmp_path)
    refuser = FakeClaude(lambda p: None, refusal="bio")
    with pytest.raises(ClaimError, match="refused"):
        parse_claim(db, refuser, "Is DnaN essential?")
    assert db.decisions.count_documents({}) == 0
    assert [c["outcome"] for c in db.calls.find()] == ["refused"]
    assert (
        parse_claim(db, FakeClaude(lambda p: CLAIM.model_dump_json()), "Is DnaN essential?")
        == CLAIM
    )


def test_a_stored_refusal_is_asked_again(tmp_path):
    db = mongo_db(tmp_path)
    put(db, claim_key("Is DnaN essential?"), {"refused": "bio"}, 1.0, 0.1)
    fake = FakeClaude(lambda p: CLAIM.model_dump_json())
    assert parse_claim(db, fake, "Is DnaN essential?") == CLAIM
    assert len(fake.calls) == 1
    assert "claim" in db.decisions.find_one()["response"]


def test_a_claim_typing_call_is_recorded(tmp_path):
    db = mongo_db(tmp_path)
    parse_claim(db, FakeClaude(lambda p: CLAIM.model_dump_json()), "Is DnaN essential?")
    with pytest.raises(ClaimError, match="refused"):
        parse_claim(db, FakeClaude(lambda p: None, refusal="bio"), "Is BioA essential?")
    cut = {
        "input_tokens": 1000,
        "output_tokens": 500,
        "served_by": "claude-opus-5-5",
        "stop_reason": "max_tokens",
        "refusal": None,
    }
    with pytest.raises(ClaimError, match="max_tokens"):
        parse_claim(db, lambda p: (None, cut), "Is DnaE1 essential?")
    with pytest.raises(ClaimError, match="malformed"):
        parse_claim(db, FakeClaude(lambda p: '{"claim": "x"}'), "Is BioB essential?")
    assert [(c["stage"], c["outcome"], c["cost_usd"]) for c in db.calls.find().sort("_id")] == [
        ("claim", "answer", pytest.approx(0.0014)),
        ("claim", "refused", pytest.approx(0.0014)),
        ("claim", "cut_off", pytest.approx(0.014)),
        ("claim", "malformed", pytest.approx(0.0014)),
    ]


def test_search_query_adds_each_synonym_once():
    q = search_query(CLAIM)
    assert q.startswith(CLAIM.claim) and q.count("Rv0002") == 1 and q.count("DnaN") == 1


def _msg(stop_reason, content, stop_details=None, **usage):
    return NS(
        stop_reason=stop_reason,
        content=content,
        stop_details=stop_details,
        model="claude-opus-5-5",
        usage=NS(input_tokens=10, output_tokens=5, **usage),
    )


def test_read_message_reads_refusals_and_the_text_after_a_fallback():
    think, text = NS(type="thinking"), lambda t: NS(type="text", text=t)
    assert read_message(_msg("end_turn", [think, text('{"a": 1}')]))[0] == '{"a": 1}'
    t, info = read_message(_msg("refusal", [], NS(category="bio", explanation="x")))
    assert t is None and info["refusal"] == "bio"
    assert read_message(_msg("refusal", [], None))[1]["refusal"] == "unknown"
    assert read_message(_msg("max_tokens", [text('{"a"')])) == (
        None,
        read_message(_msg("max_tokens", [text('{"a"')]))[1],
    )
    rescued = _msg("end_turn", [text('{"part'), NS(type="fallback"), text('{"b": 2}')])
    assert read_message(rescued)[0] == '{"b": 2}'


def test_read_message_lists_each_attempt_of_a_fallback():
    tries = [
        NS(type="message", model="claude-opus-5-5", input_tokens=2000, output_tokens=0),
        NS(type="message", model="claude-opus-5", input_tokens=2000, output_tokens=200),
    ]
    assert read_message(_msg("end_turn", [], iterations=tries))[1]["attempts"] == [
        ("claude-opus-5-5", 2000, 0),
        ("claude-opus-5", 2000, 200),
    ]
    assert read_message(_msg("end_turn", []))[1]["attempts"] == []


def test_a_fallback_reply_is_priced_per_attempt():
    info = {
        "input_tokens": 2000,
        "output_tokens": 200,
        "served_by": "claude-opus-5",
        "attempts": [("claude-opus-5-5", 2000, 0), ("claude-opus-5", 2000, 200)],
    }
    assert cost("claude-opus-5-5", info) == pytest.approx(0.008 + 0.010 + 0.005)
    assert cost("claude-opus-5-5", info, batch=True) == pytest.approx(0.0115)
    plain = {"input_tokens": 1000, "output_tokens": 100, "served_by": "claude-opus-5-5"}
    assert cost("claude-opus-5-5", plain) == pytest.approx(0.006)
    assert cost("claude-opus-5-5", plain | {"served_by": "claude-opus-5"}) == pytest.approx(0.0075)


def test_a_rescue_by_opus_4_8_is_priced_as_opus_4_8():
    info = {"input_tokens": 1000, "output_tokens": 100, "served_by": "claude-opus-4-8"}
    assert cost("claude-opus-5-5", info) == pytest.approx(0.0075)


def test_an_unpriced_model_costs_the_dearest_row_and_is_warned_of_once(caplog):
    info = {"input_tokens": 1000, "output_tokens": 100, "served_by": "claude-unpriced-test"}
    dearest = 0.012  # gpt-6.2-astra's $8 / $40 per 1M
    assert (
        cost("claude-haiku-5-5", info) == cost("claude-haiku-5-5", info) == pytest.approx(dearest)
    )
    warned = [r for r in caplog.records if r.name == "doculib.llm" and r.levelname == "WARNING"]
    assert len(warned) == 1 and "claude-unpriced-test" in warned[0].getMessage()


@pytest.mark.parametrize("served", [None, ""])
def test_a_reply_that_names_no_model_is_priced_as_the_asked_one(served):
    info = {"input_tokens": 1000, "output_tokens": 100, "served_by": served}
    assert cost("claude-haiku-5-5", info) == pytest.approx(0.00015)


def test_claim_key_is_the_key_parse_claim_stores_under(tmp_path):
    db = mongo_db(tmp_path)
    parse_claim(db, FakeClaude(lambda p: CLAIM.model_dump_json()), TEXT)
    assert get(db, claim_key("  " + TEXT))["response"]["claim"] == CLAIM.model_dump()
