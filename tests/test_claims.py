import json
from types import SimpleNamespace as NS

import pytest
from conftest import CLAIM, FakeClaude

from doculib.claims import ClaimError, claim_sha, parse_claim, search_query
from doculib.decisions import open_decisions
from doculib.llm import read_message

TEXT = ("Has an inhibitor of DnaN shown activity against mTB in a non-replicating assay"
        " (other than caseum)?")


def test_a_question_is_parsed_once_then_served_from_the_cache(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    fake = FakeClaude(lambda p: CLAIM.model_dump_json())
    assert parse_claim(con, fake, TEXT) == CLAIM
    assert parse_claim(con, fake, "  " + TEXT) == CLAIM
    assert len(fake.calls) == 1
    p = fake.calls[0]
    assert p["model"] == "claude-opus-5-5" and TEXT in p["messages"][0]["content"]
    assert p["output_config"]["format"]["schema"]["additionalProperties"] is False
    row = json.loads(con.execute("SELECT response FROM decisions").fetchone()[0])
    assert row["text"] == TEXT and row["claim_sha"] == claim_sha(CLAIM)


def test_a_refusal_is_remembered_and_a_malformed_answer_is_not(tmp_path):
    con = open_decisions(tmp_path / "c.sqlite")
    refuser = FakeClaude(lambda p: None, refusal="bio")
    for _ in range(2):
        with pytest.raises(ClaimError):
            parse_claim(con, refuser, "Is DnaN essential?")
    assert len(refuser.calls) == 1
    with pytest.raises(ClaimError):
        parse_claim(con, FakeClaude(lambda p: '{"claim": "x"}'), "Is BioA essential?")
    assert con.execute("SELECT count(*) FROM decisions").fetchone()[0] == 1


def test_search_query_adds_each_synonym_once():
    q = search_query(CLAIM)
    assert q.startswith(CLAIM.claim) and q.count("Rv0002") == 1 and q.count("DnaN") == 1


def _msg(stop_reason, content, stop_details=None):
    return NS(stop_reason=stop_reason, content=content, stop_details=stop_details,
              model="claude-opus-5-5", usage=NS(input_tokens=10, output_tokens=5))


def test_read_message_reads_refusals_and_the_text_after_a_fallback():
    think, text = NS(type="thinking"), lambda t: NS(type="text", text=t)
    assert read_message(_msg("end_turn", [think, text('{"a": 1}')]))[0] == '{"a": 1}'
    t, info = read_message(_msg("refusal", [], NS(category="bio", explanation="x")))
    assert t is None and info["refusal"] == "bio"
    assert read_message(_msg("refusal", [], None))[1]["refusal"] == "unknown"
    assert read_message(_msg("max_tokens", [text('{"a"')])) == (None, read_message(
        _msg("max_tokens", [text('{"a"')]))[1])
    rescued = _msg("end_turn", [text('{"part'), NS(type="fallback"), text('{"b": 2}')])
    assert read_message(rescued)[0] == '{"b": 2}'
