import json
import re

import httpx
import pytest
from conftest import REC, FakeClaude, answer, corpus, hits_on, jev_reply
from fastapi.testclient import TestClient

from doculib import cli

ASK = "Is DnaN a target in non-replicating M. tuberculosis?"
INFO = {"input_tokens": 1000, "output_tokens": 100, "served_by": "claude-opus-5-5",
        "stop_reason": "end_turn", "refusal": None}


@pytest.fixture
def app(claims_app, tmp_path):
    """make(**kw): the claims app over PMID111, which Jev keeps, and PMID222, which it drops."""
    (tmp_path / "two").mkdir()
    papers, db = corpus(tmp_path / "two", REC, REC | {"pmid": 222, "title": "Dropped."})
    jev = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(
        200, json=jev_reply(0.01 if b"Dropped." in r.content else 0.9))))
    return lambda **kw: claims_app(**{"search_fn": lambda q, e, n: hits_on(111, 222),
                                      "db_path": db, "root": papers, "http": jev} | kw)


def run(app, *argv: str) -> int:
    return cli.main(list(argv), client=TestClient(app))


def test_support_prints_the_evidence_and_what_it_cost(app, capsys):
    assert run(app(), "support", ASK) == 0
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert "Supporting (1)" in lines and "    > Two." in lines
    assert "- PMID111 (2021) [own_data, strong] A title." in lines
    assert any(line.startswith("this ask $") for line in lines)
    assert ("1 passage was dropped by the Jev gate at 0.67. That threshold has not been"
            " hand-checked yet.") in lines
    assert "typed:" in err and "2 retrieved, 1 dropped by the gate, 1 to judge" in err
    assert "typed:" not in out


def test_support_json_is_the_api_response(app, capsys):
    assert run(app(), "support", ASK, "--json") == 0
    assert json.loads(capsys.readouterr().out)["object"] == "claim_evidence"


def test_summarize_streams_the_summary_and_lists_its_sources(app, capsys):
    calls = []

    def stream_call(p):
        calls.append(p)
        yield from ("Supported by ", "[1].", INFO)

    assert run(app(stream_call=stream_call), "summarize", ASK) == 0
    out, err = capsys.readouterr()
    assert out.startswith("Supported by [1].\n\n[1] PMID111 (2021) A title.\n")
    assert re.search(r"^evidence \$\d+\.\d{4} · summary \$0\.\d{4}$", out, re.MULTILINE)
    assert "typed:" in err
    sent = calls[0]["messages"][0]["content"]
    assert '<source n="1" side="supports">' in sent and "text: Two." in sent


def _item(paper_id, **kw):
    return {"evidence": "E.", "context": None, "evidence_kind": "own_data", "reason": "why",
            "paper": {"id": paper_id, "title": "T", "authors": ["A", "B"], "journal": "J",
                      "year": 2020, "design": "rct", "is_retracted": False}} | kw


def test_sources_are_numbered_and_cut_as_the_page_does():
    answer = {"supports": [_item("P1"), _item("P1", evidence="later"),
                           _item("P2", evidence=None)],
              "refutes": [_item("P1", evidence=None, context=["x" * 3000, "y" * 3000])],
              "near_misses": [_item(f"N{i}") for i in range(50)]}
    sent = [s for s, _ in cli.sources(answer)]
    assert [s["n"] for s in sent[:3]] == [1, 3, 4] and (len(sent), sent[-1]["n"]) == (39, 40)
    assert sent[0] == {"n": 1, "side": "supports", "text": "E.", "title": "T",
                       "authors": "A et al.", "journal": "J", "year": 2020, "design": "rct",
                       "evidence_kind": "own_data", "reason": None, "retracted": False}
    assert sent[1]["text"] == "x" * 3000 + " " + "y" * 999 and sent[1]["side"] == "refutes"
    assert (sent[2]["side"], sent[2]["reason"]) == ("near_misses", "why")


def test_search_and_paper_print_what_the_api_returns(app, capsys):
    a = app()
    assert run(a, "search", "dnan") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["0.500  PMID111:2-4  Abstract  A title.", "    BACKGROUND: One."]
    assert run(a, "search", "dnan", "--json") == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["passage_id"] == "PMID111:2-4"
    assert run(a, "paper", "PMID111") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "PMID111  A title." and "    3  Two." in lines
    assert run(a, "paper", "PMC404") == 1
    assert capsys.readouterr().err == "Not Found\n"


def test_a_refused_claim_exits_1_with_the_reason(app, capsys):
    assert run(app(call=FakeClaude(answer, refusal="bio")), "support", ASK) == 1
    out, err = capsys.readouterr()
    assert out == "" and "Claude declined to read the claim" in err
    assert run(app(), "support", "ab") == 1
    assert "at least 3 characters" in capsys.readouterr().err


def test_a_stream_cut_short_exits_1(capsys):
    cut = httpx.MockTransport(lambda r: httpx.Response(
        200, text='{"event": "claim", "typed_claim": {"claim": "x"}}\n{"event": "prov'))
    assert cli.main(["support", ASK], client=httpx.Client(base_url="http://x", transport=cut)) == 1
    assert capsys.readouterr().err.endswith(
        "the connection dropped before the answer was complete\n")


def test_no_server_exits_2(capsys):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    client = httpx.Client(base_url="http://127.0.0.1:9", transport=httpx.MockTransport(refuse))
    assert cli.main(["--url", "http://127.0.0.1:9", "search", "x"], client=client) == 2
    assert capsys.readouterr().err == (
        'no doculib server at http://127.0.0.1:9; start one with "doculib serve"\n')
