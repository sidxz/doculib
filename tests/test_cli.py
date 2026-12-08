import json
import re

import httpx
import pytest
from conftest import REC, FakeClaude, answer, corpus, hits_on, jev_reply
from fastapi.testclient import TestClient

from doculib import cli

ASK = "Is DnaN a target in non-replicating M. tuberculosis?"
INFO = {
    "input_tokens": 1000,
    "output_tokens": 100,
    "served_by": "claude-opus-5-5",
    "stop_reason": "end_turn",
    "refusal": None,
}
CLAIM_LINE = '{"event": "claim", "typed_claim": {"claim": "x"}}\n'


@pytest.fixture
def app(claims_app, tmp_path):
    """make(**kw): the claims app over PMID111, which Jev keeps, and PMID222, which it drops."""
    (tmp_path / "two").mkdir()
    papers, db = corpus(tmp_path / "two", REC, REC | {"pmid": 222, "title": "Dropped."})
    jev = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json=jev_reply(0.01 if b"Dropped." in r.content else 0.9))
        )
    )
    return lambda **kw: claims_app(
        **{"search_fn": lambda q, e, n, v: hits_on(111, 222), "db": db, "root": papers, "http": jev}
        | kw
    )


def run(app, *argv: str) -> int:
    return cli.main(list(argv), client=TestClient(app))


def recording(app) -> tuple[TestClient, list]:
    """A client of app, and (path, JSON body) for each POST it sends."""
    client, posted = TestClient(app), []
    client.event_hooks = {
        "request": [lambda r: posted.append((r.url.path, json.loads(r.content)))],
        "response": [],
    }
    return client, posted


def stub(handler) -> httpx.Client:
    return httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler))


def replying(text: str):
    return lambda request: httpx.Response(200, text=text)


def raising(error: type[httpx.TransportError]):
    def handler(request):
        raise error("x", request=request)

    return handler


def test_support_prints_the_evidence_and_what_it_cost(app, capsys):
    assert run(app(), "support", ASK) == 0
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert "Supporting (1)" in lines and "    > Two." in lines
    assert "- PMID111 (2021) [own_data, strong] A title." in lines
    assert any(
        line.startswith("this ask $") and line.endswith(" · judged by gpt-6-luna") for line in lines
    )
    assert (
        "1 passage was dropped by the Jev gate at 0.67. That threshold has not been"
        " hand-checked yet."
    ) in lines
    assert "typed:" in err and "2 retrieved, 1 dropped by the gate, 1 to judge" in err
    assert "typed:" not in out


@pytest.mark.parametrize(
    "flags,include_context", [((), True), (("--json",), False), (("--json", "--context"), True)]
)
def test_support_asks_for_the_passages_unless_only_json_was_asked(
    app, capsys, flags, include_context
):
    client, posted = recording(app())
    assert cli.main(["support", ASK, *flags], client=client) == 0
    assert posted[0][1]["include_context"] is include_context


def test_support_json_is_the_api_response(app, capsys):
    assert run(app(), "support", ASK, "--json") == 0
    assert json.loads(capsys.readouterr().out)["object"] == "claim_evidence"


def _item(paper_id, paper=(), **kw):
    """One item as the API shows it, with `paper` and `kw` changed."""
    return {
        "evidence": "E.",
        "evidence_lines": [],
        "lines": [1, 1],
        "context": None,
        "evidence_kind": "own_data",
        "strength": "strong",
        "reason": "why",
        "flagged": False,
        "paper": {
            "id": paper_id,
            "title": "T",
            "authors": ["A", "B"],
            "journal": "J",
            "year": 2020,
            "design": "rct",
            "is_retracted": False,
        }
        | dict(paper),
    } | kw


def test_the_answer_marks_flags_retractions_near_misses_and_cut_lists():
    answer = {
        "supports": [
            _item(
                "P1",
                {"is_retracted": True},
                flagged=True,
                reason=None,
                evidence="One. Two.",
                evidence_lines=[2, 3],
                lines=[1, 3],
                context=["Zero.", "One.", "Two."],
            )
        ],
        "refutes": [],
        "near_misses": [_item("P2", {"design": None, "year": None}, strength=None)],
        "provisional": [_item("P3", reason=None)],
        "counts": {
            "supports": 3,
            "refutes": 0,
            "near_misses": 1,
            "provisional": 1,
            "retrieved": 9,
            "dropped": 2,
            "neutral": 4,
            "refused": 0,
        },
        "timing_ms": {"total": 1234},
        "cost": {"usd": 0.5, "usd_if_uncached": 1.25},
        "gate": {"threshold": 0.67, "validated": True, "dropped": 2},
        "model_version": "claude-opus-5-5",
    }
    assert cli.answer_text(answer).splitlines() == [
        "Supporting (1 of 3)",
        "- P1 (2020) [rct, own_data, strong] T [flagged] [RETRACTED]",
        "    > One.",
        "    > Two.",
        "",
        "Refuting (0)",
        "",
        "Near misses (1)",
        "- P2 [own_data] T",
        "    > E.",
        "    Near miss: why",
        "",
        "Unjudged (1)",
        "- P3 (2020) [rct, own_data, strong] T",
        "    > E.",
        "",
        (
            "this ask $0.5000 · $1.2500 with nothing cached · 1.2 s · 9 retrieved, 2 dropped,"
            " 4 neutral, 0 refused · judged by claude-opus-5-5"
        ),
    ]


def test_server_text_loses_its_control_characters_but_not_its_lines():
    assert cli.clean("a\x1b[2Jb\x07\r\x9b\n\tc") == "a[2Jb\n\tc"


def test_summarize_streams_the_summary_and_lists_its_sources(app, capsys):
    calls = []

    def stream_call(p):
        calls.append(p)
        yield from ("Supported by ", "[1].\x1b", INFO)

    client, posted = recording(app(stream_call=stream_call))
    assert cli.main(["summarize", ASK], client=client) == 0
    out, err = capsys.readouterr()
    assert out.startswith("Supported by [1].\n\n[1] PMID111 (2021) A title.\n")
    assert re.search(r"^evidence \$\d+\.\d{4} · summary \$0\.\d{4}$", out, re.MULTILINE)
    assert "typed:" in err
    assert posted[0] == (
        "/v1/claims/support/stream",
        {"claim": ASK, "edition": "personal", "limit": 200, "include_context": True},
    )
    assert posted[1][0] == "/v1/claims/summarize"
    sent = calls[0]["messages"][0]["content"]
    assert '<source n="1" side="supports">' in sent and "text: Two." in sent


def test_a_summary_that_fails_midway_ends_its_line_and_exits_1(app, capsys):
    def stream_call(p):
        yield "Supported by "
        raise httpx.ConnectError("x")

    assert run(app(stream_call=stream_call), "summarize", ASK) == 1
    out, err = capsys.readouterr()
    assert out == "Supported by \n" and "a model service failed" in err


def test_sources_are_numbered_and_cut_as_the_page_does():
    answer = {
        "supports": [_item("P1"), _item("P1", evidence="later"), _item("P2", evidence=None)],
        "refutes": [_item("P1", evidence=None, context=["x" * 3000, "y" * 3000])],
        "near_misses": [_item(f"N{i}") for i in range(50)],
    }
    sent = [s for s, _ in cli.sources(answer)]
    assert [s["n"] for s in sent[:3]] == [1, 3, 4] and (len(sent), sent[-1]["n"]) == (39, 40)
    assert sent[0] == {
        "n": 1,
        "side": "supports",
        "text": "E.",
        "title": "T",
        "authors": "A et al.",
        "journal": "J",
        "year": 2020,
        "design": "rct",
        "evidence_kind": "own_data",
        "reason": None,
        "retracted": False,
    }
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
    assert out == "" and "The model declined to read the claim" in err
    assert run(app(), "support", "ab") == 1
    assert "at least 3 characters" in capsys.readouterr().err


@pytest.mark.parametrize(
    "handler",
    [
        replying(CLAIM_LINE + '{"event": "prov'),  # a line cut short
        replying(CLAIM_LINE),  # a clean end before `done`
        raising(httpx.ReadError),
    ],
)
def test_a_connection_lost_before_the_answer_exits_1(capsys, handler):
    assert cli.main(["support", ASK], client=stub(handler)) == 1
    assert capsys.readouterr().err.endswith(f"{cli.DROPPED}\n")


@pytest.mark.parametrize(
    "argv,text",
    [
        (["search", "x"], "<html></html>"),
        (["support", ASK], "<html>\n</html>\n"),
        (["support", ASK], "[1]\n"),
        (["support", ASK], CLAIM_LINE + '{"no": "event"}\n'),
    ],
)
def test_another_kind_of_server_exits_1(capsys, argv, text):
    assert cli.main(["--url", "http://x", *argv], client=stub(replying(text))) == 1
    assert capsys.readouterr().err.endswith("http://x did not answer as a doculib server does\n")


def test_no_server_exits_2(capsys):
    client = stub(raising(httpx.ConnectError))
    assert cli.main(["--url", "http://127.0.0.1:9", "search", "x"], client=client) == 2
    assert capsys.readouterr().err == (
        'no doculib server at http://127.0.0.1:9; start one with "doculib serve"\n'
    )


@pytest.mark.parametrize(
    "argv,shown", [([], "localhost:8100"), (["--url", "http://[::1"], "http://[::1")]
)
def test_an_unusable_address_exits_2_and_the_option_beats_the_environment(
    monkeypatch, capsys, argv, shown
):
    monkeypatch.setenv("DOCULIB_URL", "localhost:8100")
    assert cli.main([*argv, "search", "x"]) == 2
    assert capsys.readouterr().err == (
        f'"{shown}" is not a usable server address; it should look like http://127.0.0.1:8100\n'
    )


def test_sources_are_taken_from_each_side_in_turn():
    answer = {
        "supports": [_item(f"S{i}") for i in range(50)],
        "refutes": [_item(f"R{i}") for i in range(5)],
        "near_misses": [_item(f"N{i}") for i in range(50)],
    }
    sides = [s["side"] for s, _ in cli.sources(answer)]
    assert sides == ["supports"] * 18 + ["refutes"] * 5 + ["near_misses"] * 17


def test_summarize_prints_the_label_first_and_sends_the_counts(app, capsys):
    def stream_call(p):
        yield from ("Yes\n\nSupported by ", "[1].", INFO)

    client, posted = recording(app(stream_call=stream_call))
    assert cli.main(["summarize", ASK], client=client) == 0
    assert capsys.readouterr().out.startswith("Yes\n\nSupported by [1].\n\n[1] PMID111")
    assert set(posted[1][1]["found"]) == {"supports", "refutes", "near_misses"}
