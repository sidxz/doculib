"""Structured logs: every record is one JSON line off a terminal, and none carries text."""

import json
import logging
import sys
import threading

import httpx
from conftest import CLAIM, VIEWER
from fastapi.testclient import TestClient
from qdrant_client.http.exceptions import UnexpectedResponse

from doculib.claims import claim_sha
from doculib.logs import configure

ASK = {"claim": "Is DnaN a target in non-replicating M. tuberculosis?"}


def records(capsys) -> list[dict]:
    return [json.loads(x) for x in capsys.readouterr().err.splitlines() if x.startswith("{")]


def test_stdlib_logger_comes_out_as_json(capsys):
    configure()
    configure()  # twice: still one line
    logging.getLogger("doculib.x").warning("hi")
    [r] = records(capsys)
    assert (r["event"], r["level"]) == ("hi", "warning") and r["timestamp"]


def test_an_ask_logs_one_line_with_its_cost(claims_app, capsys):
    configure()
    assert TestClient(claims_app()).post("/v1/claims/support", json=ASK).status_code == 200
    [r] = [r for r in records(capsys) if r["event"] == "ask"]
    assert r["claim_sha"] == claim_sha(CLAIM) and "usd" in r and r["request_id"]
    assert (r["path"], r["viewer"]) == ("/v1/claims/support", VIEWER)


def test_no_text_in_the_logs(claims_app, tiny_corpus, capsys):
    configure()
    c = TestClient(claims_app())
    c.post("/v1/claims/support", json=ASK)
    c.post("/v1/claims/support/stream", json=ASK)
    assert c.get("/v1/papers/PMID111").status_code == 200
    out = capsys.readouterr().err
    assert out and ASK["claim"] not in out and CLAIM.claim not in out
    lines = (tiny_corpus[0] / "PMID111" / "content.lines").read_text().splitlines()
    assert lines and all(x not in out for x in lines)


def test_a_503_logs_its_cause(claims_app, capsys):
    configure()

    def search(q, edition, limit, viewer):
        raise UnexpectedResponse(404, "Not Found", b"", httpx.Headers())

    assert (
        TestClient(claims_app(search_fn=search)).post("/v1/claims/support", json=ASK).status_code
        == 503
    )
    [r] = [r for r in records(capsys) if r["event"] == "request failed"]
    assert (r["status"], r["response"], r["level"]) == (404, 503, "error")


SECRET = "SECRETTEXT"


def test_the_access_log_does_not_carry_a_query(capsys):
    configure()
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "127.0.0.1:1", "GET", f"/v1/search?q={SECRET}", "1.1", 200
    )
    assert SECRET not in capsys.readouterr().err


def test_serve_turns_the_access_log_off(monkeypatch):
    import argparse

    from doculib import cli

    seen = {}
    monkeypatch.setattr("uvicorn.run", lambda *a, **kw: seen.update(kw))
    cli.serve(argparse.Namespace(host="h", port=1), None)
    assert seen["log_config"] is None and seen["access_log"] is False


def test_a_5xx_logs_type_and_frames_but_not_the_message(capsys):
    from doculib.web.errors import failure

    configure()
    try:
        raise ValueError(SECRET)
    except ValueError as e:
        failure(RuntimeError(SECRET))  # a RuntimeError with no frames of its own
        failure(e)
    out = capsys.readouterr().err
    [r] = [r for r in map(json.loads, out.splitlines()) if r["error"] == "ValueError"] or [{}]
    assert SECRET not in out
    assert r["frames"] and "test_logs.py" in r["frames"][0]


def test_a_foreign_exception_logs_its_cause_not_its_message(capsys, monkeypatch):
    for tty in (False, True):
        monkeypatch.setattr(sys.stderr, "isatty", lambda tty=tty: tty)
        configure()
        try:
            raise ValueError(SECRET)
        except ValueError as e:
            logging.getLogger("uvicorn.error").error("Exception in ASGI application", exc_info=e)
        err = capsys.readouterr().err
        assert SECRET not in err and "Traceback" not in err
        if not tty:
            [r] = records_of(err)
            assert r["error"] == "ValueError" and r["frames"]


def records_of(err):
    return [json.loads(x) for x in err.splitlines() if x.startswith("{")]


def test_a_thread_exception_is_logged_without_its_message(capsys):
    configure()

    def boom():
        raise ValueError(SECRET)

    t = threading.Thread(target=boom)
    t.start()
    t.join()
    err = capsys.readouterr().err
    assert SECRET not in err and records_of(err)[0]["error"] == "ValueError"


def test_debug_still_keeps_prompt_and_command_loggers_quiet():
    configure("DEBUG")
    try:
        for n in ("httpx", "anthropic", "openai", "pymongo", "pymongo.command"):
            assert logging.getLogger(n).getEffectiveLevel() == logging.WARNING
    finally:
        configure("INFO")
