"""The API's contract: every response keeps the shape it has today (tests/fixtures/contract.json),
each declares its model, and each stream line is one of its stream's events.

Re-record the shapes only for a change meant to alter the contract:
CONTRACT_RECORD=data/contract.json uv run pytest tests/test_contract.py, then copy the file over."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import (
    HIT,
    QDRANT,
    REC,
    SIGNIN_SITE,
    TEST,
    FakeClaude,
    answer,
    api_routes,
    corpus,
    keeping_jev,
    make_app,
    no_sleep,
)
from fastapi.testclient import TestClient
from pydantic import BaseModel, TypeAdapter
from qdrant_client import QdrantClient
from test_api_claims import ASK
from test_api_inbox import PDF, by_doi, put, web
from test_index import dense, sparse
from test_review import REQ as REVIEW_REQ
from test_review import REVIEWED, openai
from test_summary import INFO, FakeStream
from test_summary import REQ as SUMMARY_REQ

from doculib.index import ensure_collection, index_passages
from doculib.llm import ModelError
from doculib.retrieve import real_indexer
from doculib.web import orcid, schemas
from doculib.web.app import create_app
from doculib.web.site import Site

FIXTURE = Path(__file__).parent / "fixtures" / "contract.json"
IRIS = "0000-0002-1825-0097"


def shape(x):
    """`x` with each value replaced by its JSON type, a list by its first item's shape."""
    if isinstance(x, dict):
        return {k: shape(v) for k, v in sorted(x.items())}
    if isinstance(x, list):
        return [shape(x[0])] if x else []
    if isinstance(x, bool):
        return "bool"
    if isinstance(x, int | float):
        return "number"
    return "str" if isinstance(x, str) else "null"


def by_event(text: str) -> dict:
    """A stream's lines, the first of each event, by event."""
    first: dict = {}
    for line in map(json.loads, text.splitlines()):
        first.setdefault(line["event"], line)
    return first


def claims(tmp_path, monkeypatch, **kw) -> TestClient:
    """As claims_app: PMID111, hits [HIT], FakeClaude(answer) and a Jev that keeps every passage."""
    papers, db = corpus(tmp_path, REC)
    defaults = {
        "search_fn": lambda q, e, n, v: [HIT],
        "db": db,
        "root": papers,
        "call": FakeClaude(answer),
        "http": keeping_jev(),
    }
    return TestClient(make_app(**defaults | kw), base_url="https://testserver")


def inbox(tmp_path, monkeypatch) -> TestClient:
    """As test_api_inbox's world: PMID111 abstract-only and indexed, the real indexer over an
    in-memory Qdrant, PubMed and iCite faked, and a PDF that carries its paper's DOI."""
    no_sleep(monkeypatch, "doculib.pmc", "doculib.pubmed", "doculib.jev")
    papers, db = corpus(tmp_path, REC)
    client = QdrantClient(":memory:")
    ensure_collection(client)
    index_passages(client, db, dense, sparse, papers)
    monkeypatch.setattr(
        "doculib.retrieve._real", {"client": client, "dense": dense, "sparse": sparse}
    )
    app = make_app(
        search_fn=lambda q, e, n, v: [],
        db=db,
        root=papers,
        call=FakeClaude(answer),
        http=web(),
        indexer=real_indexer(**QDRANT),
        read_pdf=by_doi,
        inbox=tmp_path / "inbox",
    )
    return TestClient(app)


def _pdf_stream(tmp_path, monkeypatch) -> str:
    c = inbox(tmp_path, monkeypatch)
    return c.put(
        "/v1/papers/111/pdf/stream", content=PDF, headers={"content-type": "application/pdf"}
    ).text


def _pdf_remove(c: TestClient) -> dict:
    assert put(c, 111).status_code == 200
    return c.delete("/v1/papers/111/pdf").json()


def _signed_in_me(tmp_path, monkeypatch) -> dict:
    site = replace(SIGNIN_SITE, collaborators=frozenset({IRIS}))  # only a listed iD signs in
    c = claims(tmp_path, monkeypatch, site=site)
    c.cookies.set(orcid.SESSION_COOKIE, orcid.make_session(SIGNIN_SITE.signin.secret, IRIS))
    return c.get("/v1/me").json()


def _summary(tmp_path, monkeypatch) -> str:
    c = claims(tmp_path, monkeypatch, stream_call=FakeStream("Yes\n\nSupported [1].", INFO))
    return c.post("/v1/claims/summarize", json=SUMMARY_REQ).text


def _support(tmp_path, monkeypatch) -> str:
    return claims(tmp_path, monkeypatch).post("/v1/claims/support/stream", json=ASK).text


def _failing(*args):
    raise ModelError("RateLimitError: slow down")


def _support_error(tmp_path, monkeypatch) -> str:
    c = claims(tmp_path, monkeypatch, search_fn=_failing)  # the claim is typed, then an error
    return c.post("/v1/claims/support/stream", json=ASK).text


def _pdf_link(tmp_path, monkeypatch) -> dict:
    papers, db = corpus(tmp_path, REC | {"pmcid": "PMC123"})
    c = TestClient(make_app(search_fn=lambda q, e, n, v: [], db=db, root=papers))
    return c.get("/v1/papers/111/pdf-link").json()


STREAM_CASES = {  # name -> (the stream's text, the union each of its lines is)
    "support_stream": (_support, "SupportEvent"),
    "support_stream_error": (_support_error, "SupportEvent"),
    "summarize_stream": (_summary, "SummaryEvent"),
    "pdf_add_stream": (_pdf_stream, "AddPdfEvent"),
}
STREAMS = {  # path -> (method, the union of its events)
    "/v1/claims/support/stream": ("post", "SupportEvent"),
    "/v1/claims/summarize": ("post", "SummaryEvent"),
    "/v1/papers/{pmid}/pdf/stream": ("put", "AddPdfEvent"),
}


def _first_lines(text):
    return lambda t, m: by_event(text(t, m))


CASES = {
    "search": lambda t, m: claims(t, m).get("/v1/search", params={"q": "x"}).json(),
    "paper": lambda t, m: claims(t, m).get("/v1/papers/PMID111").json(),
    "support": lambda t, m: claims(t, m).post("/v1/claims/support", json=ASK).json(),
    "review": lambda t, m: (
        claims(t, m, call=openai([json.dumps(REVIEWED)])[0])
        .post("/v1/claims/review", json=REVIEW_REQ)
        .json()
    ),
    "pdf_check": lambda t, m: inbox(t, m).get("/v1/papers/111/pdf").json(),
    "pdf_add": lambda t, m: put(inbox(t, m), 111).json(),
    "pdf_remove": lambda t, m: _pdf_remove(inbox(t, m)),
    "pdf_link": _pdf_link,
    "models": lambda t, m: claims(t, m).get("/v1/models").json(),
    "budget": lambda t, m: claims(t, m).get("/v1/budget").json(),
    "me_signed_out": lambda t, m: claims(t, m, site=SIGNIN_SITE).get("/v1/me").json(),
    "me_signed_in": _signed_in_me,
    "health": lambda t, m: claims(t, m).get("/health").json(),
    "not_found": lambda t, m: claims(t, m).get("/v1/papers/PMC404").json(),
} | {name: _first_lines(text) for name, (text, _) in STREAM_CASES.items()}


def _record(out: str, name: str, got) -> None:
    path = Path(out)
    recorded = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(recorded | {name: got}, indent=1, sort_keys=True) + "\n")


@pytest.mark.parametrize("name", CASES)
def test_a_response_keeps_todays_shape(name, tmp_path, monkeypatch):
    got = shape(CASES[name](tmp_path, monkeypatch))
    if out := os.environ.get("CONTRACT_RECORD"):
        _record(out, name, got)
        return
    assert got == json.loads(FIXTURE.read_text())[name]


def test_every_json_route_declares_its_model():
    for path, r in api_routes(create_app(TEST, Site())):
        if path not in STREAMS and path not in ("/", "/settings") and not path.endswith("/pdf"):
            m = r.response_model
            assert isinstance(m, type) and issubclass(m, BaseModel), path


def test_every_stream_declares_its_events():
    schema = create_app(TEST, Site()).openapi()
    for path, (method, union) in STREAMS.items():
        content = schema["paths"][path][method]["responses"]["200"]["content"]
        assert content["application/x-ndjson"]["schema"] == {
            "$ref": f"#/components/schemas/{union}"
        }
        assert union in schema["components"]["schemas"]


@pytest.mark.parametrize("name", STREAM_CASES)
def test_each_stream_line_is_one_of_its_events(name, tmp_path, monkeypatch):
    text, union = STREAM_CASES[name]
    events = TypeAdapter(getattr(schemas, union))
    for line in text(tmp_path, monkeypatch).splitlines():  # each line, its fields and no more
        got = events.validate_json(line)
        assert events.dump_python(got, mode="json", exclude_unset=True) == json.loads(line)
