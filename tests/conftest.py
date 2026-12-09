"""Shared test data: one abstract-only paper, a search hit on it, a fake Claude and a fake Jev,
and a MongoDB database of its own for each test."""

import hashlib
import json
import os
import tempfile
import time
import uuid
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import structlog
from fastapi import FastAPI
from fastapi.routing import APIRoute, iter_route_contexts
from pydantic import SecretStr
from pymongo.errors import PyMongoError

from doculib.claims import Claim, Entity
from doculib.db import Db, client, connect, rebuild
from doculib.folders import build_paper
from doculib.jats import parse_jats
from doculib.judge import judge_events
from doculib.logs import configure
from doculib.settings import Settings, env_file
from doculib.verdict import claude_iter
from doculib.web.app import create_app
from doculib.web.deps import (
    current_viewer,
    get_calls,
    get_db,
    get_http,
    get_inbox,
    get_indexer,
    get_keys,
    get_read_pdf,
    get_root,
    get_search,
    get_stream_calls,
)
from doculib.web.site import SignIn, Site


def _real_mongo_password() -> str:
    """The one setting the suite takes from the shell or the real env file."""
    if v := os.environ.get("DOCULIB_MONGO_PASSWORD"):
        return v
    for line in env_file().read_text().splitlines() if env_file().exists() else []:
        k, eq, v = line.strip().removeprefix("export ").partition("=")
        if eq and k.strip() == "DOCULIB_MONGO_PASSWORD":
            return v.strip().strip("'\"")
    return ""


# The suite's settings: the defaults, the test database, Mongo's password and a data folder of
# its own. No DOCULIB_* variable of the shell reaches a test, nor a model provider's (which
# create_app refuses), and a stray get_settings() reads no env file and names the test database.
_password = _real_mongo_password()
_SHELL = ("DOCULIB_", "ANTHROPIC_", "OPENAI_", "OPENROUTER_")
for _name in [k for k in os.environ if k.startswith(_SHELL)]:
    del os.environ[_name]
os.environ["DOCULIB_ENV"] = str(Path(tempfile.gettempdir()) / f"doculib-no-env-{uuid.uuid4().hex}")
os.environ["DOCULIB_MONGO_DB"] = "doculib_test_default"
TEST = Settings(
    _env_file=None,
    mongo_password=SecretStr(_password),
    mongo_db="doculib_test_default",
    data=Path(tempfile.gettempdir()) / f"doculib-test-data-{uuid.uuid4().hex}",  # never data/
)
QDRANT = {"qdrant_url": TEST.qdrant_url, "qdrant_key": None}
SIGNIN_SITE = Site(signin=SignIn("s", "id", "secret", "https://doculib.example"))

REC = {
    "pmid": 111,
    "pmcid": None,
    "doi": None,
    "title": "A title.",
    "abstract": "BACKGROUND: One. Two.\nRESULTS: Three.",
    "journal": "J Test",
    "date": "2021-07-15",
    "year": 2021,
    "authors": [],
    "pub_types": ["Journal Article"],
    "mesh": [],
    "is_book": False,
}
HIT = {
    "passage_id": "PMID111:2-4",
    "score": 0.5,
    "paper_id": "PMID111",
    "first": 2,
    "last": 4,
    "section": "Abstract",
    "kind": "abstract",
}


_made: set[str] = set()  # the running test's databases


@pytest.fixture(scope="session", autouse=True)
def _mongo_answers():
    """Mongo answering, or the run stops at once; the default test database dropped at the end."""
    try:
        client(TEST.mongo).admin.command("ping")
    except PyMongoError:
        pytest.exit(
            "doculib-mongo is not reachable at 127.0.0.1:27027; start it with"
            " scripts/compose.sh up -d doculib-mongo"
        )
    yield
    client(TEST.mongo).drop_database(TEST.mongo_db)


@pytest.fixture(autouse=True)
def _logs():
    """Logs configured as a process does at its start, on this test's stderr."""
    configure()


@pytest.fixture(autouse=True)
def _drop_test_databases():
    """A test's databases dropped as it ends, so the server keeps few files open and a run that
    is killed leaves at most one behind."""
    yield
    while _made:
        client(TEST.mongo).drop_database(_made.pop())


def no_sleep(monkeypatch, *modules: str) -> None:
    """time.sleep a no-op in `modules` alone. Never patch time.sleep itself: pymongo's monitor
    threads sleep between checks, and would spin and starve the test."""
    for m in modules:
        monkeypatch.setattr(f"{m}.time", SimpleNamespace(**vars(time) | {"sleep": lambda s: None}))


def mongo_db(tmp_path) -> Db:
    """The database of the test that owns `tmp_path`."""
    name = (
        "doculib_test_"
        + hashlib.sha1(str(tmp_path).encode(), usedforsecurity=False).hexdigest()[:12]
    )
    _made.add(name)
    return connect(TEST.mongo, name)


def corpus(tmp_path, *recs):
    """(papers root, db) holding one abstract-only paper per record."""
    papers, db = tmp_path / "papers", mongo_db(tmp_path)
    for r in recs:
        build_paper(r, None, None, papers)
    rebuild(db, papers)
    return papers, db


def hits_on(*pmids: int) -> list[dict]:
    """HIT on each paper PMID<n> of a corpus built from REC | {"pmid": n}."""
    return [HIT | {"passage_id": f"PMID{n}:2-4", "paper_id": f"PMID{n}"} for n in pmids]


@pytest.fixture
def tiny_corpus(tmp_path):
    """(papers root, db) holding PMID111, built from REC."""
    return corpus(tmp_path, REC)


# PMC999, full text from tests/fixtures/article.xml: 15 lines; lines 6-7 are a Results passage,
# line 8 ("Extra methods.", Appendix A) lies outside it
BODY_HIT = {
    "passage_id": "PMC999:6-7",
    "score": 0.5,
    "paper_id": "PMC999",
    "first": 6,
    "last": 7,
    "section": "Results > MIC determination",
    "kind": "body",
}


@pytest.fixture
def full_corpus(tmp_path):
    """(papers root, db) holding PMC999, a full-text paper."""
    papers, db = tmp_path / "papers", mongo_db(tmp_path)
    article = (Path(__file__).parent / "fixtures" / "article.xml").read_bytes()
    build_paper(
        REC | {"pmid": 999, "pmcid": "PMC999"},
        {
            "pmcid": "PMC999",
            "version": 1,
            "license_code": "CC BY",
            "is_manuscript": False,
            "is_retracted": False,
        },
        parse_jats(article),
        papers,
    )
    rebuild(db, papers)
    return papers, db


CLAIM = Claim(
    claim="An inhibitor of DnaN is active against non-replicating M. tuberculosis.",
    is_question=True,
    entities=[Entity(name="DnaN", synonyms=["dnaN", "Rv0002", "beta clamp", "sliding clamp"])],
    organism="Mycobacterium tuberculosis",
    conditions=["non-replicating assay"],
    exclusions=["caseum or a caseum surrogate"],
)
VERDICT = {
    "label": "supports",
    "evidence_lines": [3],
    "entity_match": "yes",
    "organism_match": "yes",
    "condition_match": "yes",
    "passage_entity": "DnaN",
    "passage_organism": "M. tuberculosis",
    "evidence_kind": "own_data",
    "strength": "strong",
    "note": "x",
}


class FakeClaude:
    """A `Call` that records every request and answers with `answer(params)`."""

    def __init__(self, answer, refusal=None, served=None):
        self.answer, self.refusal, self.calls = answer, refusal, []
        self.served = served  # a fallback answers under its own name, not the asked model's

    def __call__(self, p):
        self.calls.append(p)
        return self.answer(p), {
            "input_tokens": 100,
            "output_tokens": 50,
            "served_by": self.served or p["model"],
            "stop_reason": "refusal" if self.refusal else "end_turn",
            "refusal": self.refusal,
        }


def _schema(p: dict) -> str:
    return p["output_config"]["format"]["schema"]["title"]


def answer(p, claim=CLAIM, verdict=VERDICT):
    """`claim` to the claim typer, `verdict` to the judge."""
    return claim.model_dump_json() if _schema(p) == "Claim" else json.dumps(verdict)


def verdict_calls(fake: FakeClaude) -> list[dict]:
    return [p for p in fake.calls if _schema(p) == "Verdict"]


def jev_reply(relevant: float) -> dict:
    """Jev's reply in tests/fixtures/jev.json, with `relevant` set."""
    reply = json.loads((Path(__file__).parent / "fixtures" / "jev.json").read_text())
    reply["answers"]["relevant"]["noul"] = relevant
    return reply


def keeping_jev() -> httpx.Client:
    """A Jev that finds every passage relevant (0.9), so the gate drops nothing."""
    return httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=jev_reply(0.9)))
    )


ROOT_PATHS = {
    "/",
    "/settings",
    "/health",
    "/auth/orcid",
    "/auth/orcid/callback",
    "/auth/openrouter",
    "/auth/openrouter/callback",
    "/auth/signout",
}


def api_routes(app: FastAPI) -> list[tuple[str, APIRoute]]:
    """(path, route) of each route the app serves but its docs and schema, included routers'
    among them: FastAPI 0.165 holds an included router whole in app.routes."""
    return [
        (c.path, c.original_route)
        for c in iter_route_contexts(app.routes)
        if isinstance(c.original_route, APIRoute)
    ]


def served(app: FastAPI) -> set[tuple[str, str]]:
    """(method, path) of each route the app serves but its docs and schema."""
    return {(m, path) for path, r in api_routes(app) for m in r.methods}


PROVIDERS = {
    "search_fn": get_search,
    "db": get_db,
    "root": get_root,
    "call": get_calls,
    "http": get_http,
    "stream_call": get_stream_calls,
    "indexer": get_indexer,
    "read_pdf": get_read_pdf,
    "inbox": get_inbox,
}


def _given(value):
    return lambda: value


def _made_by(value):
    """A factory of calls (route, key -> call) that always gives `value`."""
    return lambda: lambda route, key: value


VIEWER = "0000-0002-1825-0097"  # a valid ORCID iD


async def _viewer() -> str:  # async, bound to the log context as the real dependency does
    structlog.contextvars.bind_contextvars(viewer=VIEWER)
    return VIEWER


def make_app(
    *,
    settings: Settings = TEST,
    site: Site | None = None,
    signed_in: bool = True,
    keys: dict | None = {"openrouter": "test-key"},  # noqa: B006 - never changed
    **overrides,
) -> FastAPI:
    """create_app(settings, site) with VIEWER signed in (signed_in=False: nobody is) and `keys`
    saved for whoever is (keys=None: the keys saved in the database), each of `overrides` (named
    as PROVIDERS) given in place of the real one; a `call` or `stream_call` is given to every
    route and key."""
    app = create_app(settings, site if site is not None else Site())
    if signed_in:
        app.dependency_overrides[current_viewer] = _viewer
    if keys is not None:
        app.dependency_overrides[get_keys] = _given(keys)
    for name, value in overrides.items():
        made = name in ("call", "stream_call")
        app.dependency_overrides[PROVIDERS[name]] = (_made_by if made else _given)(value)
    return app


@pytest.fixture
def claims_app(tiny_corpus, monkeypatch):
    """make(**kw): create_app over tiny_corpus, hits [HIT], FakeClaude(answer) and keeping_jev()."""
    papers, db = tiny_corpus

    def make(**kw):
        return make_app(
            **{
                "search_fn": lambda q, e, n, v: [HIT],
                "db": db,
                "root": papers,
                "call": FakeClaude(answer),
                "http": keeping_jev(),
            }
            | kw
        )

    return make


@pytest.fixture
def three_passages(tmp_path, monkeypatch):
    """(papers, db, events): events(call) is judge_events over three supporting passages, with
    Claude asked one passage at a time."""
    papers, db = corpus(tmp_path, *(REC | {"pmid": n} for n in (111, 222, 333)))
    monkeypatch.setattr("doculib.judge.claude_iter", partial(claude_iter, workers=1))

    def events(call, claim_call=None):
        return judge_events(
            "Is DnaN a target?",
            "personal",
            db=db,
            search_fn=lambda q, e, n, v: hits_on(111, 222, 333),
            http=keeping_jev(),
            openrouter_key="test-key",
            call=call,
            claim_call=claim_call,
            root=papers,
        )

    return papers, db, events
