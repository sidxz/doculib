import json
import threading
from pathlib import Path

import httpx
import pytest
from conftest import QDRANT, REC, VIEWER, FakeClaude, answer, make_app, mongo_db, no_sleep
from fastapi.testclient import TestClient
from pymongo.errors import AutoReconnect
from qdrant_client import QdrantClient
from test_index import PMC, dense, sparse

from doculib.db import rebuild
from doculib.folders import build_paper, read_meta
from doculib.inbox import STEPS, Unreadable
from doculib.index import ensure_collection, index_passages
from doculib.jats import parse_jats
from doculib.retrieve import real_indexer

PDF = b"%PDF-1.7\n" + b"0" * 100
BODY = "the cells grew slowly in the medium and " * 45  # 360 words of prose
# PubMed's records: pmid -> (title, abstract XML, doi)
PUBMED = {
    111: (
        "A title.",
        (
            '<AbstractText Label="BACKGROUND">One. Two.</AbstractText>'
            '<AbstractText Label="RESULTS">Three.</AbstractText>'
        ),
        "10.1/a",
    ),
    222: ("A title.", "<AbstractText>One.</AbstractText>", "10.1/pmc"),
    444: ("Tuberculosis drugs in mice.", "<AbstractText>New drugs.</AbstractText>", "10.1/tb"),
    555: ("Malaria in Kenya.", "<AbstractText>Plasmodium.</AbstractText>", "10.1/malaria"),
}


def pubmed_xml(pmids: list[int]) -> str:
    arts = "".join(
        f"<PubmedArticle><MedlineCitation><PMID>{n}</PMID><Article><Journal>"
        "<ISOAbbreviation>J Test</ISOAbbreviation><JournalIssue><PubDate><Year>2026</Year>"
        f"</PubDate></JournalIssue></Journal><ArticleTitle>{PUBMED[n][0]}</ArticleTitle>"
        f"<Abstract>{PUBMED[n][1]}</Abstract><AuthorList><Author><LastName>Kling</LastName>"
        "<Initials>A</Initials></Author></AuthorList><PublicationTypeList><PublicationType>"
        "Journal Article</PublicationType></PublicationTypeList></Article></MedlineCitation>"
        f'<PubmedData><ArticleIdList><ArticleId IdType="doi">{PUBMED[n][2]}</ArticleId>'
        "</ArticleIdList></PubmedData></PubmedArticle>"
        for n in pmids
        if n in PUBMED
    )
    return f"<PubmedArticleSet>{arts}</PubmedArticleSet>"


def web(down: tuple[str, ...] = ()):
    """E-utilities, iCite and Jev; a service named in `down` answers 500."""

    def handle(r: httpx.Request) -> httpx.Response:
        url = str(r.url)
        name = "pubmed" if "eutils" in url else "icite" if "icite" in url else "jev"
        if name in down:
            return httpx.Response(500)
        if name == "pubmed":
            return httpx.Response(
                200, text=pubmed_xml([int(x) for x in r.url.params["id"].split(",")])
            )
        if name == "icite":
            ids = [int(x) for x in r.url.params["pmids"].split(",")]
            return httpx.Response(
                200, json={"data": [{"pmid": n, "citation_count": 3} for n in ids]}
            )
        return httpx.Response(
            200,
            json={
                "model": "m",
                "usage": {"cost": 0.00002},
                "answers": {
                    "design": {
                        "type": "choice",
                        "choice": "in_vitro",
                        "probabilities": {"in_vitro": 0.9},
                    }
                },
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handle))


def reader(first_page: str):
    """A Docling stand-in: `first_page` (a DOI, say) on page 1, then a body of prose."""

    def read(path: Path) -> list[dict]:
        return [
            {"label": "text", "text": first_page, "level": 0, "page": 1, "rows": []},
            {"label": "section_header", "text": "Results", "level": 1, "page": 1, "rows": []},
            {"label": "text", "text": BODY, "level": 0, "page": 2, "rows": []},
        ]

    return read


def by_doi(path: Path) -> list[dict]:  # the PDF carries its own paper's DOI
    return reader(f"https://doi.org/{PUBMED[int(path.name.split('.')[0])][2]}")(path)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """PMID111 abstract-only and PMC999 (PMID 222) in full, both indexed; `make(**kw)` builds the
    app with these fakes and the real indexer, acting for VIEWER, whose PDFs are in `mine`;
    `points(pid)` lists a paper's passage ids in Qdrant."""
    no_sleep(monkeypatch, "doculib.pmc", "doculib.pubmed", "doculib.jev")  # retries, rate limits
    papers, db, inbox = tmp_path / "papers", mongo_db(tmp_path), tmp_path / "inbox"
    build_paper(REC, None, None, papers)
    blocks = parse_jats((Path(__file__).parent / "fixtures/article.xml").read_bytes())
    build_paper(REC | {"pmid": 222, "pmcid": "PMC999"}, PMC, blocks, papers)
    rebuild(db, papers)
    client = QdrantClient(":memory:")
    ensure_collection(client)
    index_passages(client, db, dense, sparse, papers)
    monkeypatch.setattr(
        "doculib.retrieve._real", {"client": client, "dense": dense, "sparse": sparse}
    )
    indexer = real_indexer(**QDRANT)

    def make(read=by_doi, http=None, index=indexer):
        return TestClient(
            make_app(
                search_fn=lambda q, e, n, v: [],
                db=db,
                root=papers,
                call=FakeClaude(answer),
                http=http or web(),
                indexer=index,
                read_pdf=read,
                inbox=inbox,
            )
        )

    def points(pid):
        return sorted(
            p.payload["passage_id"]
            for p in client.scroll("passages", limit=1000)[0]
            if p.payload["paper_id"] == pid
        )

    def rows(pid):
        rec = db.papers.find_one(pid) or db.uploads.find_one(pid) or {"passages": []}
        return sorted(p["id"] for p in rec["passages"])

    return {
        "make": make,
        "papers": papers,
        "db": db,
        "inbox": inbox,
        "mine": inbox / VIEWER,
        "uploads": tmp_path / "uploads",
        "points": points,
        "rows": rows,
    }


def put(app, pmid, body=PDF, anyway=()):
    """`anyway`: the refusals the user ticked "Add anyway" for ("not_tb", "mismatch")."""
    return app.put(
        f"/v1/papers/{pmid}/pdf",
        params={"anyway": list(anyway)},
        content=body,
        headers={"content-type": "application/pdf"},
    )


BOTH = ("not_tb", "mismatch")


def test_a_pdf_turns_an_abstract_only_paper_into_full_text(world):
    r = put(world["make"](), 111)
    assert r.status_code == 200
    out = r.json()
    uid = out["id"]  # an upload, for its uploader; the corpus keeps the abstract
    assert out["outcome"] == "added" and uid.startswith("UP111-") and out["was_abstract"] is True
    assert out["ranking"] == {"citations": True, "design": True} and out["passages"] >= 2
    m = read_meta(uid, world["papers"])
    assert m["source"] == "pdf" and m["was_abstract"] is True and m["editions"] == ["personal"]
    # the PubMed abstract keeps its lines (2-4); the body follows it
    assert world["rows"](uid)[0] == f"{uid}:2-4" and len(world["rows"](uid)) >= 2
    assert world["points"](uid) == world["rows"](uid)
    assert world["rows"]("PMID111") == world["points"]("PMID111") == ["PMID111:2-4"]
    assert read_meta("PMID111", world["papers"])["source"] == "pubmed"
    assert (world["mine"] / "111.pdf").read_bytes() == PDF
    assert json.loads((world["mine"] / "111.json").read_text())["doi"] == "10.1/a"


def test_a_paper_already_in_full_text_is_not_taken_and_force_does_not_change_that(world):
    app = world["make"]()
    uid = put(app, 111).json()["id"]
    again = put(app, 111, anyway=BOTH).json()
    assert again == {
        "outcome": "already_full_text",
        "pmid": 111,
        "id": uid,
        "source": "pdf",
        "removable": True,
    }
    pmc = put(app, 222, anyway=BOTH).json()
    assert pmc == {
        "outcome": "already_full_text",
        "pmid": 222,
        "id": "PMC999",
        "source": "pmc",
        "removable": False,
    }


def test_a_new_tb_paper_is_added_and_a_non_tb_one_only_when_forced(world):
    app = world["make"]()
    new = put(app, 444).json()
    assert new["outcome"] == "added" and new["id"].startswith("UP444-")
    assert new["was_abstract"] is False and not (world["papers"] / "PMID444").exists()
    assert put(app, 555).json() == {"outcome": "not_tb", "pmid": 555, "title": "Malaria in Kenya."}
    assert world["db"].uploads.count_documents({"pmid": 555}) == 0
    assert put(app, 555, anyway=("not_tb",)).json()["outcome"] == "added"


def test_an_unknown_pmid_is_said_to_be_unknown(world):
    assert put(world["make"](), 999999).json() == {"outcome": "unknown_pmid", "pmid": 999999}


def test_a_pdf_of_another_paper_is_refused_with_what_it_reads_unless_forced(world):
    app = world["make"](read=reader("Rifampicin pharmacokinetics in children"))
    out = put(app, 111).json()
    assert out["outcome"] == "mismatch" and out["first_lines"][0] == (
        "Rifampicin pharmacokinetics in children"
    )
    assert read_meta("PMID111", world["papers"])["source"] == "pubmed"
    assert not (world["mine"] / "111.pdf").exists()
    assert put(app, 111, anyway=("mismatch",)).json()["outcome"] == "added"


def test_a_file_that_is_not_a_pdf_is_refused_before_anything_runs(world):
    r = put(world["make"](), 111, body=b"PK\x03\x04 a docx")
    assert r.status_code == 415
    assert read_meta("PMID111", world["papers"])["source"] == "pubmed"


def test_a_pdf_the_reader_cannot_read_changes_nothing(world):
    def broken(path):
        raise Unreadable("reading took longer than 180 s")

    out = put(world["make"](read=broken), 111).json()
    assert out == {"outcome": "unreadable", "pmid": 111, "reason": "reading took longer than 180 s"}
    assert read_meta("PMID111", world["papers"])["source"] == "pubmed"
    assert world["rows"]("PMID111") == ["PMID111:2-4"] and not world["uploads"].exists()


def test_a_pdf_with_almost_no_text_is_refused(world):
    def scan(path):
        return [
            {"label": "text", "text": "https://doi.org/10.1/a", "level": 0, "page": 1, "rows": []}
        ]

    assert put(world["make"](read=scan), 111).json() == {"outcome": "no_text", "pmid": 111}


def test_pubmed_down_writes_nothing_and_ranking_down_still_adds(world):
    r = put(world["make"](http=web(down=("pubmed",))), 111)
    assert r.status_code == 502 and "PubMed" in r.json()["detail"]
    assert read_meta("PMID111", world["papers"])["source"] == "pubmed"
    out = put(world["make"](http=web(down=("icite", "jev"))), 111).json()
    assert out["outcome"] == "added" and out["ranking"] == {"citations": False, "design": False}


def test_a_second_add_while_one_runs_is_told_to_wait(world):
    started, release = threading.Event(), threading.Event()

    def slow(path):
        started.set()
        release.wait(10)
        return by_doi(path)

    app = world["make"](read=slow)
    first = threading.Thread(target=put, args=(app, 111))
    first.start()
    assert started.wait(10)
    r = put(app, 444)
    release.set()
    first.join()
    assert r.status_code == 409 and "another paper is being added" in r.json()["detail"]


def test_remove_puts_an_abstract_back_and_deletes_a_new_paper(world):
    app = world["make"]()
    uid, new = put(app, 111).json()["id"], put(app, 444).json()["id"]
    back = app.delete("/v1/papers/111/pdf").json()
    assert back == {"outcome": "removed", "pmid": 111, "id": uid, "now": "abstract"}
    assert read_meta("PMID111", world["papers"])["source"] == "pubmed"
    assert world["rows"]("PMID111") == world["points"]("PMID111") == ["PMID111:2-4"]
    assert world["rows"](uid) == world["points"](uid) == []
    assert not (world["uploads"] / uid).exists()
    assert (world["mine"] / "111.pdf").exists()  # the user's PDF is kept
    gone = app.delete("/v1/papers/444/pdf").json()
    assert gone["now"] == "gone" and not (world["uploads"] / new).exists()
    assert world["rows"](new) == world["points"](new) == []


def test_only_a_paper_added_from_a_pdf_can_be_removed(world):
    app = world["make"]()
    assert app.delete("/v1/papers/222/pdf").status_code == 409  # a PMC paper
    assert app.delete("/v1/papers/111/pdf").status_code == 409  # abstract-only
    assert app.delete("/v1/papers/999999/pdf").status_code == 404
    assert app.put("/v1/papers/abc/pdf", content=PDF).status_code == 422


def test_adding_anyway_a_paper_that_is_not_tb_still_checks_the_pdf_is_that_paper(world):
    app = world["make"](read=reader("Rifampicin pharmacokinetics in children"))  # a mistyped PMID
    out = put(app, 555, anyway=("not_tb",)).json()
    assert out["outcome"] == "mismatch" and not (world["papers"] / "PMID555").exists()
    assert not world["uploads"].exists()
    assert put(app, 555, anyway=BOTH).json()["outcome"] == "added"
    assert put(app, 111, anyway=("bogus",)).status_code == 422


def test_an_add_whose_indexing_failed_is_finished_by_adding_again(world):
    def down(d, pid, root):
        raise RuntimeError("qdrant down")

    with pytest.raises(RuntimeError):
        put(world["make"](index=down), 111)
    uid = world["db"].uploads.find_one({"pmid": 111})["_id"]
    assert world["points"](uid) == []  # the body is not searchable yet
    again = put(world["make"](), 111).json()
    assert again["outcome"] == "already_full_text" and again["removable"] is True
    assert world["points"](uid) == world["rows"](uid) != []


def test_remove_no_longer_needs_the_saved_record(world):
    """The corpus's abstract was never replaced, so nothing is put back from 111.json."""
    app = world["make"]()
    uid = put(app, 111).json()["id"]
    (world["mine"] / "111.json").unlink()
    assert app.delete("/v1/papers/111/pdf").json()["now"] == "abstract"
    assert world["rows"]("PMID111") == world["points"]("PMID111") == ["PMID111:2-4"]
    assert world["rows"](uid) == world["points"](uid) == []


def test_a_remove_that_failed_partway_is_finished_by_removing_again(world, monkeypatch):
    app = world["make"]()
    uid, new = put(app, 111).json()["id"], put(app, 444).json()["id"]
    real = __import__("doculib.inbox", fromlist=["put_paper"]).put_paper
    monkeypatch.setattr(
        "doculib.inbox.put_paper",
        lambda *a, **k: (_ for _ in ()).throw(AutoReconnect("the database went away")),
    )
    for pmid in (111, 444):
        assert app.delete(f"/v1/papers/{pmid}/pdf").status_code == 503
    monkeypatch.setattr("doculib.inbox.put_paper", real)
    assert app.delete("/v1/papers/111/pdf").json()["now"] == "abstract"
    assert read_meta("PMID111", world["papers"])["source"] == "pubmed"
    assert world["rows"]("PMID111") == world["points"]("PMID111") == ["PMID111:2-4"]
    assert world["rows"](uid) == world["points"](uid) == []
    assert app.delete("/v1/papers/444/pdf").json()["now"] == "gone"
    assert world["rows"](new) == world["points"](new) == []


def test_a_database_that_would_not_answer_does_not_block_later_adds(world, monkeypatch):
    real = __import__("doculib.inbox", fromlist=["corpus_by_pmid"]).corpus_by_pmid
    monkeypatch.setattr(
        "doculib.inbox.corpus_by_pmid",
        lambda *a: (_ for _ in ()).throw(AutoReconnect("the database went away")),
    )
    app = world["make"]()
    r = put(app, 111)
    assert r.status_code == 503 and "doculib-mongo" in r.json()["detail"]
    monkeypatch.setattr("doculib.inbox.corpus_by_pmid", real)
    assert put(app, 111).json()["outcome"] == "added"


def test_a_pmid_can_be_checked_before_a_pdf_is_chosen(world):
    app = world["make"]()

    def check(pmid, a=app):
        return a.get(f"/v1/papers/{pmid}/pdf").json()

    assert check(222) == {
        "outcome": "already_full_text",
        "pmid": 222,
        "id": "PMC999",
        "source": "pmc",
        "removable": False,
        "title": "A title.",
    }
    assert check(111) == {
        "outcome": "abstract_only",
        "pmid": 111,
        "id": "PMID111",
        "title": "A title.",
    }
    assert check(444) == {"outcome": "new", "pmid": 444, "title": "Tuberculosis drugs in mice."}
    assert check(555) == {"outcome": "not_tb", "pmid": 555, "title": "Malaria in Kenya."}
    assert check(999999) == {"outcome": "unknown_pmid", "pmid": 999999}
    assert not world["inbox"].exists() and not (world["papers"] / "PMID444").exists()
    put(app, 111)
    assert check(111)["outcome"] == "already_full_text" and check(111)["removable"] is True
    # PubMed is asked only about a PMID the corpus does not have
    down = world["make"](http=web(down=("pubmed",)))
    assert check(111, down)["outcome"] == "already_full_text"
    assert down.get("/v1/papers/444/pdf").status_code == 502


def test_the_stream_reports_each_step_then_the_answer(world):
    app = world["make"]()

    def stream(pmid, body=PDF):
        r = app.put(
            f"/v1/papers/{pmid}/pdf/stream",
            content=body,
            headers={"content-type": "application/pdf"},
        )
        return [json.loads(x) for x in r.text.splitlines()]

    added = stream(111)
    assert [e["step"] for e in added if e["event"] == "step"] == list(STEPS)
    assert added[-1]["event"] == "done" and added[-1]["outcome"] == "added"
    refused = stream(555)  # stops after the PubMed step
    assert [e.get("step") for e in refused] == ["pubmed", None] and refused[-1][
        "outcome"
    ] == "not_tb"
    assert stream(444, b"PK not a pdf") == [
        {"event": "error", "status": 415, "detail": "the file is not a PDF"}
    ]


def test_the_design_label_an_add_pays_for_names_the_uploader(world):
    from doculib.web.deps import get_keys

    c = world["make"](http=web())
    c.app.dependency_overrides[get_keys] = lambda: {"openrouter": "uploader-key"}
    assert put(c, 111).json()["ranking"]["design"] is True
    paid = [(r["payer"], r["cost_usd"]) for r in world["db"].calls.find({"stage": "design"})]
    assert paid == [(VIEWER, pytest.approx(0.00002))]


def test_an_add_passes_the_uploaders_openrouter_key_to_the_design_label(world):
    from doculib.web.deps import get_keys

    seen = []
    http = web()
    http.event_hooks["request"].append(
        lambda r: seen.append(r.headers.get("authorization")) if "decisions" in str(r.url) else None
    )
    c = world["make"](http=http)
    c.app.dependency_overrides[get_keys] = lambda: {"openrouter": "uploader-key", "openai": "no"}
    assert put(c, 111).json()["ranking"]["design"] is True
    assert seen and set(seen) == {"Bearer uploader-key"}
    c.app.dependency_overrides[get_keys] = lambda: {"anthropic": "not-it"}
    assert c.delete("/v1/papers/111/pdf").status_code == 200
    seen.clear()
    assert put(c, 111).status_code == 200 and seen == []  # no key: Jev's cache only
