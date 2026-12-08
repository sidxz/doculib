import json

import httpx
import pytest
from conftest import REC, corpus, no_sleep
from fastapi.testclient import TestClient

from doculib.links import pdf_link
from doculib.web.app import create_app

DOI = "10.1016/S0140-6736(20)31183-1"
PII = "S0140673620311831"


def crossref(*links: dict) -> dict:
    return {"message": {"link": list(links)}}


def link(url, content_type="unspecified", use="similarity-checking"):
    return {"URL": url, "content-type": content_type, "intended-application": use}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """find(crossref=..., elink=..., **rec): pdf_link for PMID111 built from REC | rec, with
    Crossref and E-utilities answering as given (a dict is JSON, an int a bare status)."""
    no_sleep(monkeypatch, "doculib.pubmed", "doculib.pmc")
    seen = []

    def find(crossref=404, elink=None, **rec):
        _, db = corpus(tmp_path, REC | rec)

        def answer(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            reply = (
                crossref
                if request.url.host == "api.crossref.org"
                else (elink or {"linksets": [{"dbfrom": "pubmed", "ids": [111]}]})
            )
            return (
                httpx.Response(reply) if isinstance(reply, int) else httpx.Response(200, json=reply)
            )

        with httpx.Client(transport=httpx.MockTransport(answer)) as http:
            return pdf_link(db, http, 111)

    find.seen = seen
    return find


def test_a_paper_in_pmc_opens_its_pmc_page_without_asking_anyone(world):
    out = world(pmcid="PMC123", doi=DOI)
    assert out == {
        "pmid": 111,
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/",
        "source": "pmc",
    }
    assert world.seen == []


def test_crossrefs_pdf_link_comes_first_and_the_lookup_names_no_one(world):
    out = world(
        doi=DOI,
        crossref=crossref(
            link("https://onlinelibrary.wiley.com/doi/pdf/x"),
            link("https://journals.asm.org/doi/pdf/x", "application/pdf", "text-mining"),
        ),
    )
    assert (out["url"], out["source"]) == ("https://journals.asm.org/doi/pdf/x", "crossref")
    r = world.seen[0]
    assert r.url.host == "api.crossref.org" and "mailto" not in str(r.url)
    assert "doculib" in r.headers["user-agent"] and "@" not in r.headers["user-agent"]


def test_a_similarity_checking_link_off_an_api_host_is_next(world):
    out = world(
        doi=DOI,
        crossref=crossref(
            link("https://api.wiley.com/onlinelibrary/tdm/v1/articles/x", use="text-mining"),
            link("https://api.example.org/pdf/x", "application/pdf"),  # needs a key: never shown
            link("https://www.tandfonline.com/doi/pdf/x"),
        ),
    )
    assert (out["url"], out["source"]) == ("https://www.tandfonline.com/doi/pdf/x", "crossref")


def test_an_elsevier_record_opens_sciencedirects_pdf(world):
    out = world(
        doi=DOI,
        crossref=crossref(
            link(
                f"https://api.elsevier.com/content/article/PII:{PII}?httpAccept=text/xml",
                "text/xml",
                "text-mining",
            )
        ),
    )
    assert out == {
        "pmid": 111,
        "source": "sciencedirect",
        "url": f"https://www.sciencedirect.com/science/article/pii/{PII}/pdfft",
    }


def test_pubmeds_provider_link_when_crossref_has_nothing(world):
    out = world(
        doi=DOI,
        crossref=crossref(),
        elink={
            "linksets": [
                {
                    "idurllist": [
                        {
                            "id": "111",
                            "objurls": [
                                {"url": {"value": "https://publisher.example/article/111"}}
                            ],
                        }
                    ]
                }
            ]
        },
    )
    assert (out["url"], out["source"]) == ("https://publisher.example/article/111", "publisher")
    e = world.seen[-1]
    assert e.url.path.endswith("/elink.fcgi") and e.url.params["cmd"] == "prlinks"
    assert e.url.params["tool"] == "doculib" and "email" not in e.url.params


def test_a_failing_source_is_skipped_down_to_the_doi(world):
    out = world(doi=DOI, crossref=500)
    assert out == {"pmid": 111, "url": f"https://doi.org/{DOI}", "source": "doi"}


def test_with_nothing_else_the_pubmed_record(world):
    out = world(doi=None)
    assert out == {"pmid": 111, "url": "https://pubmed.ncbi.nlm.nih.gov/111/", "source": "pubmed"}
    assert all(r.url.host != "api.crossref.org" for r in world.seen)  # no DOI, no Crossref


def test_a_pmid_outside_the_corpus_has_no_link(tiny_corpus):
    assert (
        pdf_link(
            tiny_corpus[1],
            httpx.Client(transport=httpx.MockTransport(lambda r: pytest.fail("asked someone"))),
            999,
        )
        is None
    )


def test_the_endpoint_answers_with_the_link_or_404(tmp_path):
    papers, db = corpus(tmp_path, REC | {"pmcid": "PMC123"})
    c = TestClient(
        create_app(
            lambda q, e, n, v: [],
            db,
            papers,
            http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))),
        )
    )
    assert c.get("/papers/111/pdf-link").json() == {
        "pmid": 111,
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/",
        "source": "pmc",
    }
    r = c.get("/papers/999/pdf-link")
    assert r.status_code == 404 and "corpus" in json.dumps(r.json())
