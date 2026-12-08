"""Where an abstract-only paper's PDF can be found, for the user's own browser to open. doculib
never downloads from a publisher: it only looks up the link."""

import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote, urlparse

import httpx
import structlog

from doculib.db import Db, corpus_by_pmid
from doculib.logs import cause
from doculib.pubmed import _eutil

CROSSREF = "https://api.crossref.org/works/"
AGENT = {"User-Agent": "doculib (literature evidence search)"}  # no contact details
_PII = re.compile(r"PII:([^?/]+)", re.IGNORECASE)  # api.elsevier.com/.../PII:S0140...?...
slog = structlog.get_logger(__name__)


def _usable(url: str) -> bool:
    """An api.* host serves text-mining copies that need the publisher's key."""
    return not urlparse(url).netloc.startswith("api.")


def crossref_link(http: httpx.Client, doi: str) -> tuple[str, str] | None:
    """(url, source) from the publisher's links in Crossref's record of `doi`."""
    r = http.get(CROSSREF + quote(doi, safe=""), headers=AGENT, timeout=10)
    r.raise_for_status()
    links = r.json()["message"].get("link", [])
    for want in ("application/pdf", None):  # a PDF first; then a similarity-checking copy
        for x in links:
            if _usable(x["URL"]) and (
                x.get("content-type") == want
                if want
                else x.get("intended-application") == "similarity-checking"
            ):
                return x["URL"], "crossref"
    for x in links:
        if urlparse(x["URL"]).netloc == "api.elsevier.com" and (m := _PII.search(x["URL"])):
            return (
                f"https://www.sciencedirect.com/science/article/pii/{m.group(1)}/pdfft",
                "sciencedirect",
            )
    return None


def provider_link(http: httpx.Client, pmid: int) -> str | None:
    """The publisher's page as PubMed links it (E-utilities elink, provider links)."""
    r = _eutil(http, "elink", dbfrom="pubmed", id=pmid, cmd="prlinks", retmode="json")
    for linkset in r.json().get("linksets", []):
        for ids in linkset.get("idurllist", []):
            for obj in ids.get("objurls", []):
                url: str = obj["url"]["value"]
                return url
    return None


def pdf_link(db: Db, http: httpx.Client, pmid: int) -> dict[str, Any] | None:
    """{"pmid", "url", "source"} for a paper in the corpus, None for any other PMID: its PMC
    page, a PDF link from Crossref, ScienceDirect's PDF, PubMed's publisher page, its DOI, or
    the PubMed record, the first that answers."""
    paper = corpus_by_pmid(db, pmid)
    if paper is None:
        return None
    doi, pmcid = paper["doi"], paper["pmcid"]

    def found(url: str, source: str) -> dict[str, Any]:
        return {"pmid": pmid, "url": url, "source": source}

    if pmcid:
        return found(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/", "pmc")
    lookups: list[Callable[[], Any]] = [
        lambda: doi and crossref_link(http, doi),
        lambda: (url := provider_link(http, pmid)) and (url, "publisher"),
    ]
    for lookup in lookups:
        try:
            hit = lookup()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:  # skip to the next
            slog.warning("PDF link lookup failed", pmid=pmid, **cause(e))
            continue
        if hit:
            return found(*hit)
    if doi:
        return found(f"https://doi.org/{doi}", "doi")
    return found(f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", "pubmed")
