"""PubMed through E-utilities: slice by date, enumerate ids, fetch and parse records."""

import os
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import date, timedelta
from typing import Any
from xml.etree.ElementTree import Element

import httpx

from doculib.config import ESEARCH_MAX, EUTILS
from doculib.jats import text_of
from doculib.pmc import retrying_get

_last_call = 0.0
_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}


def _eutil(client: httpx.Client, name: str, **params: Any) -> httpx.Response:
    """Every E-utilities call: rate-limited, identified as doculib, retried."""
    global _last_call
    key = os.environ.get("NCBI_API_KEY")
    wait = _last_call + (1 / 10 if key else 1 / 3) - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()
    params = {"db": "pubmed", "tool": "doculib", **params}
    if key:
        params["api_key"] = key
    if email := os.environ.get("NCBI_EMAIL"):
        params["email"] = email
    r = retrying_get(client)(f"{EUTILS}/{name}.fcgi", params=params)
    r.raise_for_status()
    return r


def _ymd(d: date) -> str:
    return d.isoformat().replace("-", "/")


def date_slices(
    count: Callable[[date, date], int], start: date, end: date, cap: int = ESEARCH_MAX
) -> list[tuple[date, date]]:
    """Bisect [start, end] until every slice holds at most `cap` records; drop empty ones."""
    n = count(start, end)
    if n == 0:
        return []
    if n <= cap:
        return [(start, end)]
    if start == end:
        raise ValueError(f"{start} alone holds {n} records, more than {cap}")
    mid = start + (end - start) // 2
    return date_slices(count, start, mid, cap) + date_slices(
        count, mid + timedelta(days=1), end, cap
    )


def esearch(
    client: httpx.Client, term: str, start: date, end: date, retmax: int = 0, retstart: int = 0
) -> dict[str, Any]:
    r = _eutil(
        client,
        "esearch",
        term=term,
        retmode="json",
        datetype="pdat",
        mindate=_ymd(start),
        maxdate=_ymd(end),
        retmax=retmax,
        retstart=retstart,
    )
    res = r.json()["esearchresult"]
    return {"count": int(res["count"]), "ids": [int(i) for i in res.get("idlist", [])]}


def enumerate_pmids(
    client: httpx.Client, term: str, start: date = date(1800, 1, 1), end: date | None = None
) -> list[int]:
    """Every PMID the term matches, sorted and unique. PubMed dates run ahead, hence +730 days."""
    end = end or date.today() + timedelta(days=730)
    ids: set[int] = set()
    for a, b in date_slices(lambda a, b: esearch(client, term, a, b)["count"], start, end):
        ids.update(esearch(client, term, a, b, retmax=ESEARCH_MAX)["ids"])  # one page: slice <= cap
    return sorted(ids)


def efetch(client: httpx.Client, pmids: list[int]) -> bytes:
    return _eutil(client, "efetch", id=",".join(map(str, pmids)), retmode="xml").content


def _need(el: Element, path: str) -> Element:
    """The child at `path`, which PubMed's DTD requires: a record without it is malformed."""
    if (c := el.find(path)) is None:
        raise ValueError(f"a PubMed record without {path}")
    return c


def _text(el: Element | None) -> str:
    return text_of(el) if el is not None else ""  # the JATS rules: 10<sup>6</sup> reads 10^6


def _date(pubdate: Element | None) -> tuple[str | None, int | None]:
    if pubdate is None:
        return None, None
    year = re.search(r"\d{4}", pubdate.findtext("Year") or pubdate.findtext("MedlineDate") or "")
    if not year:
        return None, None
    y = int(year[0])
    if pubdate.findtext("Year") is None:  # MedlineDate such as "1998 Mar-Apr"
        return f"{y:04d}-01-01", y
    mon = (pubdate.findtext("Month") or "1").strip()
    m = int(mon) if mon.isdigit() else _MONTHS.get(mon[:3].lower(), 1)
    day = (pubdate.findtext("Day") or "1").strip()
    d = int(day) if day.isdigit() else 1
    return f"{y:04d}-{m:02d}-{d:02d}", y


def parse_records(xml: bytes) -> list[dict[str, Any]]:
    """PubmedArticle and PubmedBookArticle records. Ids come from the record's own id list only."""
    out = []
    for rec in ET.fromstring(xml):  # noqa: S314 - NCBI's own XML; expat bounds entity expansion
        if rec.tag == "PubmedArticle":
            cit = _need(rec, "MedlineCitation")
            art = _need(cit, "Article")
            pmid, ids = cit.findtext("PMID", ""), rec.find("PubmedData/ArticleIdList")
            journal = art.findtext("Journal/ISOAbbreviation") or _text(art.find("Journal/Title"))
            pubdate = art.find("Journal/JournalIssue/PubDate")
            types = art.findall("PublicationTypeList/PublicationType")
        elif rec.tag == "PubmedBookArticle":
            art = cit = _need(rec, "BookDocument")
            pmid, ids = art.findtext("PMID", ""), rec.find("PubmedBookData/ArticleIdList")
            journal = _text(art.find("Book/BookTitle"))
            pubdate = art.find("Book/PubDate")
            types = art.findall("PublicationType")
        else:
            continue
        idmap = (
            {}
            if ids is None
            else {i.get("IdType"): (i.text or "").strip() for i in ids.findall("ArticleId")}
        )
        parts = []
        for a in art.findall("Abstract/AbstractText"):
            if t := _text(a):
                parts.append(f"{a.get('Label')}: {t}" if a.get("Label") else t)
        authors = []
        for au in art.findall("AuthorList/Author"):
            name = _text(au.find("CollectiveName")) or " ".join(
                filter(None, [au.findtext("LastName"), au.findtext("Initials")])
            )
            if name:
                authors.append(name)
        date_, year = _date(pubdate)
        out.append(
            {
                "pmid": int(pmid),
                "pmcid": idmap.get("pmc") or None,
                "doi": idmap.get("doi") or None,
                "title": _text(art.find("ArticleTitle")) or _text(art.find("Book/BookTitle")),
                "abstract": "\n".join(parts),
                "journal": (journal or "").strip(),
                "date": date_,
                "year": year,
                "authors": authors,
                "pub_types": [_text(t) for t in types],
                "mesh": [
                    _text(d) for d in cit.findall("MeshHeadingList/MeshHeading/DescriptorName")
                ],
                "is_book": rec.tag == "PubmedBookArticle",
            }
        )
    return out
