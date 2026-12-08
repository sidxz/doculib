from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import httpx
import pytest

from doculib import pmc, pubmed
from doculib.pubmed import date_slices, enumerate_pmids, parse_records

RECS = parse_records((Path(__file__).parent / "fixtures/pubmed.xml").read_bytes())


def test_date_slices_bisect_until_every_slice_is_under_the_cap():
    def count(a, b):  # 100 records a day
        return ((b - a).days + 1) * 100

    s = date_slices(
        count, date(2020, 1, 1), date(2020, 10, 26), cap=9_999
    )  # 300 days, 30,000 records
    assert all(count(a, b) <= 9_999 for a, b in s)
    assert s[0][0] == date(2020, 1, 1) and s[-1][1] == date(2020, 10, 26)
    assert all(x[1] + timedelta(days=1) == y[0] for x, y in pairwise(s))  # no gap, no overlap


def test_date_slices_drop_empty_ranges_and_refuse_an_overfull_day():
    assert date_slices(lambda a, b: 0, date(2020, 1, 1), date(2020, 12, 31)) == []
    with pytest.raises(ValueError):
        date_slices(lambda a, b: 20_000, date(2020, 1, 1), date(2020, 1, 1))


def test_parse_an_ordinary_article():
    assert RECS[0] == {
        "pmid": 111,
        "pmcid": "PMC999",
        "doi": "10.1/x",  # not the cited paper's ids
        "title": "Griselimycin kills M. tuberculosis.",
        "abstract": "BACKGROUND: One.\nRESULTS: Two.",
        "journal": "J Test",
        "date": "2021-07-15",
        "year": 2021,
        "authors": ["Kling A", "TB Group"],
        "pub_types": ["Journal Article", "Review"],
        "mesh": ["Mycobacterium tuberculosis"],
        "is_book": False,
    }


def test_parse_records_with_missing_parts_and_books():
    assert len(RECS) == 3
    old, book = RECS[1], RECS[2]
    assert (old["pmid"], old["pmcid"], old["doi"], old["abstract"]) == (222, None, None, "")
    assert (old["journal"], old["date"], old["year"], old["authors"]) == (
        "Old Journal",
        "1998-01-01",
        1998,
        [],
    )
    assert (book["pmid"], book["is_book"], book["journal"], book["year"]) == (
        333,
        True,
        "A TB Handbook",
        2019,
    )
    assert (book["title"], book["abstract"]) == ("Chapter on treatment.", "Chapter text.")


def test_enumerate_pages_every_slice_and_sends_no_email(monkeypatch):
    monkeypatch.setattr(pubmed.time, "sleep", lambda s: None)
    monkeypatch.setattr(pmc.time, "sleep", lambda s: None)
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    seen = []

    def handler(request):
        q = dict(request.url.params)
        seen.append(q)
        ids = [str(i) for i in range(1, 26)]
        start, n = int(q["retstart"]), int(q["retmax"])
        return httpx.Response(
            200, json={"esearchresult": {"count": "25", "idlist": ids[start : start + n]}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert enumerate_pmids(client, "tb[tiab]", date(2020, 1, 1), date(2020, 12, 31)) == list(
        range(1, 26)
    )
    assert all(
        q["tool"] == "doculib" and q["datetype"] == "pdat" and "email" not in q for q in seen
    )
    assert seen[0]["mindate"] == "2020/01/01" and seen[0]["maxdate"] == "2020/12/31"


def test_an_exponent_in_an_abstract_is_marked():
    xml = (
        b"<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>9</PMID><Article>"
        b"<ArticleTitle>T</ArticleTitle><Abstract><AbstractText>10<sup>6</sup> CFU.</AbstractText>"
        b"</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"
    )
    assert parse_records(xml)[0]["abstract"] == "10^6 CFU."
