import json

import httpx
import pytest

from doculib import pmc
from doculib.config import BUCKET
from doculib.pmc import fetch_article, load_article, retrying_get

META = {
    "pmcid": "PMC5",
    "version": 1,
    "license_code": "CC BY",
    "is_manuscript": False,
    "is_retracted": False,
}


def fake(routes):
    calls = []

    def get(url):
        calls.append(url)
        status, body = routes.get(url, (404, b""))
        return httpx.Response(status, content=body, request=httpx.Request("GET", url))

    return get, calls


def test_fetches_version_1_and_never_twice(tmp_path):
    get, calls = fake(
        {
            f"{BUCKET}/PMC5.1/PMC5.1.json": (200, json.dumps(META).encode()),
            f"{BUCKET}/PMC5.1/PMC5.1.xml": (200, b"<article/>"),
        }
    )
    assert fetch_article(get, "PMC5", tmp_path)["license_code"] == "CC BY"
    assert load_article("PMC5", tmp_path) == (META, b"<article/>")
    n = len(calls)
    assert fetch_article(get, "PMC5", tmp_path) == META
    assert len(calls) == n  # the second call read the disk


def test_falls_back_to_the_latest_listed_version(tmp_path):
    listing = (
        b'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        b"<Contents><Key>PMC5.2/PMC5.2.xml</Key></Contents>"
        b"<Contents><Key>PMC5.3/PMC5.3.json</Key></Contents></ListBucketResult>"
    )
    get, _ = fake(
        {
            f"{BUCKET}/?list-type=2&prefix=PMC5.": (200, listing),
            f"{BUCKET}/PMC5.3/PMC5.3.json": (200, json.dumps(META | {"version": 3}).encode()),
            f"{BUCKET}/PMC5.3/PMC5.3.xml": (200, b"<article/>"),
        }
    )
    assert fetch_article(get, "PMC5", tmp_path)["version"] == 3


def test_an_absent_paper_is_remembered_as_a_miss(tmp_path):
    get, calls = fake({f"{BUCKET}/?list-type=2&prefix=PMC5.": (200, b"<ListBucketResult/>")})
    assert fetch_article(get, "PMC5", tmp_path) is None
    n = len(calls)
    assert fetch_article(get, "PMC5", tmp_path) is None
    assert len(calls) == n
    assert load_article("PMC5", tmp_path) is None


def test_a_server_error_is_not_a_miss(tmp_path):
    get, _ = fake({f"{BUCKET}/PMC5.1/PMC5.1.json": (503, b"")})
    with pytest.raises(httpx.HTTPStatusError):
        fetch_article(get, "PMC5", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_retrying_get_retries_errors_but_not_404(monkeypatch):
    monkeypatch.setattr(pmc.time, "sleep", lambda s: None)
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/gone":
            return httpx.Response(404)
        return httpx.Response(503 if len(seen) < 3 else 200, content=b"ok")

    get = retrying_get(httpx.Client(transport=httpx.MockTransport(handler)))
    assert get("https://x.test/flaky").content == b"ok" and len(seen) == 3
    assert get("https://x.test/gone").status_code == 404 and len(seen) == 4


def test_a_server_error_on_the_listing_is_not_a_miss(tmp_path):
    get, _ = fake({f"{BUCKET}/?list-type=2&prefix=PMC5.": (503, b"")})
    with pytest.raises(httpx.HTTPStatusError):
        fetch_article(get, "PMC5", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_retrying_get_raises_once_the_tries_run_out(monkeypatch):
    monkeypatch.setattr(pmc.time, "sleep", lambda s: None)
    calls = []

    def busy(request):
        calls.append(request)
        return httpx.Response(503)

    def slow(request):
        calls.append(request)
        raise httpx.ConnectTimeout("slow", request=request)

    with pytest.raises(httpx.HTTPStatusError):
        retrying_get(httpx.Client(transport=httpx.MockTransport(busy)))("https://x.test/a")
    assert len(calls) == 3
    with pytest.raises(httpx.ConnectTimeout):
        retrying_get(httpx.Client(transport=httpx.MockTransport(slow)))("https://x.test/a")
    assert len(calls) == 6
