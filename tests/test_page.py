import re
from pathlib import Path

from fastapi.testclient import TestClient

from doculib.api import create_app

PAGE = Path(__file__).parent.parent / "src" / "doculib" / "static" / "index.html"


def test_the_page_is_served(tmp_path):
    r = TestClient(create_app(lambda q, e, n: [], tmp_path / "c.sqlite", tmp_path)).get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    for hook in ('id="claim"', "/claims/support/stream", "/claims/summarize", 'role="tab"'):
        assert hook in r.text


def test_the_page_never_parses_api_text_as_html():
    html = PAGE.read_text(encoding="utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write", html)


def test_the_page_fetches_nothing_from_another_host():
    html = PAGE.read_text(encoding="utf-8")
    hosts = set(re.findall(r"""(?:src|href)=["'](https?://[^/"']+)""", html))
    assert hosts == set()   # links to PMC, PubMed and doi.org are built in script, not in markup
