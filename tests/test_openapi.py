"""openapi.json, the API's contract for its clients, is what the code serves."""

import json
from pathlib import Path

from conftest import SIGNIN_SITE, TEST
from fastapi.testclient import TestClient

from doculib.web.app import create_app

ROOT = Path(__file__).parent.parent


def test_the_committed_contract_is_current():
    from doculib.web.openapi import contract  # regenerate: python -m doculib.web.openapi

    assert contract() == json.loads((ROOT / "openapi.json").read_text())


def test_the_public_site_still_serves_no_schema():
    c = TestClient(create_app(TEST, SIGNIN_SITE))
    assert c.get("/openapi.json").status_code == 404 and c.get("/docs").status_code == 404
