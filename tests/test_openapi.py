"""openapi.json, the API's contract for its clients, is what the code serves."""

import json
import re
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


VALIDATION = {"$ref": "#/components/schemas/HTTPValidationError"}
ERROR = {"$ref": "#/components/schemas/ErrorDetail"}


def test_every_operation_describes_the_errors_it_answers():
    """Every error's `detail` is a sentence, but FastAPI's 422 lists what failed validation;
    a summary's 422 can be either."""
    from doculib.web.openapi import contract

    for path, ops in contract()["paths"].items():
        for method, op in ops.items():
            got = {
                code: r["content"]["application/json"]["schema"]
                for code, r in op["responses"].items()
                if code != "200"
            }
            want = {"4XX": ERROR, "5XX": ERROR}
            if "parameters" in op or "requestBody" in op:
                want["422"] = VALIDATION
            if path == "/v1/claims/summarize":
                want["422"] = {"anyOf": [VALIDATION, ERROR]}
            if path == "/v1/claims/support":  # a key the ask needs: no credit; missing or refused
                want |= {"402": ERROR, "409": ERROR}
            assert got == want, (method, path)


def test_every_reference_in_the_contract_resolves():
    from doculib.web.openapi import contract

    c = contract()
    refs = set(re.findall(r'"#/components/schemas/([^"]+)"', json.dumps(c)))
    assert refs - set(c["components"]["schemas"]) == set()


def test_a_pdf_upload_describes_its_body():
    from doculib.web.openapi import contract

    paths = contract()["paths"]
    for path in ("/v1/papers/{pmid}/pdf", "/v1/papers/{pmid}/pdf/stream"):
        body = paths[path]["put"]["requestBody"]
        assert body["content"] == {
            "application/pdf": {"schema": {"type": "string", "format": "binary"}}
        }
