"""GET and PUT /v1/budget: a signed-in person's own budget and what they spent in its period."""

from dataclasses import replace

import pytest
from conftest import SIGNIN_SITE, VIEWER, make_app
from fastapi.testclient import TestClient

from doculib.decisions import Key, record
from doculib.web.deps import current_viewer

SITE = replace(SIGNIN_SITE, collaborators=frozenset({VIEWER}))
WEEKLY = {"usd": 10, "reset": "weekly", "tz": "America/Chicago"}


@pytest.fixture
def client(tiny_corpus):
    return TestClient(make_app(site=SITE, db=tiny_corpus[1]), base_url="https://testserver")


def test_a_budget_is_saved_read_back_and_removed(client, tiny_corpus):
    record(tiny_corpus[1], [(Key("claim", "m", "p", "c"), {"payer": VIEWER}, 0.5, 1.0, "answer")])
    assert client.get("/v1/budget").json() == {
        "usd": None,
        "reset": None,
        "spent": 0.5,
        "period": "month",
    }
    r = client.put("/v1/budget", json=WEEKLY)
    assert r.status_code == 200
    assert r.json() == {"usd": 10.0, "reset": "weekly", "spent": 0.5, "period": "week"}
    assert client.get("/v1/budget").json() == r.json()
    removed = client.put("/v1/budget", json=WEEKLY | {"usd": None}).json()
    assert removed["usd"] is None and removed["period"] == "month"


@pytest.mark.parametrize(
    "bad",
    [
        {"tz": "Mars/Olympus_Mons"},
        {"tz": "../../etc/passwd"},
        {"tz": "America"},  # a folder of zones, not a zone
        {"usd": 0},
        {"reset": "daily"},
    ],
)
def test_a_budget_the_server_cannot_keep_is_a_422(client, bad):
    assert client.put("/v1/budget", json=WEEKLY | bad).status_code == 422


@pytest.mark.parametrize("usd", ["Infinity", "NaN"])
def test_a_budget_of_no_number_is_a_422(client, usd):
    body = f'{{"usd": {usd}, "reset": "weekly", "tz": "UTC"}}'  # JSON the server's parser allows
    r = client.put("/v1/budget", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_signed_out_there_is_no_budget_to_read_or_set(tiny_corpus):
    c = TestClient(
        make_app(site=SITE, db=tiny_corpus[1], signed_in=False), base_url="https://testserver"
    )
    assert c.get("/v1/budget").status_code == 401
    assert c.put("/v1/budget", json=WEEKLY).status_code == 401


def test_one_person_never_sees_anothers_budget_or_spending(client, tiny_corpus):
    record(tiny_corpus[1], [(Key("claim", "m", "p", "c"), {"payer": VIEWER}, 0.5, 1.0, "answer")])
    client.put("/v1/budget", json=WEEKLY)
    client.app.dependency_overrides[current_viewer] = lambda: "0000-0001-5109-3700"
    assert client.get("/v1/budget").json() == {
        "usd": None,
        "reset": None,
        "spent": 0.0,
        "period": "month",
    }
