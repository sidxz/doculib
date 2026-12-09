import json

import httpx
import pytest
from conftest import mongo_db as _mongo_db

from doculib import keys

A = "0000-0002-1825-0097"


def test_a_saved_key_loads_back_and_is_shown_by_its_last_four(tmp_path):
    db = _mongo_db(tmp_path)
    f = keys.cipher("s")
    assert keys.save(db, f, A, "openrouter", "sk-or-v1-abcd1234") == "…1234"
    assert keys.load(db, f, A) == {"openrouter": "sk-or-v1-abcd1234"}
    assert keys.shown(db, f, A) == {"openrouter": "…1234", "anthropic": None, "openai": None}


def test_the_key_is_not_stored_as_plain_text(tmp_path):
    db = _mongo_db(tmp_path)
    keys.save(db, keys.cipher("s"), "v", "anthropic", "sk-ant-secret9999")
    stored = json.dumps(db.keys.find_one({"_id": "v"}), default=str)
    assert "sk-ant-secret9999" not in stored


def test_another_secret_reads_as_not_saved_and_never_logs_the_key(tmp_path, caplog):
    db = _mongo_db(tmp_path)
    keys.save(db, keys.cipher("old"), "v", "openai", "sk-proj-zzzz5678")
    assert keys.load(db, keys.cipher("new"), "v") == {}
    assert keys.shown(db, keys.cipher("new"), "v")["openai"] is None
    assert "saved key does not decrypt" in caplog.text
    assert "'viewer': 'v'" in caplog.text and "'route': 'openai'" in caplog.text
    assert "zzzz5678" not in caplog.text


def test_one_persons_keys_are_not_anothers(tmp_path):
    db = _mongo_db(tmp_path)
    f = keys.cipher("s")
    keys.save(db, f, "a", "openai", "sk-aaaa1111")
    assert keys.load(db, f, "b") == {}


def test_removing_a_key_leaves_the_others(tmp_path):
    db = _mongo_db(tmp_path)
    f = keys.cipher("s")
    keys.save(db, f, "a", "openai", "sk-aaaa1111")
    keys.save(db, f, "a", "anthropic", "sk-bbbb2222")
    assert keys.remove(db, "a", "openai") is True
    assert keys.remove(db, "a", "openai") is False
    assert keys.load(db, f, "a") == {"anthropic": "sk-bbbb2222"}


def _client(status, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        return httpx.Response(status)

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize(
    ("status", "ok"), [(200, True), (401, False), (403, False), (500, True), (429, True)]
)
def test_a_key_is_refused_only_when_the_provider_rejects_it(status, ok):
    assert keys.accepted(_client(status), "openai", "k") is ok


def test_each_check_sends_the_key_the_way_its_provider_reads_it():
    for route, url in [
        ("openrouter", "https://openrouter.ai/api/v1/key"),
        ("openai", "https://api.openai.com/v1/models"),
    ]:
        seen: list[httpx.Request] = []
        keys.accepted(_client(200, seen), route, "KEY")
        assert str(seen[0].url) == url
        assert seen[0].headers["authorization"] == "Bearer KEY"
    seen = []
    keys.accepted(_client(200, seen), "anthropic", "KEY")
    assert str(seen[0].url) == "https://api.anthropic.com/v1/models"
    assert seen[0].headers["x-api-key"] == "KEY"
    assert seen[0].headers["anthropic-version"] == "2023-06-01"


def test_a_check_that_cannot_reach_the_provider_still_saves():
    def boom(request):
        raise httpx.ConnectError("down")

    assert keys.accepted(httpx.Client(transport=httpx.MockTransport(boom)), "openai", "k") is True
