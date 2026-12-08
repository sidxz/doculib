import os
import subprocess
import sys

import pytest
from pydantic import SecretStr, ValidationError

from doculib.config import (
    DEFAULT_MODELS,
    DROP,
    DROP_VALIDATED,
    EFFORT,
    PRICE,
    editions_for,
    provider,
)
from doculib.jev import JEV_PROMPT_SHA
from doculib.settings import Settings


def test_public_needs_an_open_licence_full_text_and_no_manuscript():
    assert editions_for("CC BY", "pmc", False) == ["personal", "public"]
    assert editions_for("cc0", "pmc", False) == ["personal", "public"]
    assert editions_for("CC BY-SA", "pmc", False) == ["personal", "public"]
    assert editions_for("CC BY-ND", "pmc", False) == ["personal", "public"]
    assert editions_for("CC BY-NC", "pmc", False) == ["personal"]
    assert editions_for("CC BY-NC-ND", "pmc", False) == ["personal"]
    assert editions_for("CC BY", "pmc", True) == ["personal"]  # author manuscript
    assert editions_for("CC BY", "pubmed", False) == ["personal"]  # publisher abstract
    assert editions_for(None, "pmc", False) == ["personal"]
    assert editions_for("a licence we have not seen", "pmc", False) == ["personal"]


def test_the_gate_is_calibrated_on_the_prompt_in_the_code_and_not_yet_validated():
    assert DROP == (0.67, JEV_PROMPT_SHA, "typesafe/jev-1.13-20260917")
    assert DROP_VALIDATED is False


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    """An env file naming haiku as the judge, with a key beside it."""
    path = tmp_path / "env"
    path.write_text(
        "# a comment\nOPENAI_API_KEY=x\nexport DOCULIB_JUDGE_MODEL='claude-haiku-5-5'\n"
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return path


def test_a_setting_comes_from_the_env_file(env_file):
    assert Settings(_env_file=env_file).judge_model == "claude-haiku-5-5"
    assert "OPENAI_API_KEY" not in os.environ and "DOCULIB_JUDGE_MODEL" not in os.environ


def test_the_environment_wins_over_the_env_file(env_file, monkeypatch):
    monkeypatch.setenv("DOCULIB_JUDGE_MODEL", "claude-opus-5-5")
    assert Settings(_env_file=env_file).judge_model == "claude-opus-5-5"


def test_an_empty_setting_is_an_unset_one(monkeypatch):
    monkeypatch.setenv("DOCULIB_JUDGE_MODEL", "")
    assert Settings(_env_file=None).judge_model == DEFAULT_MODELS["judge"]


def test_mongo_is_the_compose_projects_with_the_password_quoted():
    s = Settings(_env_file=None, mongo_password=SecretStr("p@ss:/"))
    assert s.mongo == "mongodb://doculib:p%40ss%3A%2F@127.0.0.1:27027/?authSource=admin"
    assert Settings(_env_file=None, mongo_url="mongodb://elsewhere").mongo == "mongodb://elsewhere"


def test_provider_is_chosen_by_name():
    assert provider("claude-opus-5-5") == "anthropic"
    assert provider("gpt-6-luna") == "openai"
    with pytest.raises(ValueError, match="gemini-3"):
        provider("gemini-3")


def test_luna_has_a_price_and_an_effort():
    assert PRICE["gpt-6-luna"] == (0.10, 0.50)
    assert EFFORT["gpt-6-luna"] == "medium"


def test_importing_doculib_reads_no_setting(tmp_path):
    env = os.environ | {
        "DOCULIB_ENV": str(tmp_path / "none"),
        "DOCULIB_JUDGE_MODEL": "gemini-3",
        "DOCULIB_USER": "not a user!",
        "DOCULIB_REVIEW": "maybe",
    }
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            "import doculib.web.app, doculib.tools.pilot, doculib.tools.replay, doculib.judge",
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("model", ["gemini-3", "gpt-9"])  # no provider; no effort
def test_a_model_doculib_cannot_run_stops_the_start(model):
    with pytest.raises(ValidationError, match=f"DOCULIB_JUDGE_MODEL={model}"):
        Settings(_env_file=None, judge_model=model)


def test_a_bad_user_stops_the_start():
    with pytest.raises(ValidationError, match="DOCULIB_USER"):
        Settings(_env_file=None, user="../x")
