import os
import subprocess
import sys

import pytest

from doculib import config
from doculib.config import DROP, DROP_VALIDATED, EFFORT, PRICE, editions_for, provider
from doculib.jev import JEV_PROMPT_SHA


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
    """An env file naming luna as the judge, with a key beside it, that `setting` reads."""
    path = tmp_path / "env"
    path.write_text("# a comment\nOPENAI_API_KEY=x\nexport DOCULIB_JUDGE_MODEL='gpt-6-luna'\n")
    monkeypatch.setenv("DOCULIB_ENV", str(path))
    for name in ("DOCULIB_JUDGE_MODEL", "DOCULIB_CLAIM_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return path


def test_a_model_setting_comes_from_the_env_file(env_file):
    assert config.setting("DOCULIB_JUDGE_MODEL", "claude-opus-5-5") == "gpt-6-luna"
    assert config.setting("DOCULIB_CLAIM_MODEL", "claude-opus-5-5") == "claude-opus-5-5"
    assert config.setting("OPENAI_API_KEY", "none") == "none"  # only DOCULIB_* lines are read
    assert "OPENAI_API_KEY" not in os.environ and "DOCULIB_JUDGE_MODEL" not in os.environ


def test_the_environment_wins_over_the_env_file(env_file, monkeypatch):
    monkeypatch.setenv("DOCULIB_JUDGE_MODEL", "claude-haiku-5-5")
    assert config.setting("DOCULIB_JUDGE_MODEL", "claude-opus-5-5") == "claude-haiku-5-5"


def test_provider_is_chosen_by_name():
    assert provider("claude-opus-5-5") == "anthropic"
    assert provider("gpt-6-luna") == "openai"
    with pytest.raises(ValueError, match="gemini-3"):
        provider("gemini-3")


def test_luna_has_a_price_and_an_effort():
    assert PRICE["gpt-6-luna"] == (0.10, 0.50)
    assert EFFORT["gpt-6-luna"] == "medium"


@pytest.mark.parametrize("model", ["gemini-3", "gpt-9"])  # no provider; no effort
def test_a_setting_doculib_cannot_run_stops_the_import(tmp_path, model):
    env = os.environ | {"DOCULIB_ENV": str(tmp_path / "none"), "DOCULIB_JUDGE_MODEL": model}
    r = subprocess.run(
        [sys.executable, "-c", "import doculib.config"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1 and f"ValueError: DOCULIB_JUDGE_MODEL={model}" in r.stderr
