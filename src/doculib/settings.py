"""The settings each entry point reads once, at start: the environment, else the env file's
DOCULIB_* lines, else the defaults here. An empty value is an unset one. Nothing reads them at
import, so importing doculib never fails on a setting."""

import os
from functools import cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field, SecretStr, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from doculib.config import DEFAULT_MODELS, check_viewer, runnable


def env_file() -> Path:
    """$DOCULIB_ENV, else ~/.config/doculib/env. Credentials live outside the repository: no grep
    of the project prints them, no rsync removes them."""
    return Path(os.environ.get("DOCULIB_ENV") or Path.home() / ".config" / "doculib" / "env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCULIB_", env_ignore_empty=True, extra="ignore", populate_by_name=True
    )

    data: Path = Path("data")
    mongo_url: str = ""  # empty: the URL built from mongo_password
    mongo_password: SecretStr = SecretStr("")
    mongo_db: str = "doculib"
    qdrant_url: str = "http://localhost:6343"
    qdrant_key: SecretStr | None = None  # None: a keyless Qdrant, and no key is sent
    dense_datatype: Literal["float32", "float16"] = "float32"
    log_level: str = "INFO"
    user: str = "local"  # the one viewer when ORCID sign-in is off
    claim_model: str = DEFAULT_MODELS["claim"]
    judge_model: str = DEFAULT_MODELS["judge"]
    summary_model: str = DEFAULT_MODELS["summary"]
    review_model: str = DEFAULT_MODELS["review"]
    # the site's raw values: web.site.Site.from_settings parses and checks them
    settings_panel: str = Field("", validation_alias="DOCULIB_SETTINGS")
    add_paper: str = ""
    review: str = ""
    secret: SecretStr = SecretStr("")
    orcid_client_id: str = ""
    orcid_client_secret: SecretStr = SecretStr("")
    public_url: str = ""
    orcid_base: str = ""
    ask_per_day: str = ""
    collaborator_per_day: str = ""
    open_per_day_total: str = ""
    collaborators: str = ""
    footer_links: str = ""
    umami_src: str = ""
    umami_website_id: str = ""

    @field_validator("user")
    @classmethod
    def _a_user_id(cls, v: str) -> str:
        try:
            return check_viewer(v)
        except ValueError as e:
            raise ValueError(f"DOCULIB_USER: {e}") from None

    @field_validator("claim_model", "judge_model", "summary_model", "review_model")
    @classmethod
    def _runnable(cls, m: str, info: ValidationInfo) -> str:
        name = str(info.field_name)
        try:
            return runnable(m, name.removesuffix("_model"))
        except ValueError as e:
            raise ValueError(f"DOCULIB_{name.upper()}={m}: {e}") from None

    @property
    def papers(self) -> Path:
        return self.data / "papers"

    @property
    def raw(self) -> Path:
        return self.data / "raw"

    @property
    def inbox(self) -> Path:  # the user's PDFs and their PubMed records, apart from the folders
        return self.data / "inbox"

    @property
    def experiment(self) -> Path:
        return self.data / "experiment"

    @property
    def mongo(self) -> str:
        """mongo_url, else the compose project's MongoDB with mongo_password."""
        if self.mongo_url:
            return self.mongo_url
        password = quote_plus(self.mongo_password.get_secret_value())
        return f"mongodb://doculib:{password}@127.0.0.1:27027/?authSource=admin"

    @property
    def qdrant_api_key(self) -> str | None:
        return self.qdrant_key.get_secret_value() if self.qdrant_key else None


@cache
def get_settings() -> Settings:
    """The settings, read once per process; the env file only if it exists."""
    path = env_file()
    return Settings(_env_file=path if path.exists() else None)
