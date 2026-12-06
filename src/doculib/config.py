"""Paths, constants and the editions rule."""

import os
import re
from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

ROOT = Path(os.environ.get("DOCULIB_DATA", "data"))
RAW, PAPERS = ROOT / "raw", ROOT / "papers"
INBOX = ROOT / "inbox"  # the user's PDFs and their PubMed records, kept apart from the folders
TB_QUERY = "tuberculosis[tiab] OR mycobacteri*[tiab]"
PMC_FILTER = "pubmed pmc[sb]"                       # has full text in PMC
OA_FILTER = "pubmed pmc open access[filter]"        # PMC open-access subset
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
ESEARCH_MAX = 9_999
EFETCH_BATCH = 200
S3_WORKERS = 16
MIN_WORDS, MAX_WORDS = 150, 350
EMBED_MODEL, EMBED_DIM = "ibm-granite/granite-embedding-english-r2", 768
SPARSE_MODEL = "Qdrant/bm25"
QDRANT_URL = os.environ.get("DOCULIB_QDRANT_URL", "http://localhost:6343")
COLLECTION = "passages"
DENSE_DATATYPE = os.environ.get("DOCULIB_DENSE_DATATYPE", "float32")   # or "float16"
DISK_BUDGET_GB = 100
PUBLIC_LICENSES = {"CC0", "CC BY", "CC BY-SA", "CC BY-ND"}
CANDIDATES = 120
EXPERIMENT = ROOT / "experiment"
# credentials live outside the repository: no grep of the project prints them, no rsync removes them
ENV_FILE = Path(os.environ.get("DOCULIB_ENV", Path.home() / ".config" / "doculib" / "env"))


def setting(name: str, default: str) -> str:
    """The environment's value, else the env file's DOCULIB_* line, else default; sets nothing."""
    if name in os.environ:
        return os.environ[name]
    path = Path(os.environ.get("DOCULIB_ENV", ENV_FILE))
    if name.startswith("DOCULIB_") and path.exists():
        for line in path.read_text().splitlines():  # read as llm.load_env reads it
            k, eq, v = line.strip().removeprefix("export ").partition("=")
            if eq and k.strip() == name:
                return v.strip().strip("'\"")
    return default


MONGO_URL = setting("DOCULIB_MONGO_URL", "mongodb://doculib:"
                    + quote_plus(setting("DOCULIB_MONGO_PASSWORD", ""))
                    + "@127.0.0.1:27027/?authSource=admin")
MONGO_DB = setting("DOCULIB_MONGO_DB", "doculib")
QDRANT_KEY = setting("DOCULIB_QDRANT_KEY", "") or None  # None: a keyless Qdrant, and no key is sent
LOG_LEVEL = setting("DOCULIB_LOG_LEVEL", "INFO")
_VIEWER = re.compile(r"[A-Za-z0-9_-]{1,64}")


def check_viewer(v: str) -> str:
    """`v`, if it can be a viewer id (and so a folder name under inbox/); else ValueError."""
    if not _VIEWER.fullmatch(v):
        raise ValueError(f"{v!r} is not a user id: 1 to 64 letters, digits, '-' or '_'")
    return v


try:  # checked at start, as the model settings are
    USER = check_viewer(setting("DOCULIB_USER", "local"))  # the one viewer until there are logins
except ValueError as e:
    raise ValueError(f"DOCULIB_USER: {e}") from None


def provider(model: str) -> Literal["anthropic", "openai"]:
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("gpt-"):
        return "openai"
    raise ValueError(f"no provider runs {model}: a model name starts with claude- or gpt-")


CLAIM_MODEL = setting("DOCULIB_CLAIM_MODEL", "claude-opus-5-5")
JUDGE_MODEL = setting("DOCULIB_JUDGE_MODEL", "gpt-6-luna")
SUMMARY_MODEL, SUMMARY_EFFORT = setting("DOCULIB_SUMMARY_MODEL", "claude-opus-5-5"), "medium"
REVIEW_MODEL = setting("DOCULIB_REVIEW_MODEL", "gpt-6.2-sol")
REFERENCE_MODEL = "claude-opus-5-5"
CANDIDATE_MODEL = "claude-haiku-5-5"
EFFORT = {"claude-opus-5-5": "high", "claude-haiku-5-5": "medium", "gpt-6-luna": "medium",
          "gpt-6.1-terra": "medium", "gpt-6.2-sol": "medium", "gpt-6.2-astra": "medium"}
PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50),
         "claude-opus-5": (5.0, 25.0), "claude-opus-4-8": (5.0, 25.0),
         "gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.0, 5.0), "gpt-6.2-sol": (2.0, 10.0),
         "gpt-6.2-astra": (8.0, 40.0)}  # $/1M in, out, under 272K input; batch halves
# ponytail: OpenAI's 2025 list price for a web search call, and Anthropic's ($10 per 1,000); the
# pages it reads are billed as input tokens. Check it against the invoice if the cost matters.
WEB_SEARCH_USD = 0.01
# the models each step may use, in the order the page lists them
_EVERY_STEP = ("claude-opus-5-5", "claude-haiku-5-5", "gpt-6-luna")
STEP_MODELS = {"claim": _EVERY_STEP, "judge": (*_EVERY_STEP, "gpt-6.2-sol", "gpt-6.1-terra"),
               "summary": (*_EVERY_STEP, "gpt-6.2-astra", "gpt-6.2-sol"),
               # each probed with its provider's web search and a json_schema, 2026-12-06
               "review": ("gpt-6.2-sol", "gpt-6.2-astra", "gpt-6.1-terra", "gpt-6-luna",
                          "claude-opus-5-5", "claude-haiku-5-5")}
def runnable(model: str, step: str | None = None) -> str:
    """The model, if doculib can run it (a provider and an effort row) and `step`, when given,
    may use it; else ValueError."""
    may = STEP_MODELS[step] if step else tuple(EFFORT)
    try:
        provider(model)
        if model not in EFFORT or model not in may:
            raise ValueError
    except ValueError:
        where = f" for the {step}" if step else ""
        raise ValueError(f"doculib cannot run {model}{where}; it runs {', '.join(may)}") from None
    return model


for _name, _model, _step in (("DOCULIB_CLAIM_MODEL", CLAIM_MODEL, "claim"),
                             ("DOCULIB_JUDGE_MODEL", JUDGE_MODEL, "judge"),
                             ("DOCULIB_SUMMARY_MODEL", SUMMARY_MODEL, "summary"),
                             ("DOCULIB_REVIEW_MODEL", REVIEW_MODEL, "review")):
    try:
        runnable(_model, _step)
    except ValueError as e:
        raise ValueError(f"{_name}={_model}: {e}") from None
CLAUDE_WORKERS = 16
JEV_URL, JEV_MODEL = "https://openrouter.ai/api/alpha/decisions", "typesafe/jev-1.13"
JEV_WORKERS = 32
ICITE, ICITE_BATCH = "https://icite.od.nih.gov/api/pubs", 200
# (threshold, Jev prompt sha, served model) set by the experiment; None drops nothing
DROP: tuple[float, str, str] | None = (0.67, "89931cf0afba5063", "typesafe/jev-1.13-20260917")
# set it to True only when `python -m doculib.experiment report` prints PASS on the filled
# hand-check
DROP_VALIDATED = False
MAX_SPEND_USD = 60.0  # the experiment's outside spend; submit refuses past it
# the kept set, in the same words for Jev's `relevant` question and Claude's verdict
NEIGHBOUR = (
    "A passage is relevant when a reader judging the claim would want to see it: it reports, "
    "cites or discusses a finding about the claim's entity, or about a near neighbour of that "
    "entity (a paralog, a homolog, another subunit of the same complex, another compound of the "
    "same series, or the same gene in another organism). An entity that is none of those makes "
    "the passage neutral, however close its topic.")


def editions_for(license_code: str | None, source: str, is_manuscript: bool) -> list[str]:
    """Every paper is personal; public needs PMC full text, no manuscript and an open licence."""
    public = (
        source == "pmc"
        and not is_manuscript
        and (license_code or "").strip().upper() in PUBLIC_LICENSES
    )
    return ["personal", "public"] if public else ["personal"]
