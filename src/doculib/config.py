"""Paths, constants and the editions rule."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("DOCULIB_DATA", "data"))
RAW, PAPERS, DB = ROOT / "raw", ROOT / "papers", ROOT / "corpus.sqlite"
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
CLAIM_MODEL = REFERENCE_MODEL = "claude-opus-5-5"
CANDIDATE_MODEL = "claude-haiku-5-5"
JUDGE_MODEL = os.environ.get("DOCULIB_JUDGE_MODEL", "claude-opus-5-5")
EFFORT = {"claude-opus-5-5": "high", "claude-haiku-5-5": "medium"}
SUMMARY_MODEL, SUMMARY_EFFORT = "claude-opus-5-5", "medium"
PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-haiku-5-5": (0.10, 0.50),
         "claude-opus-5": (5.0, 25.0), "claude-opus-4-8": (5.0, 25.0)}  # $/1M in, out; batch halves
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
