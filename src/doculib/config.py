"""Constants, the models doculib can run, and the editions rule. Settings are in settings.py."""

import re
from typing import Literal, get_args

Route = Literal["openrouter", "anthropic", "openai"]
ROUTES: tuple[Route, ...] = get_args(Route)
ROUTE_NAMES: dict[Route, str] = {
    "openrouter": "OpenRouter",
    "anthropic": "Anthropic",
    "openai": "OpenAI",
}

TB_QUERY = "tuberculosis[tiab] OR mycobacteri*[tiab]"
PMC_FILTER = "pubmed pmc[sb]"  # has full text in PMC
OA_FILTER = "pubmed pmc open access[filter]"  # PMC open-access subset
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"
ESEARCH_MAX = 9_999
EFETCH_BATCH = 200
S3_WORKERS = 16
MIN_WORDS, MAX_WORDS = 150, 350
EMBED_MODEL, EMBED_DIM = "ibm-granite/granite-embedding-english-r2", 768
SPARSE_MODEL = "Qdrant/bm25"
COLLECTION = "passages"
DISK_BUDGET_GB = 100
PUBLIC_LICENSES = {"CC0", "CC BY", "CC BY-SA", "CC BY-ND"}
CANDIDATES = 120
_VIEWER = re.compile(r"[A-Za-z0-9_-]{1,64}")


def check_viewer(v: str) -> str:
    """`v`, if it can be a viewer id (and so a folder name under inbox/); else ValueError."""
    if not _VIEWER.fullmatch(v):
        raise ValueError(f"{v!r} is not a user id: 1 to 64 letters, digits, '-' or '_'")
    return v


def provider(model: str) -> Route:
    """The maker's route: Anthropic's or OpenAI's by the name, else OpenRouter's for a model only
    OpenRouter serves."""
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("gpt-"):
        return "openai"
    if model in OPENROUTER_IDS:
        return "openrouter"
    raise ValueError(f"no provider runs {model}: it is not a claude-, gpt- or OpenRouter model")


# each step's model when the settings name none
DEFAULT_MODELS = {
    "claim": "claude-opus-5-5",
    "judge": "gpt-6-luna",
    "summary": "claude-opus-5-5",
    "review": "gpt-6.2-sol",
}
SUMMARY_EFFORT = "medium"
REFERENCE_MODEL = "claude-opus-5-5"
CANDIDATE_MODEL = "claude-haiku-5-5"
EFFORT = {
    "claude-opus-5-5": "high",
    "claude-haiku-5-5": "medium",
    "gpt-6-luna": "medium",
    "gpt-6.1-terra": "medium",
    "gpt-6.2-sol": "medium",
    "gpt-6.2-astra": "medium",
    "gemini-4-argon": "medium",
    "gemini-4-neon": "medium",
    "ergo-1.0": "medium",
    "gemini-4-hydrogen": "medium",
    "mistral-large-4-0": "medium",
    "command-a-plus": "medium",
}
PRICE = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6.2-sol": (2.0, 10.0),
    "gpt-6.2-astra": (8.0, 40.0),
    "gemini-4-argon": (4.0, 20.0),
    "gemini-4-neon": (3.0, 15.0),
    "ergo-1.0": (1.0, 3.0),
    "gemini-4-hydrogen": (1.5, 7.5),
    "mistral-large-4-0": (0.7, 2.1),
    "command-a-plus": (0.3, 1.5),
}  # $/1M in, out, under 272K input
# ponytail: OpenAI's 2025 list price for a web search call, and Anthropic's ($10 per 1,000); the
# pages it reads are billed as input tokens. Check it against the invoice if the cost matters.
WEB_SEARCH_USD = 0.01
# the models each step may use, in the order the page lists them
_EVERY_STEP = ("claude-opus-5-5", "claude-haiku-5-5", "gpt-6-luna")
_OPENROUTER_ONLY = (
    "gemini-4-argon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "ergo-1.0",
    "mistral-large-4-0",
    "command-a-plus",
)
STEP_MODELS = {
    "claim": (*_EVERY_STEP, *_OPENROUTER_ONLY),
    "judge": (*_EVERY_STEP, "gpt-6.2-sol", "gpt-6.1-terra", "command-a-plus"),
    "summary": (*_EVERY_STEP, "gpt-6.2-astra", "gpt-6.2-sol", *_OPENROUTER_ONLY),
    # each probed with its provider's web search and a json_schema, 2026-12-06
    "review": (
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "claude-opus-5-5",
        "claude-haiku-5-5",
    ),
}

OPENROUTER_IDS = {
    "claude-opus-5-5": "anthropic/claude-opus-5.5",
    "claude-haiku-5-5": "anthropic/claude-haiku-5.5",
    "gpt-6-luna": "openai/gpt-6-luna",
    "gpt-6.1-terra": "openai/gpt-6.1-terra",
    "gpt-6.2-sol": "openai/gpt-6.2-sol",
    "gpt-6.2-astra": "openai/gpt-6.2-astra",
    "gemini-4-argon": "google/gemini-4-argon",
    "gemini-4-neon": "google/gemini-4-neon",
    "ergo-1.0": "amazon/ergo-1.0",
    "gemini-4-hydrogen": "google/gemini-4-hydrogen",
    "mistral-large-4-0": "mistralai/mistral-large-4-0",
    "command-a-plus": "cohere/command-a-plus",
}
# the hosts OpenRouter may send a model to, where its maker is not the only one: Ergo is open
# weights, and its other hosts run a 4-bit copy, some on pooled GPUs of unknown owners
OPENROUTER_HOSTS = {"ergo-1.0": ["amazon-bedrock"]}
OPENROUTER_GAPS: set[tuple[str, str]] = set()  # (model, step) pairs OpenRouter does not serve


def served_on(route: Route, step: str) -> tuple[str, ...]:
    """The models `step` offers that `route` serves."""
    if route == "openrouter":
        return tuple(
            m for m in STEP_MODELS[step] if m in OPENROUTER_IDS and (m, step) not in OPENROUTER_GAPS
        )
    return tuple(m for m in STEP_MODELS[step] if provider(m) == route)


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


CLAUDE_WORKERS = 16
JEV_URL, JEV_MODEL = "https://openrouter.ai/api/alpha/decisions", "typesafe/jev-1.13"
JEV_WORKERS = 32
ICITE, ICITE_BATCH = "https://icite.od.nih.gov/api/pubs", 200
# (threshold, Jev prompt sha, served model) set by the experiment; None drops nothing
DROP: tuple[float, str, str] | None = (0.67, "89931cf0afba5063", "typesafe/jev-1.13-20260917")
# set it to True only when `python -m doculib.tools.experiment report` prints PASS on the filled
# hand-check
DROP_VALIDATED = False
# the kept set, in the same words for Jev's `relevant` question and Claude's verdict
NEIGHBOUR = (
    "A passage is relevant when a reader judging the claim would want to see it: it reports, "
    "cites or discusses a finding about the claim's entity, or about a near neighbour of that "
    "entity (a paralog, a homolog, another subunit of the same complex, another compound of the "
    "same series, or the same gene in another organism). An entity that is none of those makes "
    "the passage neutral, however close its topic."
)


def editions_for(license_code: str | None, source: str, is_manuscript: bool) -> list[str]:
    """Every paper is personal; public needs PMC full text, no manuscript and an open licence."""
    public = (
        source == "pmc"
        and not is_manuscript
        and (license_code or "").strip().upper() in PUBLIC_LICENSES
    )
    return ["personal", "public"] if public else ["personal"]
