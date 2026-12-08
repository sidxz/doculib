"""What a failure the API expects becomes: a status, and a reason a person can act on."""

from typing import Any

import anthropic
import httpx
import structlog
from pymongo.errors import PyMongoError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from doculib.claims import ClaimError
from doculib.judge import ReferenceClaim
from doculib.llm import ModelError
from doculib.logs import cause

INDEX_DOWN = (ResponseHandlingException, UnexpectedResponse)  # no reply, or one it cannot use
FAILURES = (
    ClaimError,
    ReferenceClaim,
    RuntimeError,
    httpx.HTTPError,
    anthropic.APIError,
    ModelError,
    *INDEX_DOWN,
    PyMongoError,
)
slog = structlog.get_logger(__name__)


def error_of(e: Exception, status: int, detail: str) -> dict[str, Any]:
    return {"error": {"status": status, "detail": detail, "type": type(e).__name__}}


def failure(e: Exception) -> tuple[int, str]:
    """The status and a reason a person can act on, for each of FAILURES; a 5xx is logged with
    its cause (and its traceback, unless the database or index simply did not answer)."""
    status, detail = _failure(e)
    if status >= 500:
        slog.error("request failed", response=status, **cause(e))
    return status, detail


def _failure(e: Exception) -> tuple[int, str]:
    if isinstance(e, ReferenceClaim):
        return 409, str(e)
    if isinstance(e, ClaimError):
        if str(e).startswith("refused"):
            return 422, f"The model declined to read the claim: {e}; rephrase it"
        return 502, f"The model could not type the claim: {e}; try again"
    if isinstance(e, INDEX_DOWN):
        return 503, "the search index is not reachable; start the doculib-qdrant container"
    if isinstance(e, PyMongoError):
        return 503, "the database is not reachable; start the doculib-mongo container"
    if isinstance(e, RuntimeError):
        return 503, str(e)  # llm.require: names the missing key and the file it goes in
    return 502, f"a model service failed ({type(e).__name__}: {e}); try again"
