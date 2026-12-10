"""What a failure the API expects becomes: a status, and a reason a person can act on."""

from typing import Any

import anthropic
import httpx
import openai
import structlog
from pymongo.errors import PyMongoError
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from doculib.claims import ClaimError
from doculib.judge import ReferenceClaim
from doculib.llm import KeyRefused, ModelError
from doculib.logs import cause

INDEX_DOWN = (ResponseHandlingException, UnexpectedResponse)  # no reply, or one it cannot use
FAILURES = (
    ClaimError,
    ReferenceClaim,
    httpx.HTTPError,
    anthropic.APIError,
    openai.APIError,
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
    if isinstance(e, ResponseHandlingException) and isinstance(e.source, httpx.TimeoutException):
        return 503, "the search index is slow to answer; try again"
    if isinstance(e, INDEX_DOWN):
        return 503, "the search index is not reachable; start the doculib-qdrant container"
    if isinstance(e, PyMongoError):
        return 503, "the database is not reachable; start the doculib-mongo container"
    if isinstance(e, KeyRefused):  # the person's key: 402 for no credit, else 409 as a missing key
        return (402 if e.status_code == 402 else 409), str(e)
    if isinstance(e, ModelError):
        return 502, f"a model service failed ({e}); try again"  # its words are ours
    # the type and status only: an upstream body may quote what was sent, key and all
    status = getattr(e, "status_code", None)
    return 502, f"a model service failed ({type(e).__name__}, status {status}); try again"
