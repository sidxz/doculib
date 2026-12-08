"""Logging for every doculib process: structlog, with the standard library's loggers (and
uvicorn's) coming out the same way. JSON lines off a terminal, readable lines on one.
Never log passage, paper, upload or PDF text, claim text (its sha) or keys."""

import logging
import sys
import threading
import traceback
from typing import Any

import structlog
from pymongo.errors import ConnectionFailure
from structlog.typing import EventDict, Processor, WrappedLogger

from doculib.config import LOG_LEVEL

_MINE = "doculib-structlog"  # marks the handler configure() installs, so a second call replaces it


def _no_messages(_: WrappedLogger, __: str, ev: EventDict) -> EventDict:
    """An exception on any record, uvicorn.error's included, as cause(): no message, no locals."""
    exc = ev.pop("exc_info", None)
    exc = sys.exc_info()[1] if exc is True else exc[1] if isinstance(exc, tuple) else exc
    if isinstance(exc, BaseException):
        ev.update(cause(exc))
    return ev


def configure(level: str = LOG_LEVEL) -> None:
    """Send every log record to stderr through structlog; safe to call again."""
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]
    tty = sys.stderr.isatty()
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_MINE)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                _no_messages,
                structlog.dev.ConsoleRenderer() if tty else structlog.processors.JSONRenderer(),
            ],
        )
    )
    root = logging.getLogger()
    for h in [h for h in root.handlers if h.get_name() == _MINE]:
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(level.upper())

    def thread_failed(a: threading.ExceptHookArgs) -> None:
        if a.exc_type is not SystemExit:
            logging.getLogger("doculib.thread").error("thread failed", exc_info=a.exc_value)

    threading.excepthook = thread_failed
    logging.captureWarnings(True)
    # httpx: one INFO line per request, which says nothing here; uvicorn.access: its line quotes
    # the query string, which is claim-like text; anthropic and openai at DEBUG log whole
    # prompts, pymongo's command logger whole command bodies
    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "uvicorn.access",
        "anthropic",
        "openai",
        "pymongo",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)


SAFE_MESSAGES = ("ClaimError",)  # by name (claims imports llm, which imports this): its four raise
# sites in claims.py compose the message from fixed strings


def cause(e: BaseException) -> dict[str, Any]:
    """What an error log line may carry: the type, the status and error code where the exception
    has one, the traceback's frames (none for a connection failure), and the message only for
    SAFE_MESSAGES. Other messages can quote document, claim or prompt text."""
    out: dict[str, Any] = {"error": type(e).__name__}
    for key, names in (("status", ("status_code", "status")), ("code", ("code",))):
        for n in names:
            v = getattr(e, n, None)
            if isinstance(v, int | str) and not isinstance(v, bool):
                out[key] = v
                break
    if type(e).__name__ in SAFE_MESSAGES:
        out["message"] = str(e)
    if not isinstance(e, ConnectionFailure):
        out["frames"] = [
            f"{f.filename}:{f.lineno} {f.name}" for f in traceback.extract_tb(e.__traceback__)
        ]
    return out
