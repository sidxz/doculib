"""Logging for every doculib process: structlog, with the standard library's loggers (and
uvicorn's) coming out the same way. JSON lines off a terminal, readable lines on one.
Never log passage, paper, upload or PDF text, claim text (its sha) or keys."""

import logging
import sys

import structlog

from doculib.config import LOG_LEVEL

_MINE = "doculib-structlog"  # marks the handler configure() installs, so a second call replaces it


def configure(level: str = LOG_LEVEL) -> None:
    """Send every log record to stderr through structlog; safe to call again."""
    shared = [structlog.contextvars.merge_contextvars, structlog.stdlib.add_log_level,
              structlog.stdlib.add_logger_name,
              structlog.processors.TimeStamper(fmt="iso", utc=True),
              structlog.processors.StackInfoRenderer()]
    tty = sys.stderr.isatty()
    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger)
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_MINE)
    handler.setFormatter(structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared,
        processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                    *([] if tty else [structlog.processors.format_exc_info]),
                    structlog.dev.ConsoleRenderer() if tty else structlog.processors.JSONRenderer()]))
    root = logging.getLogger()
    for h in [h for h in root.handlers if h.get_name() == _MINE]:
        root.removeHandler(h)
    root.addHandler(handler)
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpx2", "httpcore"):  # one INFO line per request, which says nothing here
        logging.getLogger(noisy).setLevel(logging.WARNING)
