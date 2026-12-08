"""The two NDJSON streams, a claim's verdicts and a summary's text: each ends on its contract's
last line, `done` or `error`, whatever happens, and keeps what was paid for if its reader leaves."""

import json
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import structlog

from doculib.claims import search_query
from doculib.judge import Events
from doculib.logs import cause
from doculib.settings import Settings
from doculib.web.answers import SupportRequest, evidence, kept, support_body
from doculib.web.errors import FAILURES, error_of, failure

CLEANUP = "claims-stream-cleanup"  # the thread that finishes a stream its reader left
slog = structlog.get_logger(__name__)


def _line(**event: Any) -> str:
    return json.dumps(event) + "\n"


def _release(events: Events, left: Callable[[], None] | None = None) -> None:
    """Record that the reader `left`, if so; then close the events, which waits for the Claude
    calls in flight and stores them."""
    if left is not None:
        left()
    events.close()


def support_lines(
    events: Events,
    req: SupportRequest,
    root: Path,
    s: Settings,
    run_id: str | None = None,
    finish: Callable[..., None] = lambda status, **fields: None,
) -> Iterator[str]:
    """judge_events as NDJSON lines, after a `run` line with the run's id when there is one; a
    failure is the last line, an `error` event. `finish(status, **fields)` records how it ended."""
    got: dict[
        str, Any
    ] = {}  # what the run got to, kept if it ends early: its typed claim and query
    ended = False
    x: Any  # an event's payload, whose type goes with its name (judge.Events)
    try:
        try:
            if run_id:
                yield _line(event="run", id=run_id)
            for name, x in events:
                if name == "claim":
                    got = {"typed_claim": x.model_dump(), "query": search_query(x)}
                    yield _line(event="claim", typed_claim=got["typed_claim"])
                elif name == "provisional":
                    yield _line(
                        event="provisional",
                        **x
                        | {"items": [evidence(i, req.include_context, root) for i in x["items"]]},
                    )
                elif name in ("verdict", "reread"):
                    yield _line(
                        event=name,
                        bucket=x.bucket,
                        passage_id=x.passage_id,
                        item=evidence(x, req.include_context, root),
                    )
                elif name == "rereading":
                    yield _line(event="rereading", **x)
                elif name == "done":
                    body = support_body(x, req, root, s, run_id)
                    ended = True
                    finish("done", **kept(x, body))
                    yield _line(event="done", response=body)
        except FAILURES as e:
            status, detail = failure(e)
            ended = True
            finish("error", **got, **error_of(e, status, detail))
            yield _line(event="error", status=status, detail=detail)
        except Exception as e:  # the headers are sent: end on the contract's last line regardless,  # noqa: BLE001 - logged with its cause
            slog.error(
                "claims stream failed", **cause(e)
            )  # and keep what broke in the server log, not the body
            ended = True
            finish("error", **got, **error_of(e, 500, "internal error"))
            yield _line(event="error", status=500, detail="internal error; see the server log")
    except GeneratorExit:  # the reader went away; Starlette drops us, possibly on the event loop
        # ponytail: one thread per abandoned request, no cap; it waits for the Claude calls in
        # flight and stores them. A bounded pool is the upgrade if abandoned requests pile up.
        left = None if ended else partial(finish, "abandoned", **got)
        threading.Thread(target=_release, args=(events, left), name=CLEANUP, daemon=False).start()
        raise
    _release(events)


def summary_lines(
    events: Events, note: Callable[[dict[str, Any]], None] = lambda got: None
) -> Iterator[str]:
    """summarize's events as NDJSON lines; it ends on `done` or on an `error` line. `note` gets
    how it went: outcome (answer, error or abandoned), label, text, cost or error, and time."""
    t0 = time.perf_counter()
    got: dict[str, Any] = {"outcome": "abandoned", "label": None, "text": ""}
    x: Any  # an event's payload, whose type goes with its name (summary.summarize)
    try:
        for name, x in events:
            if name == "delta":
                got["text"] += x
                yield _line(event="delta", text=x)
            elif name == "label":
                got["label"] = x
                yield _line(event="label", label=x)
            elif name == "done":
                got |= {"outcome": "answer"} | x
                yield _line(event="done", **x)
            else:
                status = 422 if x.startswith("refused") else 502
                got |= {"outcome": "error", "error": {"status": status, "detail": x}}
                yield _line(event="error", status=status, detail=x)
    except FAILURES as e:
        status, detail = failure(e)
        got |= {"outcome": "error"} | error_of(e, status, detail)
        yield _line(event="error", status=status, detail=detail)
    except Exception as e:  # as in support_lines: the contract's last line, the cause in the log  # noqa: BLE001 - logged with its cause
        slog.error("summary stream failed", **cause(e))
        got |= {"outcome": "error"} | error_of(e, 500, "internal error")
        yield _line(event="error", status=500, detail="internal error; see the server log")
    finally:  # a reader who left: closing the events closes the stream to Claude
        _release(events)
        note(got | {"latency_ms": round((time.perf_counter() - t0) * 1000)})
