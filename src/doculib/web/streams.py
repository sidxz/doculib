"""The two NDJSON streams, a claim's verdicts and a summary's text: each ends on its contract's
last line, `done` or `error`, whatever happens, and keeps what was paid for if its reader leaves."""

import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from typing import Any

import structlog
from pydantic import BaseModel

from doculib.claims import search_query
from doculib.judge import Events
from doculib.logs import cause
from doculib.settings import Settings
from doculib.web.answers import SupportRequest, evidence, kept, support_body
from doculib.web.errors import FAILURES, error_of, failure
from doculib.web.schemas import (
    ClaimEvent,
    DeltaEvent,
    ItemEvent,
    LabelEvent,
    ProvisionalEvent,
    RereadingEvent,
    RunEvent,
    StreamError,
    SummaryDone,
    SupportDone,
)

CLEANUP = "claims-stream-cleanup"  # the thread that finishes a stream its reader left
INTERNAL = StreamError(event="error", status=500, detail="internal error; see the server log")
slog = structlog.get_logger(__name__)


def _line(event: BaseModel) -> str:
    """One NDJSON line: the event without the optional keys it was not given, in ASCII, so a
    reader that also splits at U+2028 or U+0085 (httpx's iter_lines) still reads one line."""
    return event.model_dump_json(exclude_unset=True, ensure_ascii=True) + "\n"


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
    got: dict[str, Any] = {}  # what the run got to, kept if it ends early: claim and query
    ended = False
    x: Any  # an event's payload, whose type goes with its name (judge.Events)
    try:
        try:
            if run_id:
                yield _line(RunEvent(event="run", id=run_id))
            for name, x in events:
                if name == "claim":
                    got = {"typed_claim": x.model_dump(), "query": search_query(x)}
                    # the whole dump: a field the model left at its default is still sent
                    yield _line(ClaimEvent(event="claim", typed_claim=got["typed_claim"]))
                elif name == "provisional":
                    items = [evidence(i, req.include_context, root) for i in x["items"]]
                    yield _line(ProvisionalEvent(event="provisional", **x | {"items": items}))
                elif name in ("verdict", "reread"):
                    yield _line(
                        ItemEvent(
                            event=name,
                            bucket=x.bucket,
                            passage_id=x.passage_id,
                            item=evidence(x, req.include_context, root),
                        )
                    )
                elif name == "rereading":
                    yield _line(RereadingEvent(event="rereading", **x))
                elif name == "done":
                    body = support_body(x, req, root, s, run_id)
                    line = _line(SupportDone(event="done", response=body))
                    ended = True
                    finish("done", **kept(x, body))
                    yield line
        except FAILURES as e:
            status, detail = failure(e)
            ended = True
            finish("error", **got, **error_of(e, status, detail))
            yield _line(StreamError(event="error", status=status, detail=detail))
        except Exception as e:  # the headers are sent: end on the contract's last line regardless,  # noqa: BLE001 - logged with its cause
            slog.error("claims stream failed", **cause(e))  # what broke: the log, not the body
            ended = True
            finish("error", **got, **error_of(e, 500, "internal error"))
            yield _line(INTERNAL)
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
                yield _line(DeltaEvent(event="delta", text=x))
            elif name == "label":
                got["label"] = x
                yield _line(LabelEvent(event="label", label=x))
            elif name == "done":
                got |= {"outcome": "answer"} | x
                yield _line(SummaryDone(event="done", **x))
            else:
                status = 422 if x.startswith("refused") else 502
                got |= {"outcome": "error", "error": {"status": status, "detail": x}}
                yield _line(StreamError(event="error", status=status, detail=x))
    except FAILURES as e:
        status, detail = failure(e)
        got |= {"outcome": "error"} | error_of(e, status, detail)
        yield _line(StreamError(event="error", status=status, detail=detail))
    except Exception as e:  # as in support_lines: the contract's last line, the cause in the log  # noqa: BLE001 - logged with its cause
        slog.error("summary stream failed", **cause(e))
        got |= {"outcome": "error"} | error_of(e, 500, "internal error")
        yield _line(INTERNAL)
    finally:  # a reader who left: closing the events closes the stream to Claude
        _release(events)
        note(got | {"latency_ms": round((time.perf_counter() - t0) * 1000)})
