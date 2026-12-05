"""A short summary of a claim's evidence, citing the numbered sources, streamed as Claude writes."""

import json
import sqlite3
import time
from collections.abc import Iterator
from typing import Literal

from pydantic import BaseModel, Field

from doculib.config import SUMMARY_EFFORT, SUMMARY_MODEL
from doculib.decisions import Key, get, put, sha
from doculib.llm import StreamCall, cost

SUMMARY_SYSTEM = """\
You summarise, for a reader, the evidence gathered on a claim about tuberculosis research. The
claim is followed by numbered sources. Each source has a side: supports, refutes, or near_misses
(a passage close to the claim that is not evidence for it as asked, with the reason why). Each
gives the paper it comes from and then its text.

- Use only the numbered sources. Add nothing from your own knowledge.
- Write at most two short paragraphs and at most 200 words, in plain text: no markdown, no
  headings, no lists, no bold.
- Say first what supports the claim, then what refutes it, then what the near misses show and
  why they are not evidence for the claim as asked.
- Cite every statement with the numbers of its sources, each in its own brackets, as [2] or
  [1][4]. Use only the numbers given.
- When a side has no sources, say so plainly, as "No source refutes the claim."
- When you cite a source marked RETRACTED, say that it is retracted.
- Never state a conclusion the sources do not carry. When they are few, indirect or mixed, say
  so."""
FIELDS = {"reason": "near miss because", "title": "title", "authors": "authors",
          "journal": "journal", "year": "year", "design": "design",
          "evidence_kind": "evidence kind"}
# one block per source, blank-line separated; a field's line only when it is given
USER_LAYOUT = "CLAIM: {claim}\n\n[{n}] {side}\n{label}: {value}\nRETRACTED\ntext: {text}"
PROMPT_SHA = sha(SUMMARY_SYSTEM + USER_LAYOUT + json.dumps(FIELDS) + SUMMARY_MODEL
                 + SUMMARY_EFFORT)


class Source(BaseModel):
    n: int = Field(ge=1, le=1000)
    side: Literal["supports", "refutes", "near_misses"]
    text: str = Field(min_length=1, max_length=4000)
    title: str | None = None
    authors: str | None = None
    journal: str | None = None
    year: int | None = None
    design: str | None = None
    evidence_kind: str | None = None
    reason: str | None = None  # a near miss's
    retracted: bool = False


class SummaryRequest(BaseModel):
    claim: str = Field(min_length=3, max_length=590)
    sources: list[Source] = Field(min_length=1, max_length=120)


def source_block(s: Source) -> str:
    rows = [f"[{s.n}] {s.side}"]
    rows += [f"{label}: {v}" for f, label in FIELDS.items() if (v := getattr(s, f))]
    if s.retracted:
        rows.append("RETRACTED")
    return "\n".join([*rows, f"text: {s.text}"])


def user_text(req: SummaryRequest) -> str:
    return "\n\n".join([f"CLAIM: {req.claim}", *map(source_block, req.sources)])


def summary_params(req: SummaryRequest) -> dict:
    return {"model": SUMMARY_MODEL, "max_tokens": 16000, "system": SUMMARY_SYSTEM,
            "messages": [{"role": "user", "content": user_text(req)}],
            "thinking": {"type": "adaptive"}, "output_config": {"effort": SUMMARY_EFFORT}}


def summarize(con: sqlite3.Connection, stream_call: StreamCall,
              req: SummaryRequest) -> Iterator[tuple[str, object]]:
    """("delta", text) as Claude writes, then ("done", cost) or ("error", why); cached on req."""
    key = Key("summary", SUMMARY_MODEL, PROMPT_SHA, sha(req.model_dump_json()))
    if (hit := get(con, key)) is not None:
        yield "delta", hit["response"]["text"]
        yield "done", {"cost_usd": 0.0, "cached": True,
                       "model": hit["response"]["usage"]["served_by"]}
        return
    t0 = time.perf_counter()
    pieces, info = [], None
    for x in stream_call(summary_params(req)):
        if isinstance(x, dict):
            info = x
        else:
            pieces.append(x)
            yield "delta", x
    text = "".join(pieces)
    if info["refusal"]:  # not stored, so it can be asked again
        yield "error", f"refused ({info['refusal']})"
        return
    if not text:
        yield "error", f"no summary (stop_reason {info['stop_reason']}); try again"
        return
    # ponytail: only a complete answer is stored; a stream that fails or whose reader leaves
    # part-way keeps nothing, though the part written is billed. Storing and resuming partial
    # text is the upgrade.
    usd = cost(SUMMARY_MODEL, info)
    put(con, key, {"text": text, "usage": {k: info[k] for k in
                                           ("input_tokens", "output_tokens", "served_by")}},
        time.perf_counter() - t0, usd)
    yield "done", {"cost_usd": round(usd, 6), "cached": False, "model": info["served_by"]}
