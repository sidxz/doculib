"""Passages: line ranges of a paper folder, cut to the word window."""

import hashlib
from dataclasses import dataclass
from itertools import groupby
from typing import Any

from doculib.config import MAX_WORDS, MIN_WORDS


@dataclass(frozen=True)
class Passage:
    id: str  # "<paper_id>:<first>-<last>"
    paper_id: str
    first: int
    last: int
    section: str  # path joined by " > "
    kind: str  # abstract, body, caption or table
    n_words: int
    sha: str


def make_passages(paper_id: str, blocks: list[dict[str, Any]], lines: list[str]) -> list[Passage]:
    """`blocks` as read_blocks returns them; `lines` the whole content.lines."""
    out: list[Passage] = []

    def emit(first: int, last: int, section: list[str], kind: str) -> None:
        text = lines[first - 1 : last]
        out.append(
            Passage(
                f"{paper_id}:{first}-{last}",
                paper_id,
                first,
                last,
                " > ".join(section),
                kind,
                sum(len(x.split()) for x in text),
                hashlib.sha1("\n".join(text).encode(), usedforsecurity=False).hexdigest()[:16],
            )
        )

    def words(n: int) -> int:
        return len(lines[n - 1].split())

    # neighbouring paras of one section, and all abstract blocks, run together
    def run_key(ib: tuple[int, dict[str, Any]]) -> object:
        i, b = ib
        return (b["kind"], tuple(b["section"])) if b["kind"] in ("para", "abstract") else i

    for _, group in groupby(enumerate(blocks), key=run_key):
        run = [b for _, b in group]
        kind, section = run[0]["kind"], run[0]["section"]
        if kind == "abstract":
            emit(run[0]["first"], run[-1]["last"], ["Abstract"], "abstract")
        elif kind == "caption":
            emit(run[0]["first"], run[0]["last"], section, "caption")
        elif kind == "table":  # runs of rows up to MAX_WORDS
            start, n_words = None, 0
            for n in range(run[0]["first"], run[0]["last"] + 1):
                if start is not None and n_words + words(n) > MAX_WORDS:
                    emit(start, n - 1, section, "table")
                    start, n_words = None, 0
                start = n if start is None else start
                n_words += words(n)
            if start is not None:
                emit(start, run[0]["last"], section, "table")
        elif kind == "para":
            start, n_words = None, 0
            for b in run:
                for n in range(b["first"], b["last"] + 1):
                    if start is not None and n_words + words(n) > MAX_WORDS:
                        emit(start, n - 1, section, "body")
                        start, n_words = None, 0
                    start = n if start is None else start
                    n_words += words(n)
                if start is not None and n_words >= MIN_WORDS:  # close at a paragraph end
                    emit(start, b["last"], section, "body")
                    start, n_words = None, 0
            if start is not None:
                emit(start, run[-1]["last"], section, "body")
        # a title makes no passage
    return out
