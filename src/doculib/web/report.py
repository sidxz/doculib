"""A past answer as a PDF: the claim, how it was read, the summary, the evidence by year and each
side's passages, as answer.typ lays them out. Every word goes in as JSON data, never as Typst
markup, so nothing in a claim or a passage is read as a command."""

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import typst

from doculib.summary import author_line

TEMPLATE = (Path(__file__).parent.parent / "static" / "answer.typ").read_bytes()
SIDES = (("supports", "Supporting"), ("refutes", "Refuting"), ("near_misses", "Near misses"))
YEAR_SIDES = (("supports", "Supports"), ("refutes", "Refutes"))  # as the page's chart
STAGES = (  # as the page's cost table
    ("claim", "Reads the claim"),
    ("jev", "Jev filters"),
    ("judge", "Judges passages"),
    ("reread", "Re-reads flagged passages"),
)
DESIGN = {  # as the page's DESIGN; any other is its words
    "meta_analysis": "meta-analysis",
    "rct": "RCT",
    "case_control": "case-control",
    "cross_sectional": "cross-sectional",
    "animal": "animal study",
    "case_report": "case report",
    "other": "other design",
}


def pdf(run: dict[str, Any], by: str, tz: str = "UTC") -> bytes:
    """The PDF of `run`, an answered run with its passages' lines read back and its summary,
    exported by `by` now, its times in time zone `tz` (UTC when it is none)."""
    data = json.dumps(report(run, by, zone(tz)))
    # the fonts Typst carries, not the machine's: the same PDF on every host
    return typst.compile(TEMPLATE, sys_inputs={"data": data}, ignore_system_fonts=True)


def filename(run: dict[str, Any]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", run["response"]["claim"].lower())[:60].strip("-")
    return f"doculib-{slug or 'answer'}.pdf"


def zone(tz: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz)
    except (ValueError, OSError, ZoneInfoNotFoundError):  # OSError: a folder such as "America"
        return ZoneInfo("UTC")


def when(at: datetime, tz: ZoneInfo) -> str:
    return f"{at.astimezone(tz):%Y-%m-%d %H:%M %Z}"


def words(value: str) -> str:
    return value.replace("_", " ")


def report(run: dict[str, Any], by: str, tz: ZoneInfo) -> dict[str, Any]:
    r, s, c = run["response"], run.get("summary"), run["response"]["typed_claim"]
    numbers = {x["passage_id"]: x["n"] for x in s["sources"]} if s else {}
    chips = [
        {"k": "entity", "v": e["name"], "also": ", ".join(e["synonyms"]) or None}
        for e in c["entities"]
    ]
    chips.append({"k": "organism", "v": c["organism"] or "none named"})
    chips += [{"k": "condition", "v": x} for x in c["conditions"]]
    chips += [{"k": "excludes", "v": x} for x in c["exclusions"]]
    return {
        "title": f"DocuLib: {r['claim']}",
        "by": by,
        "exported": when(datetime.now(UTC), tz),
        "claim": r["claim"],
        "read_as": c["claim"],
        "chips": chips,
        "summary": s and summary(s),
        "years": years(r),
        "sides": [
            {"side": k, "name": name, "count": len(r[k]), "papers": papers(r[k], numbers)}
            for k, name in SIDES
        ],
        "run": {
            "id": r["id"],
            "asked": when(datetime.fromisoformat(run["started_at"]), tz),
            "models": models(r, s),
        },
    }


def models(r: dict[str, Any], s: dict[str, Any] | None) -> list[dict[str, str]]:
    """Each step's model: those that answered (a fallback among them), else the one asked."""
    by_stage = r["cost"]["by_stage"]
    steps = [
        {"step": name, "model": ", ".join(by_stage[k]["served"]) or by_stage[k]["model"] or "-"}
        for k, name in STAGES
        if by_stage.get(k)
    ]
    if s:
        steps.append({"step": "Writes the summary", "model": s["model"]})
    return steps


def summary(s: dict[str, Any]) -> dict[str, Any]:
    label = s["label"] or ""
    lean = "yes" if "yes" in label.lower() else "no" if "no" in label.lower() else "unsure"
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", s["text"]) if p.strip()]
    return {"label": s["label"], "lean": lean, "paragraphs": paragraphs}


def years(r: dict[str, Any]) -> dict[str, Any] | None:
    """The page's chart: papers per year on each side, darker for more; None with no dates."""
    tally: dict[str, dict[int, set[str]]] = {k: {} for k, _ in YEAR_SIDES}
    undated = set()
    for k, _ in YEAR_SIDES:
        for item in r[k]:
            p = item["paper"]
            if p.get("year"):
                tally[k].setdefault(p["year"], set()).add(p["id"])
            else:
                undated.add(p["id"])
    dated = [y for t in tally.values() for y in t]
    if not dated:
        return None
    span = list(range(min(dated), max(dated) + 1))
    most = max(len(ids) for t in tally.values() for ids in t.values())

    def shade(n: int) -> int:  # how much lighter than the side's colour: the page's color-mix
        return round(75 - 75 * n / most)

    def labelled(i: int, y: int) -> bool:  # the ends and every fifth year, as the page
        return len(span) <= 12 or i in (0, len(span) - 1) or (y % 5 == 0 and 1 < i < len(span) - 2)

    return {
        "labels": [str(y) if labelled(i, y) else None for i, y in enumerate(span)],
        "rows": [
            {
                "side": k,
                "name": name,
                "cells": [shade(len(tally[k][y])) if y in tally[k] else None for y in span],
            }
            for k, name in YEAR_SIDES
        ],
        "legend": [{"n": n, "shade": shade(n)} for n in sorted({1, math.ceil(most / 2), most})],
        "undated": len(undated),
    }


def papers(items: list[dict[str, Any]], numbers: dict[str, int]) -> list[dict[str, Any]]:
    """Each paper once, in the answer's order, with all its passages on this side."""
    by_paper: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        by_paper.setdefault(item["paper"]["id"], []).append(item)
    return [paper(its, numbers) for its in by_paper.values()]


def paper(items: list[dict[str, Any]], numbers: dict[str, int]) -> dict[str, Any]:
    p = items[0]["paper"]
    cite = ", ".join(
        str(x) for x in (author_line(p.get("authors")), p.get("journal"), p.get("year")) if x
    )
    url = (
        f"https://pmc.ncbi.nlm.nih.gov/articles/{quote(p['pmcid'])}/"
        if p.get("pmcid")
        else f"https://pubmed.ncbi.nlm.nih.gov/{p['pmid']}/"
        if p.get("pmid")
        else None
    )
    citations = p.get("citations")
    return {
        "title": p.get("title") or p["id"],
        "retracted": p.get("is_retracted") is True,
        "badges": [
            b
            for b in (
                DESIGN.get(p["design"], words(p["design"])) if p.get("design") else None,
                None if p.get("has_fulltext") else "abstract only",
            )
            if b
        ],
        "cite": re.sub(r"\.?$", ".", cite) if cite else None,
        "id": p["id"],
        "url": url,
        "doi": p.get("doi"),
        "doi_url": "https://doi.org/" + "/".join(quote(x, safe="") for x in p["doi"].split("/"))
        if p.get("doi")
        else None,
        "citations": None
        if citations is None
        else f"{citations} citation{'' if citations == 1 else 's'}",
        "items": [
            {
                "n": numbers.get(item["passage_id"]),
                "badges": [
                    b for b in (words(item.get("evidence_kind") or ""), item.get("strength")) if b
                ],
                "passage": passage(item),
                "reason": item.get("reason"),
                "note": item.get("note"),
                "section": item.get("section"),
            }
            for item in items
        ],
    }


def passage(item: dict[str, Any]) -> list[dict[str, Any]]:
    """The whole passage in runs of lines, each marked or not as an evidence sentence; the
    evidence alone when its paper's lines are gone."""
    lines, marked = item.get("context") or [], set(item.get("evidence_lines") or [])
    if not lines:
        return [{"t": item.get("evidence") or "", "mark": False}]
    runs: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        mark = item["lines"][0] + i in marked
        if runs and runs[-1]["mark"] == mark:
            runs[-1]["t"] += " " + line
        else:
            runs.append({"t": line, "mark": mark})
    return runs
