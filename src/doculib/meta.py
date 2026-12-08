"""Ranking metadata filled offline: iCite citation counts and Jev's study design."""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from pymongo import UpdateOne

from doculib.config import ICITE, ICITE_BATCH, JEV_MODEL, JEV_URL, JEV_WORKERS, PAPERS
from doculib.db import Db, connect
from doculib.folders import read_blocks, read_lines
from doculib.jev import post_json
from doculib.llm import load_env, require
from doculib.logs import configure
from doculib.pmc import retrying_get
from doculib.rank import DESIGNS, design_from_types

DESIGN_QUESTION = {
    "design": {
        "type": "choice",
        "instructions": "What is the study design of this paper, judged from its title and"
        " abstract?",
        "criteria": {
            "meta_analysis": "A meta-analysis or pooled analysis of several studies.",
            "rct": "A randomized controlled trial in humans.",
            "cohort": "An observational cohort or longitudinal study in humans, prospective or"
            " retrospective.",
            "case_control": "A case-control study in humans.",
            "cross_sectional": "A cross-sectional study or survey in humans, including diagnostic"
            " accuracy studies.",
            "ecological": "A population-level or modelling study without individual-level data.",
            "surveillance": "Routine surveillance, programme or registry data reported"
            " descriptively.",
            "review": "A narrative or systematic review, guideline or book chapter that reports"
            " no new data.",
            "animal": "Experiments in animals, such as mouse, guinea pig, rabbit, zebrafish or"
            " non-human primate infection models.",
            "in_vitro": "Laboratory experiments on bacteria, cells, enzymes or molecules, including"
            " genomics and computational work, with no animal or human subjects.",
            "case_report": "A report of one patient or a small case series.",
            "opinion": "An editorial, commentary, letter, news item or historical piece.",
            "other": "None of the above, or the text is too short to tell.",
        },
    }
}


class ICiteError(Exception):
    pass


def _papers(db: Db, pmids: list[int] | None, *fields: str) -> list[tuple[dict, dict]]:
    """(paper, its paper_meta or {}) for every corpus paper, of the papers in `pmids` when
    given, where one upload stands in for a PMID the corpus lacks (ranking metadata is per
    PMID); each paper with `fields` only."""
    only = None if pmids is None else {"$in": [int(n) for n in pmids]}
    meta = {m["_id"]: m for m in db.paper_meta.find({} if only is None else {"_id": only})}
    proj = {"pmid": 1, **dict.fromkeys(fields, 1)}
    docs = list(db.papers.find({} if only is None else {"pmid": only}, proj))
    if only is not None:
        held = {d["pmid"] for d in docs}
        docs += {
            d["pmid"]: d for d in db.uploads.find({"pmid": only}, proj) if d["pmid"] not in held
        }.values()
    return [(d, meta.get(d["pmid"], {})) for d in docs]


def _store(db: Db, rows: list[tuple[int, dict]]) -> None:
    """Set each PMID's fields in paper_meta, leaving its other fields as they are."""
    if rows:
        db.paper_meta.bulk_write(
            [UpdateOne({"_id": pmid}, {"$set": fields}, upsert=True) for pmid, fields in rows]
        )


def fetch_citations(
    db: Db,
    http: httpx.Client,
    *,
    refresh: bool = False,
    pause: float = 0.2,
    pmids: list[int] | None = None,
) -> int:
    """iCite's citation count for every PMID without one (all with `refresh`), of the papers in
    `pmids` when given; returns how many."""
    pmids = sorted(
        {d["pmid"] for d, m in _papers(db, pmids) if refresh or m.get("citations") is None}
    )
    get, stored = retrying_get(http), 0
    for i in range(0, len(pmids), ICITE_BATCH):
        chunk = pmids[i : i + ICITE_BATCH]
        r = get(f"{ICITE}?pmids={','.join(map(str, chunk))}&fl=pmid,citation_count")
        r.raise_for_status()
        reply = r.json()
        if not isinstance(reply, dict) or not isinstance(reply.get("data"), list):
            raise ICiteError(f"iCite reply for PMIDs {chunk[0]}..{chunk[-1]} has no data list")
        for x in reply["data"]:
            if not (
                isinstance(x, dict)
                and isinstance(x.get("pmid"), int)
                and isinstance(x.get("citation_count"), int | None)
            ):
                raise ICiteError(f"iCite entry not understood: {x!r}")
        # a null count is iCite not knowing; the field stays null
        rows = [
            (x["pmid"], {"citations": x["citation_count"]})
            for x in reply["data"]
            if x.get("citation_count") is not None
        ]
        _store(db, rows)
        stored += len(rows)
        time.sleep(pause)
    return stored


def design_of(raw: dict) -> tuple[str, float]:
    """Jev's design and its probability; anything but a well-formed declared choice is
    ("other", 0.0), so a paid reply is never asked again."""
    a = raw["answers"].get("design")
    if not isinstance(a, dict) or a.get("type") != "choice" or a.get("choice") not in DESIGNS:
        return "other", 0.0
    probs = a.get("probabilities")
    p = probs.get(a["choice"]) if isinstance(probs, dict) else None
    return (a["choice"], float(p)) if isinstance(p, int | float) else ("other", 0.0)


def cost_of(raw: dict) -> float:
    """The reply's `usage.cost`, or 0.0 when it carries no finite, non-negative number."""
    c = usage.get("cost") if isinstance(usage := raw.get("usage"), dict) else None
    ok = isinstance(c, int | float) and not isinstance(c, bool) and math.isfinite(c) and c >= 0
    return float(c) if ok else 0.0


def state_of(pid: str, title: str, root: Path) -> str:
    lines = [
        x
        for b in read_blocks(pid, root)
        if b["kind"] == "abstract"
        for x in read_lines(pid, b["first"], b["last"], root)
    ]
    return f"TITLE: {title}\nABSTRACT: {' '.join(lines) or 'none'}"


def classify_designs(
    db: Db,
    http: httpx.Client,
    *,
    root: Path = PAPERS,
    max_usd: float,
    limit: int | None = None,
    workers: int = JEV_WORKERS,
    batch: int = 500,
    pmids: list[int] | None = None,
) -> dict:
    """Jev's design for every paper PubMed's types leave silent, of the papers in `pmids` when
    given, newest full text first."""
    silent = [
        d
        for d, m in _papers(db, pmids, "title", "pub_types", "has_fulltext", "year")
        if m.get("design") is None and design_from_types(d["pub_types"]) is None
    ]
    silent.sort(
        key=lambda d: (not d["has_fulltext"], d["year"] is None, -(d["year"] or 0), d["pmid"])
    )
    todo = [(d["_id"], d["pmid"], d["title"]) for d in silent]
    headers = {"Authorization": f"Bearer {require('OPENROUTER_API_KEY')}"}

    def one(paper):
        pid, pmid, title = paper
        try:  # a missing folder fails before anything is paid for
            body = {
                "model": JEV_MODEL,
                "state": state_of(pid, title, root),
                "questions": DESIGN_QUESTION,
            }
            raw = post_json(http, JEV_URL, body, headers)
            return (pmid, *design_of(raw)), cost_of(raw)
        except Exception:  # noqa: BLE001 - counted; the paper stays undone for the next run,
            return None  # and one bad paper never discards the rest of its batch

    done = failed = 0
    spent = 0.0
    work = todo[:limit]
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(work), batch):
            if spent >= max_usd:
                break
            results = list(pool.map(one, work[i : i + batch]))
            rows = [r[0] for r in results if r]
            n_failed, batch_cost = results.count(None), sum(r[1] for r in results if r)
            spent += batch_cost
            _store(db, [(pmid, {"design": d, "design_p": p}) for pmid, d, p in rows])
            done, failed = done + len(rows), failed + n_failed
            print(f"done {done} failed {failed} spent ${spent:.4f}", flush=True)
            if not rows:
                print("every call in this batch failed; stopping", flush=True)
                break
            if not batch_cost:
                print(
                    "no reply in this batch carried a cost, so the spend cap cannot hold; stopping",
                    flush=True,
                )
                break
    return {"done": done, "failed": failed, "spent_usd": spent, "remaining": len(todo) - done}


def status(db: Db) -> dict:
    by_source = {"pubmed": 0, "jev": 0, "none": 0}
    n = cited = 0
    for d, m in _papers(db, None, "pub_types"):
        n, cited = n + 1, cited + (m.get("citations") is not None)
        by_source[
            "pubmed" if design_from_types(d["pub_types"]) else "jev" if m.get("design") else "none"
        ] += 1
    return {"documents": n, "with_citations": cited, "design_by_source": by_source}


def main(argv: list[str] | None = None) -> None:
    configure()
    load_env()
    ap = argparse.ArgumentParser(prog="python -m doculib.meta")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("citations").add_argument("--refresh", action="store_true")
    d = sub.add_parser("design")
    d.add_argument("--max-usd", type=float, required=True)
    d.add_argument("--limit", type=int)
    sub.add_parser("status")
    a = ap.parse_args(argv)
    db = connect()
    if a.cmd == "status":
        res = status(db)
    else:
        with httpx.Client(timeout=60, headers={"User-Agent": "doculib"}) as http:
            if a.cmd == "citations":
                res = {"stored": fetch_citations(db, http, refresh=a.refresh)}
            else:
                res = classify_designs(db, http, max_usd=a.max_usd, limit=a.limit)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
