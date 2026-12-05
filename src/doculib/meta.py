"""Ranking metadata filled offline: iCite citation counts and Jev's study design."""

import argparse
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from doculib.config import ICITE, ICITE_BATCH, JEV_MODEL, JEV_URL, JEV_WORKERS, PAPERS
from doculib.db import connect
from doculib.folders import read_blocks, read_lines
from doculib.jev import post_json
from doculib.llm import load_env, require
from doculib.pmc import retrying_get
from doculib.rank import DESIGNS, design_from_types
from doculib.retrieve import PAPER_FROM

DESIGN_QUESTION = {"design": {
    "type": "choice",
    "instructions": "What is the study design of this paper, judged from its title and abstract?",
    "criteria": {
        "meta_analysis": "A meta-analysis or pooled analysis of several studies.",
        "rct": "A randomized controlled trial in humans.",
        "cohort": "An observational cohort or longitudinal study in humans, prospective or"
                  " retrospective.",
        "case_control": "A case-control study in humans.",
        "cross_sectional": "A cross-sectional study or survey in humans, including diagnostic"
                           " accuracy studies.",
        "ecological": "A population-level or modelling study without individual-level data.",
        "surveillance": "Routine surveillance, programme or registry data reported descriptively.",
        "review": "A narrative or systematic review, guideline or book chapter that reports no new"
                  " data.",
        "animal": "Experiments in animals, such as mouse, guinea pig, rabbit, zebrafish or"
                  " non-human primate infection models.",
        "in_vitro": "Laboratory experiments on bacteria, cells, enzymes or molecules, including"
                    " genomics and computational work, with no animal or human subjects.",
        "case_report": "A report of one patient or a small case series.",
        "opinion": "An editorial, commentary, letter, news item or historical piece.",
        "other": "None of the above, or the text is too short to tell."}}}


def fetch_citations(con: sqlite3.Connection, http: httpx.Client, *, refresh: bool = False,
                    pause: float = 0.2) -> int:
    """iCite's citation count for every PMID without one (all with `refresh`); returns how many."""
    pmids = [r[0] for r in con.execute(
        f"SELECT DISTINCT d.pmid FROM {PAPER_FROM} WHERE ? OR m.citations IS NULL ORDER BY d.pmid",
        (refresh,))]
    get, stored = retrying_get(http), 0
    for i in range(0, len(pmids), ICITE_BATCH):
        chunk = pmids[i:i + ICITE_BATCH]
        r = get(f"{ICITE}?pmids={','.join(map(str, chunk))}&fl=pmid,citation_count")
        r.raise_for_status()
        rows = [(x["pmid"], x["citation_count"]) for x in r.json()["data"]]
        if not all(isinstance(v, int) for row in rows for v in row):
            raise ValueError(f"iCite reply for PMIDs {chunk[0]}..{chunk[-1]} is not the shape"
                             " this code reads")
        con.executemany("INSERT INTO paper_meta (pmid, citations) VALUES (?, ?)"
                        " ON CONFLICT(pmid) DO UPDATE SET citations = excluded.citations", rows)
        con.commit()
        stored += len(rows)
        time.sleep(pause)
    return stored


def design_of(raw: dict) -> tuple[str, float]:
    """Jev's design and its probability; a refusal or an undeclared option is ("other", 0.0)."""
    a = raw["answers"].get("design") or {}
    if a.get("type") != "choice" or a.get("choice") not in DESIGNS:
        return "other", 0.0
    return a["choice"], float((a.get("probabilities") or {}).get(a["choice"], 0.0))


def state_of(pid: str, title: str, root: Path) -> str:
    lines = [x for b in read_blocks(pid, root) if b["kind"] == "abstract"
             for x in read_lines(pid, b["first"], b["last"], root)]
    return f"TITLE: {title}\nABSTRACT: {' '.join(lines) or 'none'}"


def classify_designs(con: sqlite3.Connection, http: httpx.Client, *, root: Path = PAPERS,
                     max_usd: float, limit: int | None = None, workers: int = JEV_WORKERS,
                     batch: int = 500) -> dict:
    """Jev's design for every paper PubMed's types leave silent, newest full text first."""
    todo = [(pid, pmid, title) for pid, pmid, title, types in con.execute(
        f"SELECT d.id, d.pmid, d.title, d.pub_types FROM {PAPER_FROM} WHERE m.design IS NULL"
        " ORDER BY d.has_fulltext DESC, d.year DESC, d.pmid")
        if design_from_types(json.loads(types)) is None]
    headers = {"Authorization": f"Bearer {require('OPENROUTER_API_KEY')}"}

    def one(paper):
        pid, pmid, title = paper
        body = {"model": JEV_MODEL, "state": state_of(pid, title, root),
                "questions": DESIGN_QUESTION}
        try:
            return pmid, post_json(http, JEV_URL, body, headers)
        except Exception:  # noqa: BLE001 - counted; the paper stays undone for the next run
            return pmid, None

    done = failed = 0
    spent = 0.0
    work = todo[:limit]
    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(work), batch):
            if spent >= max_usd:
                break
            rows, n_failed = [], 0
            for pmid, raw in pool.map(one, work[i:i + batch]):
                if raw is None:
                    n_failed += 1
                    continue
                spent += float((raw.get("usage") or {}).get("cost") or 0)
                rows.append((pmid, *design_of(raw)))
            con.executemany("INSERT INTO paper_meta (pmid, design, design_p) VALUES (?, ?, ?)"
                            " ON CONFLICT(pmid) DO UPDATE SET design = excluded.design,"
                            " design_p = excluded.design_p", rows)
            con.commit()
            done, failed = done + len(rows), failed + n_failed
            print(f"done {done} failed {failed} spent ${spent:.4f}", flush=True)
            if not rows:
                print("every call in this batch failed; stopping", flush=True)
                break
    return {"done": done, "failed": failed, "spent_usd": spent, "remaining": len(todo) - done}


def status(con: sqlite3.Connection) -> dict:
    by_source = {"pubmed": 0, "jev": 0, "none": 0}
    n = cited = 0
    for types, design, citations in con.execute(
            f"SELECT d.pub_types, m.design, m.citations FROM {PAPER_FROM}"):
        n, cited = n + 1, cited + (citations is not None)
        by_source["pubmed" if design_from_types(json.loads(types)) else
                  "jev" if design else "none"] += 1
    return {"documents": n, "with_citations": cited, "design_by_source": by_source}


def main(argv: list[str] | None = None) -> None:
    load_env()
    ap = argparse.ArgumentParser(prog="python -m doculib.meta")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("citations").add_argument("--refresh", action="store_true")
    d = sub.add_parser("design")
    d.add_argument("--max-usd", type=float, required=True)
    d.add_argument("--limit", type=int)
    sub.add_parser("status")
    a = ap.parse_args(argv)
    con = connect()
    if a.cmd == "status":
        res = status(con)
    else:
        with httpx.Client(timeout=60, headers={"User-Agent": "doculib"}) as http:
            if a.cmd == "citations":
                res = {"stored": fetch_citations(con, http, refresh=a.refresh)}
            else:
                res = classify_designs(con, http, max_usd=a.max_usd, limit=a.limit)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
