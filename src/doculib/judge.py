"""Steps 1 to 5 end to end: typed claim, guarded candidates, Jev's drop, Claude's verdict."""

import argparse
import itertools
import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import httpx

from doculib.claims import Claim, claim_sha, parse_claim, search_query
from doculib.config import CANDIDATES, DB, DROP, JUDGE_MODEL, PAPERS
from doculib.decisions import get, open_decisions
from doculib.jev import JEV_PROMPT_SHA, JevDecision, jev_all
from doculib.llm import Call, anthropic_client, call_claude, load_env
from doculib.retrieve import Candidate, Search, candidates, real_search
from doculib.verdict import (
    Checked,
    Refusal,
    claude_all,
    evidence_text,
    route,
    route_parts,
    verdict_key,
)

STRENGTH = {"strong": 0, "moderate": 1, "weak": 2}


@dataclass
class Item:
    passage_id: str
    paper: dict
    section: str
    kind: str
    lines: list[int]
    text: list[str]
    evidence: list[int]
    evidence_text: list[str]
    bucket: str
    flagged: bool
    reason: str | None
    provisional: bool
    decided_by: str
    jev: dict | None
    verdict: dict | None
    score: float


@dataclass
class Judgement:
    claim: Claim
    supports: list[Item]
    refutes: list[Item]
    near_misses: list[Item]
    provisional: list[Item]
    counts: dict
    timing_ms: dict

    def to_json(self) -> dict:
        return {"claim": self.claim.model_dump(),
                **{k: [asdict(i) for i in getattr(self, k)]
                   for k in ("supports", "refutes", "near_misses", "provisional")},
                "counts": self.counts, "timing_ms": self.timing_ms}


def dropped(d: JevDecision | None, drop: tuple[float, str, str] | None) -> bool:
    """Drop only on a threshold calibrated on this prompt and this served model."""
    return (drop is not None and d is not None and d.served_model == drop[2]
            and JEV_PROMPT_SHA == drop[1] and d.relevant < drop[0])


def _item(c: Candidate, jd: JevDecision | None, result: Checked | Refusal | None) -> Item:
    base = {"passage_id": c.passage_id, "paper": c.paper, "section": c.section, "kind": c.kind,
            "lines": [c.first, c.last], "text": c.lines, "score": c.score,
            "jev": asdict(jd) if jd else None}
    if isinstance(result, Checked):
        r = route(result.verdict)
        return Item(**base, evidence=result.evidence, evidence_text=evidence_text(result, c),
                    bucket=r.bucket, flagged=r.flagged or not result.evidence, reason=r.reason,
                    provisional=False, decided_by="claude", verdict=result.verdict.model_dump())
    if jd is None:
        return Item(**base, evidence=[], evidence_text=[], bucket="undecided", flagged=True,
                    reason=None, provisional=True, decided_by="jev", verdict=None)
    r = route_parts(jd.stance, jd.same_entity, jd.same_organism, jd.meets_conditions)
    return Item(**base, evidence=[], evidence_text=[], bucket=r.bucket, flagged=r.flagged,
                reason=r.reason, provisional=True, decided_by="jev", verdict=None)


def judge(text: str, edition: str, *, con: sqlite3.Connection, search_fn: Search,
          http: httpx.Client, call: Call, model: str = JUDGE_MODEL,
          drop: tuple[float, str, str] | None = DROP, limit: int = CANDIDATES,
          db_path: Path = DB, root: Path = PAPERS) -> Judgement:
    t = [time.perf_counter()]
    claim = parse_claim(con, call, text)
    t.append(time.perf_counter())
    cands = candidates(search_fn(search_query(claim), edition, limit), edition, db_path, root)
    t.append(time.perf_counter())
    jev = jev_all(con, http, claim, cands) if cands else {}
    t.append(time.perf_counter())
    kept = [c for c in cands  # a verdict already paid for is never dropped: the answer must not
            if not dropped(jev[c.passage_id], drop)  # change when Jev is asked a second time
            or get(con, verdict_key(model, claim_sha(claim), c)) is not None]
    verdicts = claude_all(con, call, claim, kept, model) if kept else {}
    t.append(time.perf_counter())

    lists: dict[str, list[Item]] = {"supports": [], "refutes": [], "near_misses": [],
                                    "provisional": []}
    neutral = 0
    for c in kept:
        item = _item(c, jev[c.passage_id], verdicts[c.passage_id])
        if item.provisional:
            lists["provisional"].append(item)
        elif item.bucket == "neutral":
            neutral += 1
        else:
            lists[item.bucket].append(item)
    for items in lists.values():
        items.sort(key=lambda i: (i.flagged, STRENGTH.get((i.verdict or {}).get("strength"), 3),
                                  -i.score))
    results = list(verdicts.values())
    counts = {"candidates": len(cands), "dropped": len(cands) - len(kept),
              "jev_failed": sum(d is None for d in jev.values()),
              "claude_failed": sum(r is None for r in results),
              "refused": sum(isinstance(r, Refusal) for r in results), "neutral": neutral,
              **{k: len(v) for k, v in lists.items()}}
    ms = [round((b - a) * 1000) for a, b in itertools.pairwise(t)]
    timing = dict(zip(("claim", "search", "jev", "claude"), ms)) | {
        "total": round((t[-1] - t[0]) * 1000)}
    return Judgement(claim, **lists, counts=counts, timing_ms=timing)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m doculib.judge")
    ap.add_argument("claim")
    ap.add_argument("--edition", choices=("personal", "public"), default="personal")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    load_env()
    with httpx.Client(timeout=30) as http:
        j = judge(a.claim, a.edition, con=open_decisions(), search_fn=real_search(), http=http,
                  call=partial(call_claude, anthropic_client()), model=a.model)
    if a.json:
        print(json.dumps(j.to_json(), indent=1))
        return
    print(f"claim: {j.claim.claim}\ncounts: {j.counts}\ntiming_ms: {j.timing_ms}")
    for name in ("supports", "refutes", "near_misses", "provisional"):
        print(f"\n== {name} ({len(getattr(j, name))})")
        for i in getattr(j, name):
            flag = " [flagged]" if i.flagged else ""
            why = f" — {i.reason}" if i.reason else ""
            print(f"- {i.paper['id']} ({i.paper['year']}) {i.bucket}{flag}{why}: {i.paper['title']}")
            for s in i.evidence_text:
                print(f"    > {s}")


if __name__ == "__main__":
    main()
