"""Steps 1 to 5 end to end: typed claim, guarded candidates, Jev's drop, Claude's verdict."""

import argparse
import itertools
import json
import time
from collections.abc import Generator
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import structlog

from doculib.claims import Claim, claim_key, claim_sha, parse_claim, search_query
from doculib.config import (
    CANDIDATES,
    CLAIM_MODEL,
    DROP,
    DROP_VALIDATED,
    EXPERIMENT,
    JUDGE_MODEL,
    PAPERS,
)
from doculib.db import Db, connect
from doculib.decisions import costs, get
from doculib.jev import JEV_PROMPT_SHA, JevDecision, jev_all, jev_key
from doculib.llm import Call, load_env, make_call
from doculib.logs import configure
from doculib.rank import weight
from doculib.reread import needs_reread, read_paper, reread_step, unchanged, usable
from doculib.retrieve import Candidate, Search, candidates, real_search
from doculib.verdict import (
    Checked,
    Refusal,
    claude_iter,
    evidence_text,
    route,
    route_parts,
    verdict_key,
)

Events = Generator[tuple[str, object], None, None]  # closing one early keeps what was paid for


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
    weight: float
    reread: dict | None = (
        None  # {"was": the first verdict's routing, "context_lines", "context_text"}
    )


@dataclass
class Judgement:
    claim: Claim
    supports: list[Item]
    refutes: list[Item]
    near_misses: list[Item]
    neutral: list[Item]
    provisional: list[Item]
    counts: dict
    timing_ms: dict
    model: str
    cost: dict
    gate: dict | None
    retrieved: list[dict] = field(default_factory=list)  # every candidate, dropped or kept

    def to_json(self) -> dict:
        return {
            "claim": self.claim.model_dump(),
            **{
                k: [asdict(i) for i in getattr(self, k)]
                for k in ("supports", "refutes", "near_misses", "neutral", "provisional")
            },
            "counts": self.counts,
            "timing_ms": self.timing_ms,
            "model": self.model,
            "cost": self.cost,
            "gate": self.gate,
        }


def dropped(d: JevDecision | None, drop: tuple[float, str, str] | None) -> bool:
    """Drop only on a threshold calibrated on this prompt and this served model."""
    return (
        drop is not None
        and d is not None
        and d.served_model == drop[2]
        and JEV_PROMPT_SHA == drop[1]
        and d.relevant < drop[0]
    )


def ranked(items: list[Item]) -> list[Item]:
    """Retracted last, flagged after the rest, then the heaviest; ties by score, then by id."""
    return sorted(
        items, key=lambda i: (i.paper["is_retracted"], i.flagged, -i.weight, -i.score, i.passage_id)
    )


def _item(
    c: Candidate, jd: JevDecision | None, result: Checked | Refusal | None, organism_named: bool
) -> Item:
    strength = result.verdict.strength if isinstance(result, Checked) else None
    base = {
        "passage_id": c.passage_id,
        "paper": c.paper,
        "section": c.section,
        "kind": c.kind,
        "lines": [c.first, c.last],
        "text": c.lines,
        "score": c.score,
        "jev": asdict(jd) if jd else None,
        "weight": weight(
            strength, c.paper["design"], c.paper["citations"], c.paper["is_retracted"]
        ),
    }
    if isinstance(result, Checked):
        r = route(result.verdict, organism_named=organism_named)
        return Item(
            **base,
            evidence=result.evidence,
            evidence_text=evidence_text(result, c),
            bucket=r.bucket,
            flagged=r.flagged or (r.bucket != "neutral" and not result.evidence),
            reason=r.reason,
            provisional=False,
            decided_by="claude",
            verdict=result.verdict.model_dump(),
        )
    if jd is None:
        return Item(
            **base,
            evidence=[],
            evidence_text=[],
            bucket="undecided",
            flagged=True,
            reason=None,
            provisional=True,
            decided_by="none",
            verdict=None,
        )
    r = route_parts(
        jd.stance,
        jd.same_entity,
        jd.same_organism,
        jd.meets_conditions,
        organism_named=organism_named,
    )
    if not organism_named:  # as verdict.check does for Claude; the cached reply keeps Jev's answer
        base["jev"]["same_organism"] = "not_stated"
    return Item(
        **base,
        evidence=[],
        evidence_text=[],
        bucket=r.bucket,
        flagged=r.flagged,
        reason=r.reason,
        provisional=True,
        decided_by="jev",
        verdict=None,
    )


def reread_outcome(first: Item, now: Item) -> str:
    """The tally a re-read falls under: a move to the other side is counted apart."""
    if now.bucket in ("neutral", "near_misses"):
        return now.bucket
    if now.bucket != first.bucket:
        return "flipped"
    return "still_flagged" if now.flagged else "cleared"


class ReferenceClaim(Exception):
    """A fresh ask of one of the experiment's claims, whose stored answers are its yardstick."""


def reference_shas(path: Path = EXPERIMENT / "run.json") -> set[str]:
    if not path.exists():
        return set()
    return {c.get("claim_sha") for c in json.loads(path.read_text())["claims"]}


log = structlog.get_logger(__name__)


def judge_events(
    text: str,
    edition: str,
    *,
    db: Db,
    search_fn: Search,
    http: httpx.Client,
    call: Call,
    model: str = JUDGE_MODEL,
    claim_model: str = CLAIM_MODEL,
    fresh: bool = False,
    reread: bool = False,
    drop: tuple[float, str, str] | None = DROP,
    limit: int = CANDIDATES,
    root: Path = PAPERS,
    viewer: str | None = None,
) -> Events:
    """("claim", Claim); ("provisional", dict); ("verdict", Item) per kept candidate as its
    verdict lands; with `reread`, when the judge flagged any, ("rereading", dict) and ("reread",
    Item) per flagged passage as its re-read with the whole paper lands (the first item when it
    failed); ("done", Judgement). `fresh` reads nothing from the cache: every step is asked again
    and its answers stored in place of the old ones. Searches as `viewer` (None: the corpus
    only)."""
    since = datetime.now(UTC).isoformat()  # the format of decisions.record and put_many
    t = [time.perf_counter()]
    claim = parse_claim(db, call, text, claim_model, fresh)
    if fresh and claim_sha(claim) in reference_shas():
        raise ReferenceClaim(
            "This claim is one of the experiment's, whose stored answers are its "
            "yardstick; reword it to ask it afresh"
        )
    t.append(time.perf_counter())
    yield "claim", claim
    cands = candidates(
        search_fn(search_query(claim), edition, limit, viewer), edition, db, root, viewer
    )
    t.append(time.perf_counter())
    jev = jev_all(db, http, claim, cands, fresh=fresh) if cands else {}
    t.append(time.perf_counter())
    cs = claim_sha(claim)
    kept = [
        c
        for c in cands  # a verdict already paid for is never dropped: the answer must not
        if not dropped(jev[c.passage_id], drop)  # change when Jev is asked a second time
        or (not fresh and get(db, verdict_key(model, cs, c)) is not None)
    ]
    named = claim.organism is not None
    guesses = [_item(c, jev[c.passage_id], None, named) for c in kept]
    yield (
        "provisional",
        {
            "retrieved": len(cands),
            "dropped": len(cands) - len(kept),
            "to_judge": len(kept),
            "items": ranked([i for i in guesses if i.bucket != "neutral"]),
        },
    )
    items, results, judged = [], [], []
    # paid calls are kept when the stream closes early
    with closing(claude_iter(db, call, claim, kept, model, refresh=fresh)) as stream:
        for c, result in stream:
            results.append(result)
            judged.append(c)
            items.append(_item(c, jev[c.passage_id], result, named))
            yield "verdict", items[-1]
    t.append(time.perf_counter())

    flagged = [
        c for c, r in zip(judged, results, strict=True) if reread and needs_reread(c, r, named)
    ]
    tally, reread_keys = None, []
    if flagged:
        at = {c.passage_id: i for i, c in enumerate(judged)}
        papers = {pid: read_paper(pid, root) for pid in {c.paper_id for c in flagged}}
        ok = [c for c in flagged if unchanged(c, papers[c.paper_id])]  # not rebuilt meanwhile
        tally = dict.fromkeys(
            ("cleared", "flipped", "still_flagged", "near_misses", "neutral", "failed"), 0
        )
        yield "rereading", {"papers": len(papers), "passages": len(flagged)}
        for c in flagged:
            if c not in ok:
                tally["failed"] += 1
                yield "reread", items[at[c.passage_id]]
        step = reread_step(papers)
        reread_keys = [step.key(model, cs, c) for c in ok]
        with closing(claude_iter(db, call, claim, ok, model, refresh=fresh, step=step)) as stream:
            for c, result in stream:
                first = items[at[c.passage_id]]
                if usable(result):
                    now = _item(c, jev[c.passage_id], result, named)
                    now.reread = {
                        "was": {
                            "bucket": first.bucket,
                            "flagged": first.flagged,
                            **{
                                k: first.verdict[k]
                                for k in (
                                    "entity_match",
                                    "organism_match",
                                    "condition_match",
                                    "note",
                                )
                            },
                        },
                        "context_lines": result.context,
                        "context_text": [papers[c.paper_id].lines[n - 1] for n in result.context],
                    }
                    items[at[c.passage_id]] = now
                    tally[reread_outcome(first, now)] += 1
                else:  # failed, refused, malformed or no evidence: the first verdict stands
                    tally["failed"] += 1
                yield "reread", items[at[c.passage_id]]
        t.append(time.perf_counter())

    lists: dict[str, list[Item]] = {
        "supports": [],
        "refutes": [],
        "near_misses": [],
        "neutral": [],
        "provisional": [],
    }
    for item in items:
        lists["provisional" if item.provisional else item.bucket].append(item)
    lists = {k: ranked(v) for k, v in lists.items()}
    counts = {
        "candidates": len(cands),
        "dropped": len(cands) - len(kept),
        "jev_failed": sum(d is None for d in jev.values()),
        "claude_failed": sum(r is None for r in results),
        "refused": sum(isinstance(r, Refusal) for r in results),
        **{k: len(v) for k, v in lists.items()},
        **{
            f"{k}_retracted": sum(i.paper["is_retracted"] for i in lists[k])
            for k in ("supports", "refutes")
        },
    }
    if tally is not None:
        counts["reread"] = {"passages": len(flagged), "papers": len(papers), **tally}
    ms = [round((b - a) * 1000) for a, b in itertools.pairwise(t)]
    # with no re-read there is no last interval, and the zip stops short
    stages = ("claim", "search", "jev", "judge", "reread")
    timing = dict(zip(stages, ms, strict=False)) | {"total": round((t[-1] - t[0]) * 1000)}
    by_stage = {
        "claim": costs(db, [claim_key(text, claim_model)], since),
        "jev": costs(db, [jev_key(cs, c) for c in cands], since),
        "judge": costs(db, [verdict_key(model, cs, c) for c in kept], since),
    }
    if tally is not None:
        by_stage["reread"] = costs(db, reread_keys, since)
    cost = {k: round(sum(s[k] for s in by_stage.values()), 6) for k in ("usd", "usd_if_uncached")}
    gate = (
        None
        if drop is None
        else {"threshold": drop[0], "validated": DROP_VALIDATED, "dropped": counts["dropped"]}
    )
    stages = by_stage.values()
    log.info(
        "ask",
        claim_sha=cs,
        claim_model=claim_model,
        judge_model=model,
        counts=counts,
        usd=cost["usd"],
        calls=sum(s["calls"] for s in stages),
        cached=sum(s["cached"] for s in stages),
    )
    ids = {c.passage_id for c in kept}
    retrieved = [
        {
            "passage_id": c.passage_id,
            "paper_id": c.paper_id,
            "score": c.score,
            "relevant": None if (d := jev[c.passage_id]) is None else d.relevant,
            "dropped": c.passage_id not in ids,
        }
        for c in cands
    ]
    yield (
        "done",
        Judgement(
            claim,
            **lists,
            counts=counts,
            timing_ms=timing,
            model=model,
            cost=cost | {"by_stage": by_stage},
            gate=gate,
            retrieved=retrieved,
        ),
    )


def judge(
    text: str,
    edition: str,
    *,
    db: Db,
    search_fn: Search,
    http: httpx.Client,
    call: Call,
    model: str = JUDGE_MODEL,
    claim_model: str = CLAIM_MODEL,
    fresh: bool = False,
    reread: bool = False,
    drop: tuple[float, str, str] | None = DROP,
    limit: int = CANDIDATES,
    root: Path = PAPERS,
    viewer: str | None = None,
) -> Judgement:
    """The Judgement that ends judge_events."""
    *_, (_, judgement) = judge_events(
        text,
        edition,
        db=db,
        search_fn=search_fn,
        http=http,
        call=call,
        model=model,
        claim_model=claim_model,
        fresh=fresh,
        reread=reread,
        drop=drop,
        limit=limit,
        root=root,
        viewer=viewer,
    )
    return judgement


def main(argv: list[str] | None = None) -> None:
    configure()
    ap = argparse.ArgumentParser(prog="python -m doculib.judge")
    ap.add_argument("claim")
    ap.add_argument("--edition", choices=("personal", "public"), default="personal")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    load_env()
    db = connect()
    with httpx.Client(timeout=30) as http:
        j = judge(
            a.claim,
            a.edition,
            db=db,
            search_fn=real_search(db),
            http=http,
            call=make_call(),
            model=a.model,
        )
    if a.json:
        print(json.dumps(j.to_json(), indent=1))
        return
    print(
        f"claim: {j.claim.claim}\ncounts: {j.counts}\ntiming_ms: {j.timing_ms}\n"
        f"cost: ${j.cost['usd']} (${j.cost['usd_if_uncached']} if nothing had been cached)"
    )
    for name in ("supports", "refutes", "near_misses", "provisional"):
        print(f"\n== {name} ({len(getattr(j, name))})")
        for i in getattr(j, name):
            flag = " [flagged]" if i.flagged else ""
            why = f" — {i.reason}" if i.reason else ""
            print(
                f"- {i.paper['id']} ({i.paper['year']}) {i.bucket}{flag}{why}: {i.paper['title']}"
            )
            for s in i.evidence_text:
                print(f"    > {s}")


if __name__ == "__main__":
    main()
