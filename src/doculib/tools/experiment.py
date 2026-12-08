"""The experiment that decides whether Jev's drop holds, and at what threshold.

python -m doculib.tools.experiment preflight | prepare --claims PATH | submit --model M [--dry-run]
    | collect --model M [--wait] | reask --model M | handcheck | latency | report --handcheck PATH
    | judge --model M [--effort E] [--claims IDS] [--max-usd 10] | compare --model M [--effort E]
"""

import argparse
import csv
import json
import os
import random
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import mean, median
from typing import Any

import httpx

from doculib.claims import Claim, ClaimError, claim_sha, parse_claim, search_query
from doculib.config import (
    CANDIDATE_MODEL,
    CANDIDATES,
    EFFORT,
    MAX_SPEND_USD,
    REFERENCE_MODEL,
)
from doculib.db import Db, connect
from doculib.decisions import Key, get, put_many, sha
from doculib.jev import JEV_PROMPT_SHA, jev_all, jev_key, normalize
from doculib.llm import (
    Call,
    anthropic_client,
    call_claude,
    cost,
    load_env,
    make_call,
    read_message,
)
from doculib.logs import configure
from doculib.retrieve import Candidate, Search, candidates, real_search
from doculib.settings import env_file, get_settings
from doculib.verdict import (
    Checked,
    Refusal,
    VerdictError,
    answer_record,
    check,
    claude_all,
    prompt_sha,
    read_record,
    route,
    user_text,
    verdict_key,
    verdict_params,
)

KEPT = ("supports", "refutes", "near_misses")
MODELS = (REFERENCE_MODEL, CANDIDATE_MODEL)
# research §8, verbatim from the TPQ (2C5); preflight's smoke claim, never an expected result
DNAN = (
    "Has an inhibitor of DnaN target shown activity against mTB in a non-replicating assay"
    " (other than caseum or a caseum surrogate)?"
)
DEFAULT_TOKENS = (1300, 1000)  # in, out per verdict, until 20 verdicts have been measured


class ExperimentError(Exception):
    pass


def load_run(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {"claims": [], "batches": {}}


def save_run(run: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(run, indent=1))
    os.replace(tmp, path)


def claim_of(run: dict[str, Any], i: int) -> Claim:
    return Claim.model_validate(run["claims"][i]["claim"])


def _claim_indices(run: dict[str, Any], claim_ids: list[str] | None = None) -> list[int]:
    return [
        i
        for i, c in enumerate(run["claims"])
        if "hits" in c and (claim_ids is None or c["id"] in claim_ids)
    ]


def frozen(run: dict[str, Any], i: int, db: Db, root: Path) -> list[Candidate]:
    """Claim i's frozen hits, through the guard, keeping only passages whose text is unchanged."""
    hits = run["claims"][i].get("hits", [])
    want = {h["passage_id"]: h["sha"] for h in hits}
    return [c for c in candidates(hits, "personal", db, root) if want[c.passage_id] == c.sha]


def custom_id(claim_sha_: str, cand: Candidate) -> str:
    """From content, never position: an edit to run.json cannot misfile a verdict."""
    return f"{claim_sha_}_{sha(cand.passage_id + cand.sha)}"


def requests_for(
    run: dict[str, Any], model: str, db: Db, claim_ids: list[str] | None = None, *, root: Path
) -> list[tuple[str, dict[str, Any]]]:
    """(custom_id, params) for every frozen passage with no stored verdict or refusal."""
    out = []
    for i in _claim_indices(run, claim_ids):
        claim, cs = claim_of(run, i), run["claims"][i]["claim_sha"]
        for c in frozen(run, i, db, root):
            if get(db, verdict_key(model, cs, c)) is None:
                out.append((custom_id(cs, c), verdict_params(claim, c, model)))
    return out


def _sum(xs: Iterable[float | None]) -> float:
    """The numbers' sum, a None counted as nothing; 0.0 when there are none."""
    return sum((x for x in xs if x is not None), 0.0)


def mean_tokens(db: Db, model: str) -> tuple[float, float, int]:
    usage = [
        d["response"]["usage"]
        for d in db.decisions.find(
            {"stage": "claude", "model": model, "response.usage": {"$ne": None}},
            {"response.usage": 1},
        )
    ]
    if len(usage) < 20:
        return *DEFAULT_TOKENS, len(usage)
    return (
        mean(u["input_tokens"] for u in usage),
        mean(u["output_tokens"] for u in usage),
        len(usage),
    )


def estimate(db: Db, model: str, n: int) -> float:
    tin, tout, _ = mean_tokens(db, model)
    return n * cost(model, {"input_tokens": tin, "output_tokens": tout}, batch=True)


def spent(db: Db, run: dict[str, Any]) -> float:
    """Every decision on the run's claims, the claim parses included."""
    shas = [c["claim_sha"] for c in run["claims"] if "claim_sha" in c]
    shas += [sha(" ".join(c["text"].split())) for c in run["claims"]]
    return _sum(
        d.get("cost_usd") for d in db.decisions.find({"claim_sha": {"$in": shas}}, {"cost_usd": 1})
    )


def submit(
    run: dict[str, Any],
    model: str,
    db: Db,
    batches: Any,
    claim_ids: list[str] | None = None,
    dry_run: bool = False,
    *,
    root: Path,
) -> dict[str, Any]:
    if any(not b["collected"] for b in run["batches"].get(model, [])):
        raise ExperimentError(f"a {model} batch is uncollected; collect it first")
    reqs = requests_for(run, model, db, claim_ids, root=root)
    est, done = estimate(db, model, len(reqs)), spent(db, run)
    summary = {
        "model": model,
        "n": len(reqs),
        "estimate_usd": round(est, 2),
        "spent_usd": round(done, 2),
        "over_cap": done + est > MAX_SPEND_USD,
    }
    if dry_run or not reqs:
        return summary
    if summary["over_cap"]:
        raise ExperimentError(
            f"spent ${done:.2f} + estimate ${est:.2f} is over the ${MAX_SPEND_USD:.0f} cap"
        )
    b = batches.create(requests=[{"custom_id": cid, "params": p} for cid, p in reqs])
    run["batches"].setdefault(model, []).append(
        {
            "id": b.id,
            "n": len(reqs),
            "claims": claim_ids,
            "collected": False,
            "prompt_sha": prompt_sha(model),
            "submitted_at": datetime.now(UTC).isoformat(),
        }
    )
    return summary | {"batch": b.id}


def batches_client(client: Any) -> Any:
    """The batches endpoint with retries off: a retried create would run the batch twice."""
    return client.with_options(max_retries=0).messages.batches


def collect(
    run: dict[str, Any],
    model: str,
    db: Db,
    batches: Any,
    wait: bool = False,
    poll_s: int = 60,
    *,
    root: Path,
) -> dict[str, Any]:
    """Store each ended batch's answers and refusals under the live path's keys."""
    counts = Counter(answered=0, refused=0, failed=0, changed=0, pending=0)
    todo = [b for b in run["batches"].get(model, []) if not b["collected"]]
    index = {}
    for i in _claim_indices(run) if todo else []:
        claim, cs = claim_of(run, i), run["claims"][i]["claim_sha"]
        for c in frozen(run, i, db, root):
            index[custom_id(cs, c)] = (claim, cs, c)
    for b in todo:
        if b.get("prompt_sha", prompt_sha(model)) != prompt_sha(model):
            raise ExperimentError(
                f"batch {b['id']} was submitted with prompt {b['prompt_sha']}, now"
                f" {prompt_sha(model)}: its verdicts belong to the old prompt. Restore the"
                " prompt to collect it, or cancel the batch."
            )
        status = batches.retrieve(b["id"]).processing_status
        while status != "ended" and wait:
            time.sleep(poll_s)
            status = batches.retrieve(b["id"]).processing_status
        if status != "ended":
            counts["pending"] += 1
            continue
        rows: list[tuple[Key, dict[str, Any], float | None, float | None]] = []
        bc = Counter(answered=0, refused=0, failed=0, changed=0)
        for r in batches.results(b["id"]):
            if (hit := index.get(r.custom_id)) is None:
                bc["changed"] += 1  # the passage is gone or its text changed since submit
                continue
            claim, cs, c = hit
            if r.result.type != "succeeded":
                bc["failed"] += 1  # errored, expired or canceled: left for a resubmit
                continue
            text, info = read_message(r.result.message)
            usd = cost(model, info, batch=True)
            if info["refusal"]:
                rows.append((verdict_key(model, cs, c), {"refused": info["refusal"]}, None, usd))
                bc["refused"] += 1
                continue
            try:
                if text is None:
                    raise VerdictError(f"no answer (stop_reason {info['stop_reason']})")
                checked = check(text, claim, c)
            except VerdictError:
                bc["failed"] += 1
                continue
            rows.append((verdict_key(model, cs, c), answer_record(checked, info), None, usd))
            bc["answered"] += 1
        put_many(db, rows)
        b["collected"], b["counts"] = True, dict(bc)
        counts.update(bc)
    return dict(counts)


def reask(run: dict[str, Any], model: str, db: Db, call: Call, root: Path) -> dict[str, Any]:
    """Ask every stored refusal again in real time (Opus with the fallback)."""
    asked = answered = 0
    for i in _claim_indices(run):
        claim, cs = claim_of(run, i), run["claims"][i]["claim_sha"]
        refused = [
            c
            for c in frozen(run, i, db, root)
            if "refused" in ((get(db, verdict_key(model, cs, c)) or {}).get("response") or {})
        ]
        if refused:
            res = claude_all(db, call, claim, refused, model, refresh=True)
            asked += len(refused)
            answered += sum(isinstance(r, Checked) for r in res.values())
    return {"asked": asked, "answered": answered}


def judge_model(
    run: dict[str, Any],
    model: str,
    db: Db,
    call: Call,
    claims: list[str] | None = None,
    max_usd: float = 10.0,
    *,
    root: Path,
) -> dict[str, Any]:
    """Real-time verdicts from `model` on every frozen passage it has none for, claim by claim,
    stopping before the next claim once its calls since the start have cost `max_usd`."""
    since, out, stopped = datetime.now(UTC).isoformat(), {}, False

    def spent() -> float:
        return _sum(
            c.get("cost_usd")
            for c in db.calls.find({"model": model, "created_at": {"$gte": since}}, {"cost_usd": 1})
        )

    for i in _claim_indices(run, claims):
        # ponytail: checked between claims, so the last one can overshoot the cap by its own
        # spend (120 verdicts, about $0.05 on gpt-6-luna); check per verdict if that matters
        if spent() >= max_usd:
            stopped = True
            break
        cid, cs = run["claims"][i]["id"], run["claims"][i]["claim_sha"]
        todo = [c for c in frozen(run, i, db, root) if get(db, verdict_key(model, cs, c)) is None]
        res = claude_all(db, call, claim_of(run, i), todo, model).values()
        out[cid] = {
            "judged": sum(isinstance(r, Checked) for r in res),
            "refused": sum(isinstance(r, Refusal) for r in res),
            "failed": sum(r is None for r in res),
        }
        print(cid, *(f"{k} {n}" for k, n in out[cid].items()), f"spent ${spent():.4f}")
    total = spent()
    print(
        f"{model}: spent ${total:.4f}, {'stopped at' if stopped else 'within'} the ${max_usd:g} cap"
    )
    return {"claims": out, "spent_usd": total, "stopped_at_cap": stopped}


def _verdict_summary(
    db: Db, claim: Claim, cands: list[Candidate], model: str, res: dict[str, Any]
) -> dict[str, Any]:
    usage = [
        r["response"]["usage"]
        for c in cands
        if (r := get(db, verdict_key(model, claim_sha(claim), c))) and "usage" in r["response"]
    ]
    return {
        "answered": sum(isinstance(r, Checked) for r in res.values()),
        "refused": dict(Counter(r.category for r in res.values() if isinstance(r, Refusal))),
        # a real-time Opus refusal is rescued by the fallback, so it lands here, not in
        # "refused"; a batch carries no fallback, so this is the rate to gate on
        "served_by": dict(Counter(u.get("served_by") for u in usage)),
        "rescued": sum(u.get("served_by") not in (None, model) for u in usage),
        "failed": sum(r is None for r in res.values()),
        "mean_input_tokens": round(mean(u["input_tokens"] for u in usage)) if usage else None,
        "mean_output_tokens": round(mean(u["output_tokens"] for u in usage)) if usage else None,
    }


def preflight(
    db: Db,
    http: httpx.Client,
    call: Call,
    search_fn: Search,
    models_client: Any,
    n: int = 50,
    *,
    root: Path,
) -> dict[str, Any]:
    """Credentials, then the real paths on 50 candidates of the DnaN question, both models."""
    import anthropic

    status = {
        k: "set" if os.environ.get(k) else "missing"
        for k in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")
    }
    try:
        models_client.retrieve(REFERENCE_MODEL)
        status["anthropic"] = "ok"
    except anthropic.APIError as e:
        status["anthropic"] = f"failed ({type(e).__name__})"
    print(json.dumps(status))
    if status["OPENROUTER_API_KEY"] == "missing" or status["anthropic"] != "ok":
        raise ExperimentError("credentials are not ready")
    claim = parse_claim(db, call, DNAN, model=REFERENCE_MODEL)
    cands = candidates(
        search_fn(search_query(claim), "personal", CANDIDATES, None), "personal", db, root
    )[:n]
    jev = jev_all(db, http, claim, cands, tries=5)
    out = {
        "claim": claim.model_dump(),
        "candidates": len(cands),
        "jev_failed": sum(d is None for d in jev.values()),
    }
    for m in MODELS:
        out[m] = _verdict_summary(db, claim, cands, m, claude_all(db, call, claim, cands, m))
    return out


def prepare(
    specs: list[dict[str, Any]],
    run: dict[str, Any],
    db: Db,
    http: httpx.Client,
    call: Call,
    search_fn: Search,
    root: Path,
) -> list[dict[str, Any]]:
    """Type, search and freeze each claim, then ask Jev about every candidate."""
    if any(run["batches"].values()):
        raise ExperimentError("run.json has batches; its candidates are frozen")
    run["claims"], summary = [], []
    for spec in specs:
        entry = dict(spec)
        try:
            claim = parse_claim(db, call, spec["text"], model=REFERENCE_MODEL)
        except ClaimError as e:
            run["claims"].append(entry | {"error": str(e)})
            summary.append({"id": spec["id"], "error": str(e)})
            continue
        q = search_query(claim)
        cands = candidates(search_fn(q, "personal", CANDIDATES, None), "personal", db, root)
        t0 = time.perf_counter()
        jev = jev_all(db, http, claim, cands, tries=5)
        entry |= {
            "claim": claim.model_dump(),
            "claim_sha": claim_sha(claim),
            "query": q,
            "hits": [
                {
                    "passage_id": c.passage_id,
                    "paper_id": c.paper_id,
                    "first": c.first,
                    "last": c.last,
                    "section": c.section,
                    "kind": c.kind,
                    "score": c.score,
                    "sha": c.sha,
                }
                for c in cands
            ],
            "jev_wall_s": round(time.perf_counter() - t0, 2),
            "jev_failed": sum(d is None for d in jev.values()),
        }
        run["claims"].append(entry)
        summary.append(
            {
                "id": spec["id"],
                "candidates": len(cands),
                "jev_failed": entry["jev_failed"],
                "jev_wall_s": entry["jev_wall_s"],
            }
        )
    return summary


# --- scoring ---


@dataclass
class Row:
    claim_id: str
    passage_id: str
    relevant: float | None
    served_model: str | None
    jev_stance: str | None
    ref_bucket: str  # a routed bucket, or "refused" / "missing"
    cand_bucket: str | None
    ref_evidence: tuple[int, ...] = ()
    cand_evidence: tuple[int, ...] = ()
    ref_served: str | None = None  # which model answered; a rescued refusal names the fallback


def _bucket(
    db: Db, model: str, cs: str, c: Candidate, organism_named: bool = True
) -> tuple[str | None, tuple[int, ...], str | None]:
    hit = get(db, verdict_key(model, cs, c))
    if hit is None:
        return None, (), None
    rec = read_record(hit["response"])
    served = (hit["response"].get("usage") or {}).get("served_by")
    if isinstance(rec, Refusal):
        return "refused", (), served
    return (route(rec.verdict, organism_named=organism_named).bucket, tuple(rec.evidence), served)


def rows_from(
    run: dict[str, Any],
    db: Db,
    root: Path,
    candidate: str = CANDIDATE_MODEL,
    current_routing: bool = False,
) -> list[Row]:
    """current_routing routes as the service does today: a claim that names no organism checks
    none; the experiment scored every claim as if it named one."""
    rows = []
    for i in _claim_indices(run):
        cid, cs = run["claims"][i]["id"], run["claims"][i]["claim_sha"]
        named = not current_routing or claim_of(run, i).organism is not None
        for c in frozen(run, i, db, root):
            j = get(db, jev_key(cs, c))
            d = normalize(j["response"]) if j else None
            ref, ref_ev, ref_served = _bucket(db, REFERENCE_MODEL, cs, c, named)
            cand, cand_ev, _ = _bucket(db, candidate, cs, c, named)
            rows.append(
                Row(
                    cid,
                    c.passage_id,
                    d.relevant if d else None,
                    d.served_model if d else None,
                    d.stance if d else None,
                    ref or "missing",
                    cand,
                    ref_ev,
                    cand_ev,
                    ref_served,
                )
            )
    return rows


def excluded(rows: list[Row]) -> dict[str, str]:
    """Claims left out of scoring, each with the reason: an unreliable reference, or one that
    found no evidence at all — such a claim cannot lose any, so its per-claim recall is a free
    1.0 while its neutral passages still count toward the removal bar."""
    out = {}
    for cid in sorted({r.claim_id for r in rows}):
        mine = [r for r in rows if r.claim_id == cid]
        share = sum(r.ref_bucket in ("refused", "missing") for r in mine) / len(mine)
        if share > 0.05:
            out[cid] = f"{share:.1%} of the reference refused or missing"
        elif not any(r.ref_bucket in KEPT for r in mine):
            out[cid] = f"the reference found no evidence among {len(mine)} passages"
    return out


def _lost(r: Row, t: float) -> bool:
    return r.relevant is not None and r.relevant < t


def _share(part: int, whole: int, empty: float) -> float:
    return part / whole if whole else empty


def thresholds(rows: list[Row]) -> list[float]:
    return sorted({0.0} | {r.relevant for r in rows if r.relevant is not None})


def at(rows: list[Row], t: float) -> dict[str, Any]:
    kept = [r for r in rows if r.ref_bucket in KEPT]
    near = [r for r in kept if r.ref_bucket == "near_misses"]
    neutral = [r for r in rows if r.ref_bucket == "neutral"]
    per_claim, failed = {}, []
    for cid in sorted({r.claim_id for r in rows}):
        ck = [r for r in kept if r.claim_id == cid]
        per_claim[cid] = _share(sum(not _lost(r, t) for r in ck), len(ck), 1.0)
        lost_a_side = any(
            side and all(_lost(r, t) for r in side)
            for side in ([r for r in ck if r.ref_bucket == b] for b in ("supports", "refutes"))
        )
        if lost_a_side or (len(ck) >= 10 and per_claim[cid] < 0.90):
            failed.append(cid)
    recall = _share(sum(not _lost(r, t) for r in kept), len(kept), 1.0)
    removal = _share(sum(_lost(r, t) for r in neutral), len(neutral), 0.0)
    return {
        "t": t,
        "recall": recall,
        "recall_near": _share(sum(not _lost(r, t) for r in near), len(near), 1.0),
        "removal": removal,
        "per_claim": per_claim,
        "claims_failed": failed,
        "passes": recall >= 0.95 and not failed and removal >= 0.5,
    }


def lowest_half(rows: list[Row]) -> float | None:
    """The lowest threshold that removes half the neutral passages (removal only grows with t)."""
    return next((t for t in thresholds(rows) if at(rows, t)["removal"] >= 0.5), None)


def choose(rows: list[Row]) -> float | None:
    """The lowest threshold that removes half, if it passes: a wrong drop cannot be undone."""
    t = lowest_half(rows)
    return t if t is not None and at(rows, t)["passes"] else None


def held_out(rows: list[Row]) -> dict[str, Any]:
    """Each claim scored at the threshold chosen on the others: the estimate for new claims."""
    if len({r.claim_id for r in rows}) < 2:
        return {
            "recall": None,
            "failed": [],
            "thresholds": {},
            "passes": None,
            "why": "needs at least 2 claims to hold one out",
        }
    ths, failed, hit, total = {}, [], 0, 0
    for cid in sorted({r.claim_id for r in rows}):
        mine = [r for r in rows if r.claim_id == cid]
        ths[cid] = t = choose([r for r in rows if r.claim_id != cid])
        if t is None:
            failed.append(cid)
            continue
        kept = [r for r in mine if r.ref_bucket in KEPT]
        hit, total = hit + sum(not _lost(r, t) for r in kept), total + len(kept)
        if at(mine, t)["claims_failed"]:
            failed.append(cid)
    recall = _share(hit, total, 1.0)
    return {
        "recall": recall,
        "failed": failed,
        "thresholds": ths,
        "passes": recall >= 0.95 and not failed,
        "why": "",
    }


BANDS = ((0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01))


def bands(rows: list[Row]) -> list[dict[str, Any]]:
    out = []
    for lo, hi in BANDS:
        rs = [r for r in rows if r.relevant is not None and lo <= r.relevant < hi]
        kept = [r for r in rs if r.ref_bucket in KEPT]
        sided = [r for r in kept if r.ref_bucket in ("supports", "refutes")]
        out.append(
            {
                "band": f"[{lo:g}, {min(hi, 1):g}{']' if hi > 1 else ')'}",
                "n": len(rs),
                "kept_share": round(_share(len(kept), len(rs), 0.0), 3),
                "stance_agreement": round(
                    _share(sum(r.jev_stance == r.ref_bucket for r in sided), len(sided), 0.0), 3
                ),
            }
        )
    return out


# --- hand-check ---


def handcheck_sample(rows: list[Row], n: int = 40, seed: int = 0) -> list[tuple[Row, str]]:
    """n/4 each of supports, refutes, near misses and Jev-relevant neutrals, plus every kept
    passage the lowest-half threshold would drop; seeded, so a rerun draws the same rows."""
    rng, k = random.Random(seed), n // 4  # noqa: S311 - a repeatable sample, not a secret
    t = lowest_half(rows)
    picked = [
        (r, f"kept by the reference, dropped at {t:g}")
        for r in rows
        if t is not None and r.ref_bucket in KEPT and _lost(r, t)
    ]
    taken = {(r.claim_id, r.passage_id) for r, _ in picked}

    def draw(pred: Callable[[Row], bool], m: int, why: str) -> int:
        pool = sorted(
            (r for r in rows if pred(r) and (r.claim_id, r.passage_id) not in taken),
            key=lambda r: (r.claim_id, r.passage_id),
        )
        got = rng.sample(pool, min(m, len(pool)))
        picked.extend((r, why) for r in got)
        taken.update((r.claim_id, r.passage_id) for r in got)
        return len(got)

    short = 0
    for b in KEPT:
        short += k - draw(lambda r: r.ref_bucket == b, k, b)  # noqa: B023 - draw runs it now
    got = draw(
        lambda r: r.ref_bucket == "neutral" and (r.relevant or 0) >= 0.5,
        k,
        "neutral, Jev relevant >= 0.5",
    )
    got += draw(lambda r: r.ref_bucket == "neutral", k - got, "neutral")
    short += k - got
    draw(lambda r: r.ref_bucket in (*KEPT, "neutral"), short, "fill")
    rng.shuffle(picked)
    return picked


HANDCHECK_COLUMNS = [
    "n",
    "claim_id",
    "claim",
    "passage_id",
    "title",
    "year",
    "section",
    "passage",
    "bucket",
    "reason",
    "label",
    "evidence",
    "entity_match",
    "organism_match",
    "condition_match",
    "passage_entity",
    "passage_organism",
    "evidence_kind",
    "strength",
    "note",
    "jev_relevant",
    "why_sampled",
    "reference_prompt",
    "agree",
    "correct_bucket",
    "comment",
]


def write_handcheck(
    sample: list[tuple[Row, str]],
    run: dict[str, Any],
    db: Db,
    path: Path,
    root: Path,
) -> int:
    """`agree` is y when the bucket is right; correct_bucket and comment where it is not."""
    by_id = {c["id"]: i for i, c in enumerate(run["claims"])}
    cache: dict[str, dict[str, Candidate]] = {}
    out = []
    for n, (row, why) in enumerate(sample, 1):
        i = by_id[row.claim_id]
        if row.claim_id not in cache:
            cache[row.claim_id] = {c.passage_id: c for c in frozen(run, i, db, root)}
        c, cs, claim = (
            cache[row.claim_id][row.passage_id],
            run["claims"][i]["claim_sha"],
            claim_of(run, i),
        )
        hit = get(db, verdict_key(REFERENCE_MODEL, cs, c))
        assert hit is not None, "the reference answered every passage sampled"
        rec = read_record(hit["response"])
        assert isinstance(rec, Checked), "a sampled passage is one the reference kept"
        v, r = rec.verdict, route(rec.verdict)
        out.append(
            {
                "n": n,
                "claim_id": row.claim_id,
                "claim": run["claims"][i]["text"],
                "passage_id": c.passage_id,
                "title": c.paper["title"],
                "year": c.paper["year"],
                "section": c.section,
                "passage": user_text(claim, c).split("\n\n", 1)[1],
                "bucket": r.bucket,
                "reason": r.reason or "",
                "label": v.label,
                "evidence": " ".join(c.lines[x - c.first] for x in rec.evidence),
                "entity_match": v.entity_match,
                "organism_match": v.organism_match,
                "condition_match": v.condition_match,
                "passage_entity": v.passage_entity,
                "passage_organism": v.passage_organism,
                "evidence_kind": v.evidence_kind,
                "strength": v.strength,
                "note": v.note,
                "jev_relevant": row.relevant,
                "why_sampled": why,
                "reference_prompt": prompt_sha(REFERENCE_MODEL),
                "agree": "",
                "correct_bucket": "",
                "comment": "",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, HANDCHECK_COLUMNS)
        w.writeheader()
        w.writerows(out)
    return len(out)


YES = {"y", "yes", "yes.", "agree", "ok", "1", "true"}
NO = {"n", "no", "no.", "disagree", "0", "false"}
LOST_WHY = "kept by the reference"


def handcheck_result(path: Path, want: str) -> dict[str, Any]:
    """usable: this reference's rows, at least 30 answered, at most one disagreement in ten.

    The rows sampled because Jev would drop them are counted apart: they ask whether the
    reference over-kept a passage, so they cannot condemn the reference that kept it.
    """
    path = Path(path)
    if not path.exists():
        return {
            "checked": 0,
            "disagree": 0,
            "lost_checked": 0,
            "lost_disagree": 0,
            "status": "NOT JUDGED",
            "why": "no hand-check",
        }
    with path.open(newline="", encoding="utf-8-sig") as f:  # Excel writes a byte-order mark
        rows = list(csv.DictReader(f))

    def tally(rs: list[dict[str, str]]) -> tuple[int, int]:
        answers = [(r.get("agree") or "").strip().lower() for r in rs]
        return sum(a in YES for a in answers), sum(a in NO for a in answers)

    lost = [r for r in rows if (r.get("why_sampled") or "").startswith(LOST_WHY)]
    agree, disagree = tally([r for r in rows if r not in lost])
    lost_agree, lost_disagree = tally(lost)
    checked = agree + disagree
    out = {
        "checked": checked,
        "disagree": disagree,
        "lost_checked": lost_agree + lost_disagree,
        "lost_disagree": lost_disagree,
    }
    if any(r.get("reference_prompt") != want for r in rows):
        return out | {"status": "NOT JUDGED", "why": "made for another reference prompt"}
    if checked < 30:
        return out | {
            "status": "NOT JUDGED",
            "why": f"{checked} of the sample answered yes or no, 30 needed",
        }
    return out | {"status": "usable" if disagree * 10 <= checked else "unusable", "why": ""}


# --- latency ---


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def latency(
    run: dict[str, Any], db: Db, rows: list[Row], call: Call, claims: int = 3, *, root: Path
) -> dict[str, Any]:
    """Live, uncached verdicts on the passages that survive the chosen threshold."""
    ex = excluded(rows)
    t = choose([r for r in rows if r.claim_id not in ex])
    relevant = {(r.claim_id, r.passage_id): r.relevant for r in rows}
    out: dict[str, Any] = {"threshold": t, "claims": {}}
    for i in [i for i in _claim_indices(run) if run["claims"][i]["id"] not in ex][:claims]:
        cid, claim = run["claims"][i]["id"], claim_of(run, i)
        survivors = [
            c
            for c in frozen(run, i, db, root)
            if t is None or not ((x := relevant.get((cid, c.passage_id))) is not None and x < t)
        ]
        out["claims"][cid] = {}
        for m in MODELS:
            calls: list[tuple[float, float]] = []

            def timed(
                p: dict[str, Any], calls: list[tuple[float, float]] = calls
            ) -> tuple[str | None, dict[str, Any]]:
                t0 = time.perf_counter()
                res = call(p)
                calls.append((time.perf_counter() - t0, cost(p["model"], res[1])))
                return res

            t0 = time.perf_counter()
            claude_all(db, timed, claim, survivors, m, use_cache=False)
            secs = [x for x, _ in calls]
            out["claims"][cid][m] = {
                "n": len(survivors),
                "wall_s": round(time.perf_counter() - t0, 2),
                "call_median_s": round(median(secs), 2) if secs else None,
                "call_p90_s": round(_pct(secs, 0.9) or 0.0, 2) if secs else None,
                "cost_usd": round(sum(u for _, u in calls), 4),
            }
    return out


# --- the report ---


def _in(run: dict[str, Any], skip: Collection[str] = ()) -> dict[str, Any]:
    """The filter that keeps the run's claims, but those in `skip`."""
    return {
        "claim_sha": {
            "$in": [
                c["claim_sha"] for c in run["claims"] if "claim_sha" in c and c["id"] not in skip
            ]
        }
    }


# the decisions key's order, in which the report has always listed the refusal categories
BY_KEY = [
    (f, 1) for f in ("stage", "model", "prompt_sha", "claim_sha", "passage_id", "passage_sha")
]


def _table(head: list[str], rows: list[list[Any]]) -> list[str]:
    def fmt(x: object) -> str:
        return f"{x:.3f}" if isinstance(x, float) else str(x)

    return (
        ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        + ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]
        + [""]
    )


def agreement(rows: list[Row]) -> tuple[list[Row], float, float | None]:
    """The rows both judges decided (kept or neutral), the share of them in the same bucket, and
    the mean share of evidence lines in common where both say supports or both say refutes."""
    both = [
        r
        for r in rows
        if r.ref_bucket in (*KEPT, "neutral") and r.cand_bucket in (*KEPT, "neutral")
    ]
    sided = [r for r in both if r.ref_bucket == r.cand_bucket and r.ref_bucket in KEPT[:2]]
    overlap = [
        len(set(r.ref_evidence) & set(r.cand_evidence))
        / max(1, len(set(r.ref_evidence) | set(r.cand_evidence)))
        for r in sided
    ]
    return (
        both,
        _share(sum(r.ref_bucket == r.cand_bucket for r in both), len(both), 0.0),
        mean(overlap) if overlap else None,
    )


def report_md(
    rows: list[Row], run: dict[str, Any], db: Db, hc: dict[str, Any], lat: dict[str, Any] | None
) -> str:
    ex = excluded(rows)
    scored = [r for r in rows if r.claim_id not in ex]
    t, lh, ho = choose(scored), lowest_half(scored), held_out(scored)
    if hc["status"] == "NOT JUDGED":
        verdict = "NOT JUDGED"
    elif hc["status"] == "unusable":
        verdict = "NOT JUDGED (the reference is unusable)"
    elif t is None:
        why = "no threshold removes half the neutral passages"
        if lh is not None:
            a = at(scored, lh)
            why = (
                "; ".join(
                    x
                    for x in (
                        f"recall {a['recall']:.3f} < 0.95" if a["recall"] < 0.95 else "",
                        f"claims failing: {', '.join(a['claims_failed'])}"
                        if a["claims_failed"]
                        else "",
                    )
                    if x
                )
                + f" at {lh:g}"
            )
        verdict = f"FAIL ({why})"
    elif ho["passes"] is False:
        verdict = f"FAIL (held out: recall {ho['recall']:.3f}, failing {', '.join(ho['failed'])})"
    else:
        verdict = f"PASS at {t!r}"
    text = {c["id"]: c["text"] for c in run["claims"]}
    served = Counter(r.served_model for r in scored if r.served_model)
    n_claims = len({r.claim_id for r in scored})
    md = [
        f"# Judge experiment: {verdict}",
        "",
        f"{n_claims} claim{'s' if n_claims != 1 else ''} scored"
        + (f", {len(ex)} excluded" if ex else "")
        + f"; {len(scored)} passages",
        "",
    ]
    if t is not None:
        drop = (
            f'DROP = ({t!r}, "{JEV_PROMPT_SHA}", "{next(iter(served))}")'
            if len(served) == 1
            else f"Jev's decisions name {len(served)} served models {dict(served)}:"
            " stop and ask before setting DROP"
        )
        md += [
            "Copy into `config.py` verbatim (the threshold is exact, not rounded):",
            "",
            "```python",
            drop,
            "```",
            "",
        ]
    md += [
        f"Hand-check: {hc['status']} ({hc['checked']} of the sample answered,"
        f" {hc['disagree']} disagree; of the rows Jev would drop, {hc.get('lost_disagree', 0)}"
        f" of {hc.get('lost_checked', 0)} say the reference over-kept)"
        + (f"; {hc['why']}" if hc.get("why") else ""),
        "",
        "## Excluded claims (reference over 5% refused or missing, or no evidence)",
        "",
    ]
    md += [f"- {cid}: {why} — {text.get(cid, '')}" for cid, why in ex.items()] or ["none"]
    ths = thresholds(scored)
    mark = t if t is not None else lh
    shown = (
        sorted(
            {ths[round(k * (len(ths) - 1) / 14)] for k in range(15)} if len(ths) > 15 else set(ths)
        )
        if ths
        else []
    )
    if mark is not None and mark not in shown:
        shown = sorted([*shown[:14], mark])
    scores = {x: at(scored, x) for x in shown}
    md += [
        "",
        "## Per threshold",
        "",
        *_table(
            ["t", "recall", "recall_near", "removal", "claims_failed", "passes"],
            [
                [
                    x,
                    s["recall"],
                    s["recall_near"],
                    s["removal"],
                    ", ".join(s["claims_failed"]) or "-",
                    s["passes"],
                ]
                for x, s in scores.items()
            ],
        ),
    ]
    claims = sorted({r.claim_id for r in scored})
    md += [
        "## Per-claim recall",
        "",
        *_table(
            ["claim"] + [f"{x:g}" for x in shown],
            [[cid] + [scores[x]["per_claim"][cid] for x in shown] for cid in claims],
        ),
    ]
    held = (
        ho["why"]
        or f"recall {ho['recall']:.3f};"
        f" failing: {', '.join(ho['failed']) or 'none'}; passes: {ho['passes']}"
    )
    md += [
        "## Held out (each claim at the threshold chosen on the others)",
        "",
        held,
        "",
        *_table(
            ["claim", "threshold"],
            [[c, x if x is not None else "none"] for c, x in ho["thresholds"].items()],
        ),
    ]
    md += [
        "## Jev score bands",
        "",
        *_table(
            ["band", "n", "reference keeps", "stance agreement"],
            [[b["band"], b["n"], b["kept_share"], b["stance_agreement"]] for b in bands(scored)],
        ),
    ]
    lost = [r for r in scored if mark is not None and r.ref_bucket in KEPT and _lost(r, mark)]
    md += [f"## Kept passages lost at {mark if mark is None else f'{mark:g}'}", ""]
    md += (
        _table(
            ["claim", "claim text", "passage", "reference", "Jev relevant"],
            [
                [r.claim_id, text.get(r.claim_id, ""), r.passage_id, r.ref_bucket, r.relevant]
                for r in lost
            ],
        )
        if lost
        else ["none", ""]
    )
    both, agree, overlap = agreement(scored)
    pair = (
        f"bucket agreement {agree:.3f} on {len(both)} rows; shared evidence lines on"
        f" agreeing supports/refutes rows {overlap or 0:.3f}"
    )
    md += [
        f"## {CANDIDATE_MODEL} against {REFERENCE_MODEL}",
        "",
        pair,
        "",
        *_table(
            ["reference", "candidate", "n"],
            [
                [a, b, n]
                for (a, b), n in sorted(
                    Counter((r.ref_bucket, r.cand_bucket) for r in both).items()
                )
            ],
        ),
    ]
    where = _in(run)
    jl = [
        d["latency_s"]
        for d in db.decisions.find(
            {"stage": "jev", "latency_s": {"$ne": None}} | where, {"latency_s": 1}
        )
    ]
    jev_line = (
        f"call median {median(jl) if jl else 0:.2f} s, 90th percentile"
        f" {_pct(jl, 0.9) or 0:.2f} s over {len(jl)} calls"
    )
    md += [
        "## Jev latency",
        "",
        jev_line,
        "",
        *_table(
            ["claim", "wall s (parallel, cached calls included)", "Jev failed"],
            [
                [c["id"], c.get("jev_wall_s"), c.get("jev_failed")]
                for c in run["claims"]
                if "hits" in c
            ],
        ),
    ]
    md += ["## Claude latency (live, uncached, on the surviving passages)", ""]
    md += (
        _table(
            ["claim", "model", "n", "wall s", "call median s", "call p90 s", "cost $"],
            [
                [cid, m, v["n"], v["wall_s"], v["call_median_s"], v["call_p90_s"], v["cost_usd"]]
                for cid, per in lat["claims"].items()
                for m, v in per.items()
            ],
        )
        if lat
        else ["not measured", ""]
    )
    ref_models = sorted({r.ref_served for r in scored if r.ref_served})
    why_blend = (
        f"{REFERENCE_MODEL} declines some passages on policy, and a batch carries no"
        " server-side fallback, so `reask` asks those again in real time, where the"
        " fallback answers under its own name. This is the model each claim's"
        " reference came from."
    )
    md += [
        "## Reference verdicts by the model that served them",
        "",
        why_blend,
        "",
        *_table(
            ["claim", *ref_models, "not answered"],
            [
                [
                    cid,
                    *[
                        sum(r.claim_id == cid and r.ref_served == m for r in scored)
                        for m in ref_models
                    ],
                    sum(r.claim_id == cid and r.ref_served is None for r in scored),
                ]
                for cid in claims
            ],
        ),
    ]
    md += ["## Failures", ""]
    for m in MODELS:
        now = Counter(
            d["response"]["refused"]
            for d in db.decisions.find(
                {"stage": "claude", "model": m, "response.refused": {"$ne": None}} | where,
                {"response.refused": 1},
            ).sort(BY_KEY)
        )
        before = sum(b.get("counts", {}).get("refused", 0) for b in run["batches"].get(m, []))
        verdicts = [
            d["response"]
            for d in db.decisions.find(
                {"stage": "claude", "model": m, "response.verdict": {"$ne": None}} | where,
                {"response": 1},
            )
        ]
        dropped = sum(bool(r.get("dropped_lines")) for r in verdicts)
        no_line = sum(
            r["verdict"].get("label") not in (None, "neutral") and r.get("evidence") == []
            for r in verdicts
        )
        md.append(
            f"- {m}: refusals in batches {before}, now {sum(now.values())}"
            f" {dict(now) or ''}; verdicts with dropped line numbers {dropped or 0};"
            f" non-neutral verdicts with no valid line {no_line or 0}"
        )
    md.append(f"- Jev failed: {sum(c.get('jev_failed', 0) for c in run['claims'])}")
    groups: dict[tuple[str, str], list[Any]] = {}
    for d in db.decisions.find(
        {"$or": [where, {"stage": "claim"}]}, {"stage": 1, "model": 1, "cost_usd": 1}
    ):
        groups.setdefault((d["stage"], d["model"]), []).append(d.get("cost_usd"))
    md += [
        "",
        "## Cost",
        "",
        *_table(
            ["stage", "model", "decisions", "$"],
            [
                [stage, model, len(usd), round(_sum(usd), 2)]
                for (stage, model), usd in sorted(groups.items())
            ],
        ),
    ]
    return "\n".join(md)


def _figures(rows: list[Row]) -> list[Any]:
    both, agree, overlap = agreement(rows)
    kept = [r for r in rows if r.ref_bucket in KEPT]
    same = sum(r.cand_bucket == r.ref_bucket for r in kept)
    neutral = sum(r.cand_bucket == "neutral" for r in kept)
    return [
        len(both),
        agree,
        len(kept),
        *(_share(n, len(kept), 0.0) for n in (same, neutral, len(kept) - same - neutral)),
        "-" if overlap is None else overlap,
        sum(r.cand_bucket == "refused" for r in rows),
    ]


FIGURES = [
    "rows both decided",
    "agreement",
    "kept",
    "kept: same",
    "kept: neutral",
    "kept: elsewhere",
    "evidence overlap",
    "refused",
]


def compare(
    run: dict[str, Any], db: Db, model: str, lat: dict[str, Any] | None = None, *, root: Path
) -> str:
    """`model` and Haiku as judges against the stored reference on the experiment's scored
    claims, under today's routing; reads only what is stored."""
    by = {
        m: rows_from(run, db, root, m, current_routing=True)
        for m in dict.fromkeys((model, CANDIDATE_MODEL))
    }
    ex = excluded(by[model])
    by = {m: [r for r in rows if r.claim_id not in ex] for m, rows in by.items()}
    where = _in(run, ex)
    table = []
    for m, rows in by.items():
        q = {"stage": "claude", "model": m, "prompt_sha": prompt_sha(m)} | where
        found = {
            t: list(db[t].find(q, {"cost_usd": 1, "latency_s": 1})) for t in ("calls", "decisions")
        }
        stored = _sum(d.get("cost_usd") for d in found["decisions"])
        paid, n = _sum(c.get("cost_usd") for c in found["calls"]), len(found["calls"])
        secs = {
            t: [x["latency_s"] for x in found[t] if x.get("latency_s") is not None]
            for t in ("calls", "decisions")
        }  # the recorded calls, else the stored verdicts
        live = [
            v[m]
            for v in (lat or {}).get("claims", {}).values()
            if v.get(m, {}).get("call_median_s") is not None
        ]
        src = next((t for t in secs if secs[t]), None)
        if src:
            xs = secs[src]
            speed = [f"{median(xs):.2f}", f"{_pct(xs, 0.9):.2f}", f"{len(xs)} {src}"]
        elif live:  # live, uncached calls measured by `latency`, not these verdicts
            speed = [_span([v[k] for v in live]) for k in ("call_median_s", "call_p90_s")]
            speed.append(f"{len(live)} claims in latency.json")
        else:
            speed = ["", "", "none"]
        table.append(
            [
                m,
                *_figures(rows),
                f"{stored:.3f}" + (" (batch price)" if run["batches"].get(m) else ""),
                f"{paid:.3f}" if n else "-",
                *speed,
            ]
        )
    served = sorted({r.ref_served for r in by[model] if r.ref_served})
    both, agree, _ = agreement([r for r in rows_from(run, db, root) if r.claim_id not in ex])
    n_claims = len({r.claim_id for r in by[model]})
    md = [
        f"# {model} (effort {EFFORT[model]}) against {REFERENCE_MODEL} as the judge",
        "",
        (
            f"{n_claims} claims scored, {len(by[model])} passages"
            + "".join(f"; {cid} excluded: {why}" for cid, why in ex.items())
            + ". Today's routing: a claim that names no organism checks none."
        ),
        "",
        (
            "Of the passages the reference kept (supports, refutes, near misses): the share the"
            " candidate keeps in the same bucket, calls neutral (the evidence discarded), or puts"
            " elsewhere (another kept bucket, refused or not judged). Evidence overlap: the mean"
            " share of evidence lines in common where both say supports or both say refutes."
            " Stored $: the stored verdicts on these claims; paid $: every call recorded for"
            " them, failed ones included. Latency over: what the median and p90 are taken from."
        ),
        "",
    ]
    md += _table(
        ["model", *FIGURES, "stored $", "paid $", "median s", "p90 s", "latency over"], table
    )
    md += [
        "## By the model that served the reference verdict",
        "",
        "Approximate: sticky routing over-reads the fallback (findings §8.2).",
        "",
    ]
    md += _table(
        ["reference served by", "model", *FIGURES],
        [
            [s, m, *_figures([r for r in rows if r.ref_served == s])]
            for s in served
            for m, rows in by.items()
        ],
    )
    md.append(
        f"Reproduced: {CANDIDATE_MODEL} under the experiment's routing, bucket agreement"
        f" {agree:.3f} on {len(both)} rows; findings.md §4 has 0.888 on 2278 rows."
    )
    return "\n".join(md)


def _span(xs: list[float]) -> str:
    return f"{min(xs):.2f}" if min(xs) == max(xs) else f"{min(xs):.2f}–{max(xs):.2f}"


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    configure(s.log_level)
    exp, root = s.experiment, s.papers
    run_file, handcheck_file = exp / "run.json", exp / "handcheck.csv"
    latency_file, report_file = exp / "latency.json", exp / "report.md"
    ap = argparse.ArgumentParser(prog="python -m doculib.tools.experiment")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("prepare").add_argument("--claims", type=Path, required=True)
    sub.add_parser("handcheck").add_argument("--n", type=int, default=40)
    sub.add_parser("latency").add_argument("--claims", type=int, default=3)
    sub.add_parser("report").add_argument("--handcheck", type=Path, default=handcheck_file)
    for name in ("submit", "collect", "reask"):
        p = sub.add_parser(name)
        p.add_argument("--model", choices=MODELS, required=True)
        if name == "submit":
            p.add_argument("--claims", help="comma-separated claim ids")
            p.add_argument("--dry-run", action="store_true")
        if name == "collect":
            p.add_argument("--wait", action="store_true")
    for name in ("judge", "compare"):  # any model; neither builds an Anthropic client
        p = sub.add_parser(name)
        p.add_argument("--model", choices=list(EFFORT), required=True)
        p.add_argument("--effort", choices=("none", "low", "medium", "high", "xhigh", "max"))
        if name == "judge":
            p.add_argument("--claims", help="comma-separated claim ids")
            p.add_argument("--max-usd", type=float, default=10.0)
    a = ap.parse_args(argv)
    load_env(env_file())
    if getattr(a, "effort", None):
        EFFORT[a.model] = a.effort  # before anything is asked: the effort is in every verdict key
    db, run = connect(s.mongo, s.mongo_db), load_run(run_file)
    if a.cmd == "judge":
        judge_model(
            run,
            a.model,
            db,
            make_call(),
            a.claims.split(",") if a.claims else None,
            a.max_usd,
            root=root,
        )
        return
    if a.cmd == "compare":
        lat = json.loads(latency_file.read_text()) if latency_file.exists() else None
        md = compare(run, db, a.model, lat, root=root)
        path = exp / f"compare-{a.model}-{EFFORT[a.model]}.md"
        path.write_text(md)
        print(md + f"\n\n(written to {path})")
        return
    if a.cmd in ("handcheck", "report"):
        rows = rows_from(run, db, root)
        ex = excluded(rows)
        if a.cmd == "handcheck":
            n = write_handcheck(
                handcheck_sample([r for r in rows if r.claim_id not in ex], a.n),
                run,
                db,
                handcheck_file,
                root,
            )
            print(f"{n} rows in {handcheck_file}")
        else:
            lat = json.loads(latency_file.read_text()) if latency_file.exists() else None
            md = report_md(
                rows, run, db, handcheck_result(a.handcheck, prompt_sha(REFERENCE_MODEL)), lat
            )
            report_file.write_text(md)
            print(md.splitlines()[0] + f"\n(written to {report_file})")
        return
    client = anthropic_client()
    call = partial(call_claude, client)
    out: Any  # each command's own result
    if a.cmd == "latency":
        out = latency(run, db, rows_from(run, db, root), call, a.claims, root=root)
        latency_file.write_text(json.dumps(out, indent=1))
        print(json.dumps(out, indent=1))
        return
    search_fn = real_search(db, qdrant_url=s.qdrant_url, qdrant_key=s.qdrant_api_key)
    with httpx.Client(timeout=60) as http:
        if a.cmd == "preflight":
            out = preflight(db, http, call, search_fn, client.models, root=root)
        elif a.cmd == "prepare":
            claims = json.loads(a.claims.read_text())
            out = prepare(claims, run, db, http, call, search_fn, root=root)
        elif a.cmd == "submit":
            ids = a.claims.split(",") if a.claims else None
            out = submit(run, a.model, db, batches_client(client), ids, a.dry_run, root=root)
        elif a.cmd == "collect":
            out = collect(run, a.model, db, client.messages.batches, a.wait, root=root)
        else:
            out = reask(run, a.model, db, call, root)
    if a.cmd != "preflight":
        save_run(run, run_file)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
