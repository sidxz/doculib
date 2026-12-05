"""The experiment that decides whether Jev's drop holds, and at what threshold.

python -m doculib.experiment preflight | prepare --claims PATH | submit --model M | collect --model M
                             | reask --model M
"""

import argparse
import json
import os
import sqlite3
import time
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from statistics import mean

import httpx

from doculib.claims import Claim, ClaimError, claim_sha, parse_claim, search_query
from doculib.config import (
    CANDIDATE_MODEL,
    CANDIDATES,
    DB,
    EXPERIMENT,
    MAX_SPEND_USD,
    PAPERS,
    REFERENCE_MODEL,
)
from doculib.decisions import Key, get, open_decisions, put_many, sha
from doculib.jev import jev_all
from doculib.llm import Call, anthropic_client, call_claude, cost, load_env, read_message
from doculib.retrieve import Candidate, Search, candidates, real_search
from doculib.verdict import (
    Checked,
    Refusal,
    VerdictError,
    answer_record,
    check,
    claude_all,
    prompt_sha,
    verdict_params,
)

RUN = EXPERIMENT / "run.json"
MODELS = (REFERENCE_MODEL, CANDIDATE_MODEL)
# research §8, verbatim from the TPQ (2C5); preflight's smoke claim, never an expected result
DNAN = ("Has an inhibitor of DnaN target shown activity against mTB in a non-replicating assay"
        " (other than caseum or a caseum surrogate)?")
DEFAULT_TOKENS = (1300, 1000)  # in, out per verdict, until 20 verdicts have been measured


class ExperimentError(Exception):
    pass


def load_run(path: Path = RUN) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"claims": [], "batches": {}}


def save_run(run: dict, path: Path = RUN) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(run, indent=1))
    os.replace(tmp, path)


def claim_of(run: dict, i: int) -> Claim:
    return Claim.model_validate(run["claims"][i]["claim"])


def _claim_indices(run: dict, claim_ids: list[str] | None = None) -> list[int]:
    return [i for i, c in enumerate(run["claims"])
            if "hits" in c and (claim_ids is None or c["id"] in claim_ids)]


def frozen(run: dict, i: int, db_path: Path = DB, root: Path = PAPERS) -> list[Candidate]:
    """Claim i's frozen hits, through the guard, keeping only passages whose text is unchanged."""
    hits = run["claims"][i].get("hits", [])
    want = {h["passage_id"]: h["sha"] for h in hits}
    return [c for c in candidates(hits, "personal", db_path, root) if want[c.passage_id] == c.sha]


def custom_id(claim_sha_: str, cand: Candidate) -> str:
    """From content, never position: an edit to run.json cannot misfile a verdict."""
    return f"{claim_sha_}_{sha(cand.passage_id + cand.sha)}"


def _key(model: str, cs: str, c: Candidate) -> Key:
    return Key("claude", model, prompt_sha(model), cs, c.passage_id, c.sha)


def requests_for(run: dict, model: str, con: sqlite3.Connection,
                 claim_ids: list[str] | None = None, db_path: Path = DB,
                 root: Path = PAPERS) -> list[tuple[str, dict]]:
    """(custom_id, params) for every frozen passage with no stored verdict or refusal."""
    out = []
    for i in _claim_indices(run, claim_ids):
        claim, cs = claim_of(run, i), run["claims"][i]["claim_sha"]
        for c in frozen(run, i, db_path, root):
            if get(con, _key(model, cs, c)) is None:
                out.append((custom_id(cs, c), verdict_params(claim, c, model)))
    return out


def mean_tokens(con: sqlite3.Connection, model: str) -> tuple[float, float, int]:
    rows = con.execute(
        "SELECT json_extract(response, '$.usage.input_tokens'),"
        " json_extract(response, '$.usage.output_tokens') FROM decisions"
        " WHERE stage = 'claude' AND model = ? AND json_extract(response, '$.usage') IS NOT NULL",
        (model,)).fetchall()
    if len(rows) < 20:
        return *DEFAULT_TOKENS, len(rows)
    return mean(r[0] for r in rows), mean(r[1] for r in rows), len(rows)


def estimate(con: sqlite3.Connection, model: str, n: int) -> float:
    tin, tout, _ = mean_tokens(con, model)
    return n * cost(model, {"input_tokens": tin, "output_tokens": tout}, batch=True)


def spent(con: sqlite3.Connection, run: dict) -> float:
    """Every decision on the run's claims, the claim parses included."""
    shas = [c["claim_sha"] for c in run["claims"] if "claim_sha" in c]
    shas += [sha(" ".join(c["text"].split())) for c in run["claims"]]
    if not shas:
        return 0.0
    q = ("SELECT COALESCE(SUM(cost_usd), 0) FROM decisions"
         f" WHERE claim_sha IN ({','.join('?' * len(shas))})")
    return con.execute(q, shas).fetchone()[0]


def submit(run: dict, model: str, con: sqlite3.Connection, batches,
           claim_ids: list[str] | None = None, dry_run: bool = False, db_path: Path = DB,
           root: Path = PAPERS) -> dict:
    if any(not b["collected"] for b in run["batches"].get(model, [])):
        raise ExperimentError(f"a {model} batch is uncollected; collect it first")
    reqs = requests_for(run, model, con, claim_ids, db_path, root)
    est, done = estimate(con, model, len(reqs)), spent(con, run)
    summary = {"model": model, "n": len(reqs), "estimate_usd": round(est, 2),
               "spent_usd": round(done, 2), "over_cap": done + est > MAX_SPEND_USD}
    if dry_run or not reqs:
        return summary
    if summary["over_cap"]:
        raise ExperimentError(f"spent ${done:.2f} + estimate ${est:.2f} is over the"
                              f" ${MAX_SPEND_USD:.0f} cap")
    b = batches.create(requests=[{"custom_id": cid, "params": p} for cid, p in reqs])
    run["batches"].setdefault(model, []).append({
        "id": b.id, "n": len(reqs), "claims": claim_ids, "collected": False,
        "submitted_at": datetime.now(UTC).isoformat()})
    return summary | {"batch": b.id}


def collect(run: dict, model: str, con: sqlite3.Connection, batches, wait: bool = False,
            poll_s: int = 60, db_path: Path = DB, root: Path = PAPERS) -> dict:
    """Store each ended batch's answers and refusals under the live path's keys."""
    counts = Counter(answered=0, refused=0, failed=0, changed=0, pending=0)
    todo = [b for b in run["batches"].get(model, []) if not b["collected"]]
    index = {}
    for i in _claim_indices(run) if todo else []:
        claim, cs = claim_of(run, i), run["claims"][i]["claim_sha"]
        for c in frozen(run, i, db_path, root):
            index[custom_id(cs, c)] = (claim, cs, c)
    for b in todo:
        status = batches.retrieve(b["id"]).processing_status
        while status != "ended" and wait:
            time.sleep(poll_s)
            status = batches.retrieve(b["id"]).processing_status
        if status != "ended":
            counts["pending"] += 1
            continue
        rows = []
        for r in batches.results(b["id"]):
            if (hit := index.get(r.custom_id)) is None:
                counts["changed"] += 1  # the passage is gone or its text changed since submit
                continue
            claim, cs, c = hit
            if r.result.type != "succeeded":
                counts["failed"] += 1  # errored, expired or canceled: left for a resubmit
                continue
            text, info = read_message(r.result.message)
            usd = cost(model, info, batch=True)
            if info["refusal"]:
                rows.append((_key(model, cs, c), {"refused": info["refusal"]}, None, usd))
                counts["refused"] += 1
                continue
            try:
                if text is None:
                    raise VerdictError(f"no answer (stop_reason {info['stop_reason']})")
                checked = check(text, claim, c)
            except VerdictError:
                counts["failed"] += 1
                continue
            rows.append((_key(model, cs, c), answer_record(checked, info), None, usd))
            counts["answered"] += 1
        put_many(con, rows)
        b["collected"] = True
    return dict(counts)


def reask(run: dict, model: str, con: sqlite3.Connection, call: Call, db_path: Path = DB,
          root: Path = PAPERS) -> dict:
    """Ask every stored refusal again in real time (Opus with the fallback)."""
    asked = answered = 0
    for i in _claim_indices(run):
        claim, cs = claim_of(run, i), run["claims"][i]["claim_sha"]
        refused = [c for c in frozen(run, i, db_path, root)
                   if "refused" in ((get(con, _key(model, cs, c)) or {}).get("response") or {})]
        if refused:
            res = claude_all(con, call, claim, refused, model, refresh=True)
            asked += len(refused)
            answered += sum(isinstance(r, Checked) for r in res.values())
    return {"asked": asked, "answered": answered}


def _verdict_summary(con, claim: Claim, cands: list[Candidate], model: str, res: dict) -> dict:
    usage = [r["response"]["usage"] for c in cands
             if (r := get(con, _key(model, claim_sha(claim), c))) and "usage" in r["response"]]
    return {"answered": sum(isinstance(r, Checked) for r in res.values()),
            "refused": dict(Counter(r.category for r in res.values() if isinstance(r, Refusal))),
            "failed": sum(r is None for r in res.values()),
            "mean_input_tokens": round(mean(u["input_tokens"] for u in usage)) if usage else None,
            "mean_output_tokens": round(mean(u["output_tokens"] for u in usage)) if usage else None}


def preflight(con: sqlite3.Connection, http: httpx.Client, call: Call, search_fn: Search,
              models_client, n: int = 50, db_path: Path = DB, root: Path = PAPERS) -> dict:
    """Credentials, then the real paths on 50 candidates of the DnaN question, both models."""
    import anthropic

    status = {k: "set" if os.environ.get(k) else "missing"
              for k in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")}
    try:
        models_client.retrieve(REFERENCE_MODEL)
        status["anthropic"] = "ok"
    except anthropic.APIError as e:
        status["anthropic"] = f"failed ({type(e).__name__})"
    print(json.dumps(status))
    if status["OPENROUTER_API_KEY"] == "missing" or status["anthropic"] != "ok":
        raise ExperimentError("credentials are not ready")
    claim = parse_claim(con, call, DNAN)
    cands = candidates(search_fn(search_query(claim), "personal", CANDIDATES), "personal",
                       db_path, root)[:n]
    jev = jev_all(con, http, claim, cands, tries=5)
    out = {"claim": claim.model_dump(), "candidates": len(cands),
           "jev_failed": sum(d is None for d in jev.values())}
    for m in MODELS:
        out[m] = _verdict_summary(con, claim, cands, m, claude_all(con, call, claim, cands, m))
    return out


def prepare(specs: list[dict], run: dict, con: sqlite3.Connection, http: httpx.Client,
            call: Call, search_fn: Search, db_path: Path = DB, root: Path = PAPERS) -> list[dict]:
    """Type, search and freeze each claim, then ask Jev about every candidate."""
    if any(run["batches"].values()):
        raise ExperimentError("run.json has batches; its candidates are frozen")
    run["claims"], summary = [], []
    for spec in specs:
        entry = dict(spec)
        try:
            claim = parse_claim(con, call, spec["text"])
        except ClaimError as e:
            run["claims"].append(entry | {"error": str(e)})
            summary.append({"id": spec["id"], "error": str(e)})
            continue
        q = search_query(claim)
        cands = candidates(search_fn(q, "personal", CANDIDATES), "personal", db_path, root)
        t0 = time.perf_counter()
        jev = jev_all(con, http, claim, cands, tries=5)
        entry |= {"claim": claim.model_dump(), "claim_sha": claim_sha(claim), "query": q,
                  "hits": [{"passage_id": c.passage_id, "paper_id": c.paper_id, "first": c.first,
                            "last": c.last, "section": c.section, "kind": c.kind,
                            "score": c.score, "sha": c.sha} for c in cands],
                  "jev_wall_s": round(time.perf_counter() - t0, 2),
                  "jev_failed": sum(d is None for d in jev.values())}
        run["claims"].append(entry)
        summary.append({"id": spec["id"], "candidates": len(cands),
                        "jev_failed": entry["jev_failed"], "jev_wall_s": entry["jev_wall_s"]})
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m doculib.experiment")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("prepare").add_argument("--claims", type=Path, required=True)
    for name in ("submit", "collect", "reask"):
        p = sub.add_parser(name)
        p.add_argument("--model", choices=MODELS, required=True)
        if name == "submit":
            p.add_argument("--claims", help="comma-separated claim ids")
            p.add_argument("--dry-run", action="store_true")
        if name == "collect":
            p.add_argument("--wait", action="store_true")
    a = ap.parse_args(argv)
    load_env()
    con, run = open_decisions(), load_run()
    client = anthropic_client()
    call = partial(call_claude, client)
    with httpx.Client(timeout=60) as http:
        if a.cmd == "preflight":
            out = preflight(con, http, call, real_search(), client.models)
        elif a.cmd == "prepare":
            out = prepare(json.loads(a.claims.read_text()), run, con, http, call, real_search())
        elif a.cmd == "submit":
            ids = a.claims.split(",") if a.claims else None
            out = submit(run, a.model, con, client.messages.batches, ids, a.dry_run)
        elif a.cmd == "collect":
            out = collect(run, a.model, con, client.messages.batches, a.wait)
        else:
            out = reask(run, a.model, con, call)
    if a.cmd != "preflight":
        save_run(run)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
