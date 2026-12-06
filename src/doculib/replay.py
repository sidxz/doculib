"""The yardstick for a change of store: ask every stored claim again with every model call blocked,
write one normalized answer per (text, claim model, judge model, reread), and diff two such runs."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from doculib.api import SupportRequest, support_body
from doculib.claims import Claim, claim_key, claim_sha
from doculib.config import JUDGE_MODEL, PAPERS, ROOT
from doculib.decisions import get, open_decisions
from doculib.judge import judge
from doculib.llm import load_env
from doculib.retrieve import Search, real_search

VOLATILE = ("id", "timing_ms", "cost", "gate")
ITEM_KEYS = ("passage_id", "bucket", "evidence_lines", "flagged", "reason", "provisional",
             "decided_by", "strength")
PAPER_KEYS = ("id", "title", "design", "citations", "is_retracted")
LISTS = ("supports", "refutes", "near_misses", "neutral", "provisional")
SKIP = ("papers", "raw")


class Blocked(Exception):
    """Raised by the stubs that stand in for a model call or Jev: replay reads only the cache."""


def _blocked(*_a, **_k):
    raise Blocked("replay reads only the cache")


def claim_texts(data: Path) -> list[str]:
    """Every claim text under `data`, first spelling kept, deduped on its whitespace-normalised form."""
    found: list[str] = []
    run = data / "experiment" / "run.json"
    if run.exists():
        found += [c["text"] for c in json.loads(run.read_text())["claims"]]
    for p in sorted(data.rglob("*")):
        if p.suffix not in (".json", ".ndjson") or p.name == "run.json" or not p.is_file() \
                or p.relative_to(data).parts[0] in SKIP:
            continue
        try:
            if p.suffix == ".json":
                d = json.loads(p.read_text())
                if isinstance(d, dict) and "supports" in d and "claim" in d:
                    found.append(d["claim"])
            else:
                for line in p.read_text().splitlines():
                    d = json.loads(line)
                    if isinstance(d, dict) and d.get("event") == "done":
                        found.append(d["response"]["claim"])
        except (ValueError, KeyError, TypeError, UnicodeDecodeError):
            continue
    seen: dict[str, str] = {}
    for t in found:
        if isinstance(t, str):
            seen.setdefault(" ".join(t.split()), t)
    return list(seen.values())


def normalize(body: dict) -> dict:
    """A /claims/support body without what differs between two asks, each item cut to what a
    store must reproduce."""
    out = {k: v for k, v in body.items() if k not in VOLATILE}
    for name in LISTS:
        out[name] = [{**{k: i[k] for k in ITEM_KEYS},
                      "paper": {k: i["paper"][k] for k in PAPER_KEYS}} for i in body[name]]
    return out


def _models(con: sqlite3.Connection, text: str) -> list[tuple[str, Claim, list[str]]]:
    """(claim model, typed claim, judge models) for each claim model that stored an answer."""
    cs = claim_key(text).claim_sha
    out = []
    for (model,) in con.execute(
            "SELECT DISTINCT model FROM decisions WHERE stage = 'claim' AND claim_sha = ?"
            " ORDER BY model", (cs,)).fetchall():
        hit = get(con, claim_key(text, model))
        if hit is None or "claim" not in hit["response"]:
            continue  # a refusal: no typed claim to judge
        claim = Claim.model_validate(hit["response"]["claim"])
        judges = [m for (m,) in con.execute(
            "SELECT DISTINCT model FROM decisions WHERE stage = 'claude' AND claim_sha = ?"
            " ORDER BY model", (claim_sha(claim),))]
        out.append((model, claim, judges or [JUDGE_MODEL]))
    return out


def capture(texts: list[str], *, con: sqlite3.Connection, search_fn: Search, root: Path,
            out: Path) -> int:
    """Append one JSON line per (text, claim model, judge model, reread); returns the lines."""
    db = Path(con.execute("PRAGMA database_list").fetchone()[2])
    n = 0
    with out.open("a") as f:
        for text in texts:
            rows = _models(con, text)
            keys = [(cm, jm, rr) for cm, _, jms in rows for jm in jms for rr in (False, True)]
            for cm, jm, rr in keys or [(None, None, None)]:
                line = {"text": text, "claim_model": cm, "judge_model": jm, "reread": rr}
                try:
                    if cm is None:
                        raise LookupError("claim not stored")
                    with closing(_blocked_http()) as http:
                        j = judge(text, "personal", con=con, search_fn=search_fn, http=http,
                                  call=_blocked, model=jm, claim_model=cm, reread=rr,
                                  db_path=db, root=root)
                    req = SupportRequest(claim=text, claim_model=cm, judge_model=jm,
                                         reread_flagged=rr)
                    line["answer"] = normalize(support_body(j, req, root))
                except Exception as e:  # noqa: BLE001 - one claim's failure must not stop the run
                    line["error"] = str(e) if isinstance(e, LookupError) else \
                        f"{type(e).__name__}: {e}"
                f.write(json.dumps(line) + "\n")
                n += 1
    return n


def _blocked_http():
    import httpx

    return httpx.Client(transport=httpx.MockTransport(_blocked))


def _load(path: Path) -> dict[tuple, dict]:
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {(r["text"], r["claim_model"], r["judge_model"], r["reread"]): r for r in rows}


def _mapped(line: dict, id_map: dict[str, str]) -> dict:
    """The answer with every passage and paper id of the first run renamed through `id_map`."""
    def pid(x: str) -> str:
        head, sep, tail = x.partition(":")
        return id_map.get(x) or id_map.get(head, head) + sep + tail

    a = json.loads(json.dumps(line.get("answer") or {}))
    for name in LISTS:
        for i in a.get(name, []):
            i["passage_id"] = pid(i["passage_id"])
            i["paper"]["id"] = id_map.get(i["paper"]["id"], i["paper"]["id"])
    return a


def _ids(answer: dict, name: str) -> list[str]:
    return [i["passage_id"] for i in answer.get(name, [])]


def diff(before: Path, after: Path, id_map: dict[str, str]) -> str:
    """Markdown: per line key identical or not, and what differs."""
    b, a = _load(before), _load(after)
    out, same = [], 0
    for k in sorted(b.keys() | a.keys(), key=str):
        text, cm, jm, rr = k
        head = f"- {text!r} (claim {cm}, judge {jm}, reread {rr}): "
        if k not in a or k not in b:
            out.append(head + f"only in the {'before' if k in b else 'after'} run")
            continue
        x, y = _mapped(b[k], id_map), a[k].get("answer") or {}
        if x == y and b[k].get("error") == a[k].get("error"):
            same += 1
            continue
        out.append(head + "DIFFERS")
        if b[k].get("error") != a[k].get("error"):
            out.append(f"  - error: {b[k].get('error')!r} became {a[k].get('error')!r}")
        for name in LISTS:
            xi, yi = (_ids(r, name) for r in (x, y))
            for p in [p for p in xi if p not in yi]:
                out.append(f"  - {name}: {p} only in before")
            for p in [p for p in yi if p not in xi]:
                out.append(f"  - {name}: {p} only in after")
            common = set(xi) & set(yi)
            if [p for p in xi if p in common] != [p for p in yi if p in common]:
                out.append(f"  - {name}: order changed")
            by = {i["passage_id"]: i for i in x.get(name, [])}
            for i in y.get(name, []):
                if i["passage_id"] in by and by[i["passage_id"]] != i:
                    out.append(f"  - {name}: {i['passage_id']} differs in "
                               + ", ".join(f for f in i if by[i["passage_id"]][f] != i[f]))
        rest = [f for f in x.keys() | y.keys() if f not in LISTS and x.get(f) != y.get(f)]
        if rest:
            out.append(f"  - other fields differ: {', '.join(sorted(rest))}")
    n = len(b.keys() | a.keys())
    return f"# Replay diff\n\n{same} of {n} line keys identical.\n\n" + "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m doculib.replay")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--db", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("diff")
    d.add_argument("before", type=Path)
    d.add_argument("after", type=Path)
    d.add_argument("--id-map", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "capture":
        load_env()  # judge checks its keys are set; no call is ever made
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with closing(open_decisions(a.db)) as con:
            n = capture(claim_texts(ROOT), con=con, search_fn=real_search(), root=PAPERS,
                        out=a.out)
        print(f"{n} lines written to {a.out}")
    else:
        print(diff(a.before, a.after, json.loads(a.id_map.read_text()) if a.id_map else {}))


if __name__ == "__main__":
    main()
