"""The yardstick for a change of store: ask every stored claim again with every model call blocked,
write one normalized answer per (text, claim model, judge model, reread), and diff two such runs."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from typing import Any, NoReturn

import httpx

from doculib.claims import Claim, claim_key, claim_prompt_sha, claim_sha
from doculib.config import check_viewer
from doculib.db import Db, connect
from doculib.decisions import get
from doculib.judge import judge
from doculib.llm import load_env
from doculib.logs import configure
from doculib.retrieve import Search, real_search
from doculib.settings import Settings, env_file, get_settings
from doculib.web.answers import SupportRequest, support_body

VOLATILE = ("id", "timing_ms", "cost", "gate")
ITEM_KEYS = (
    "passage_id",
    "bucket",
    "evidence_lines",
    "flagged",
    "reason",
    "provisional",
    "decided_by",
    "strength",
)
PAPER_KEYS = ("id", "title", "design", "citations", "is_retracted")
LISTS = ("supports", "refutes", "near_misses", "neutral", "provisional")


class Blocked(Exception):
    """Raised by the stubs that stand in for a model call or Jev: replay reads only the cache."""


def _blocked(*_a: object, **_k: object) -> NoReturn:
    raise Blocked("replay reads only the cache")


def stored_texts(db: Db) -> list[tuple[str, str]]:
    """(text, claim model) of each claim answer stored under today's prompt, oldest first; an
    answer under an older prompt would be typed again by today's code, so it cannot be replayed."""
    out: dict[tuple[str, str], None] = {}
    for d in db.decisions.find(
        {"stage": "claim", "response.text": {"$ne": None}},
        {"model": 1, "prompt_sha": 1, "response.text": 1},
    ).sort([("created_at", 1), ("_id", 1)]):
        try:
            if d["prompt_sha"] == claim_prompt_sha(d["model"]):
                out[(d["response"]["text"], d["model"])] = None
        except KeyError:  # a model no longer configured
            continue
    return list(out)


def normalize(body: dict[str, Any]) -> dict[str, Any]:
    """A /claims/support body without what differs between two asks, each item cut to what a
    store must reproduce."""
    out = {k: v for k, v in body.items() if k not in VOLATILE}
    for name in LISTS:
        out[name] = [
            {**{k: i[k] for k in ITEM_KEYS}, "paper": {k: i["paper"][k] for k in PAPER_KEYS}}
            for i in body[name]
        ]
    return out


def capture(
    texts: list[tuple[str, str]],
    *,
    db: Db,
    search_fn: Search,
    s: Settings,
    viewer: str,
    out: Path,
) -> int:
    """Write (truncating `out`) one JSON line per (text, claim model, judge model, reread) of
    `texts`, a list of (text, claim model), asked as the server on `s` asks; returns the lines."""
    n = 0
    with out.open("w") as f:
        for text, cm in texts:
            hit = get(db, claim_key(text, cm))
            claim = Claim.model_validate(hit["response"]["claim"]) if hit else None
            judges = (
                sorted(
                    db.decisions.distinct(
                        "model", {"stage": "claude", "claim_sha": claim_sha(claim)}
                    )
                )
                if claim
                else []
            )
            for jm in judges or [s.judge_model]:
                for rr in (False, True) if claim else (False,):
                    line = {"text": text, "claim_model": cm, "judge_model": jm, "reread": rr}
                    try:
                        if claim is None:
                            raise LookupError("claim not stored")
                        with closing(_blocked_http()) as http:
                            j = judge(
                                text,
                                "personal",
                                db=db,
                                search_fn=search_fn,
                                http=http,
                                call=_blocked,
                                model=jm,
                                claim_model=cm,
                                reread=rr,
                                root=s.papers,
                                viewer=viewer,
                            )  # as the server asks
                        req = SupportRequest(
                            claim=text, claim_model=cm, judge_model=jm, reread_flagged=rr
                        )
                        line["answer"] = normalize(support_body(j, req, s.papers, s))
                    except Exception as e:  # noqa: BLE001 - one claim's failure must not stop the run
                        line["error"] = (
                            str(e) if isinstance(e, LookupError) else f"{type(e).__name__}: {e}"
                        )
                    f.write(json.dumps(line) + "\n")
                    n += 1
    return n


def _blocked_http() -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(_blocked))


def _load(path: Path) -> dict[tuple[Any, ...], dict[str, Any]]:
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {(r["text"], r["claim_model"], r["judge_model"], r["reread"]): r for r in rows}


def _mapped(line: dict[str, Any], id_map: dict[str, str]) -> dict[str, Any]:
    """The answer with every passage and paper id of the first run renamed through `id_map`."""

    def pid(x: str) -> str:
        head, sep, tail = x.partition(":")
        return id_map.get(x) or id_map.get(head, head) + sep + tail

    a: dict[str, Any] = json.loads(json.dumps(line.get("answer") or {}))
    for name in LISTS:
        for i in a.get(name, []):
            i["passage_id"] = pid(i["passage_id"])
            i["paper"]["id"] = id_map.get(i["paper"]["id"], i["paper"]["id"])
    return a


def _ids(answer: dict[str, Any], name: str) -> list[str]:
    return [i["passage_id"] for i in answer.get(name, [])]


def diff(before: Path, after: Path, id_map: dict[str, str]) -> str:
    """Markdown: per line key identical or not, and what differs. `id_map` is keyed by paper id
    (PMID111 -> UP111-abc) and renames the first run's passage and paper ids."""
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
                    out.append(
                        f"  - {name}: {i['passage_id']} differs in "
                        + ", ".join(f for f in i if by[i["passage_id"]][f] != i[f])
                    )
        rest = [f for f in x.keys() | y.keys() if f not in LISTS and x.get(f) != y.get(f)]
        if rest:
            out.append(f"  - other fields differ: {', '.join(sorted(rest))}")
    n = len(b.keys() | a.keys())
    return f"# Replay diff\n\n{same} of {n} line keys identical.\n\n" + "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    configure(s.log_level)
    ap = argparse.ArgumentParser(prog="python -m doculib.tools.replay")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--mongo-db", default=s.mongo_db)
    c.add_argument("--viewer", type=check_viewer, required=True, help="the viewer asked as")
    c.add_argument("--out", type=Path, required=True)
    d = sub.add_parser("diff")
    d.add_argument("before", type=Path)
    d.add_argument("after", type=Path)
    d.add_argument("--id-map", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "capture":
        load_env(env_file())  # judge checks its keys are set; no call is ever made
        a.out.parent.mkdir(parents=True, exist_ok=True)
        db = connect(s.mongo, a.mongo_db)
        search_fn = real_search(db, qdrant_url=s.qdrant_url, qdrant_key=s.qdrant_api_key)
        n = capture(stored_texts(db), db=db, search_fn=search_fn, s=s, viewer=a.viewer, out=a.out)
        print(f"{n} lines written to {a.out}")
    else:
        print(diff(a.before, a.after, json.loads(a.id_map.read_text()) if a.id_map else {}))


if __name__ == "__main__":
    main()
