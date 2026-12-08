"""python -m doculib.tools.judge CLAIM: one claim judged end to end, printed or as JSON."""

import argparse
import json

import httpx

from doculib.db import connect
from doculib.judge import judge
from doculib.llm import load_env, make_call
from doculib.logs import configure
from doculib.retrieve import real_search
from doculib.settings import env_file, get_settings


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    configure(s.log_level)
    ap = argparse.ArgumentParser(prog="python -m doculib.tools.judge")
    ap.add_argument("claim")
    ap.add_argument("--edition", choices=("personal", "public"), default="personal")
    ap.add_argument("--model", default=s.judge_model)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    load_env(env_file())
    db = connect(s.mongo, s.mongo_db)
    with httpx.Client(timeout=30) as http:
        j = judge(
            a.claim,
            a.edition,
            db=db,
            search_fn=real_search(db, qdrant_url=s.qdrant_url, qdrant_key=s.qdrant_api_key),
            http=http,
            call=make_call(),
            model=a.model,
            claim_model=s.claim_model,
            root=s.papers,
            reference_run=s.experiment / "run.json",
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
