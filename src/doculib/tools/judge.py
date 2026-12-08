"""python -m doculib.tools.judge CLAIM: one claim judged end to end, printed or as JSON."""

import argparse
import json

import httpx

from doculib.config import JUDGE_MODEL
from doculib.db import connect
from doculib.judge import judge
from doculib.llm import load_env, make_call
from doculib.logs import configure
from doculib.retrieve import real_search


def main(argv: list[str] | None = None) -> None:
    configure()
    ap = argparse.ArgumentParser(prog="python -m doculib.tools.judge")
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
