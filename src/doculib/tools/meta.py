"""python -m doculib.tools.meta {citations,design,status}: ranking metadata, filled offline."""

import argparse
import json

import httpx

from doculib.db import connect
from doculib.llm import load_env
from doculib.logs import configure
from doculib.meta import classify_designs, fetch_citations, status
from doculib.settings import env_file, get_settings


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    configure(s.log_level)
    load_env(env_file())
    ap = argparse.ArgumentParser(prog="python -m doculib.tools.meta")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("citations").add_argument("--refresh", action="store_true")
    d = sub.add_parser("design")
    d.add_argument("--max-usd", type=float, required=True)
    d.add_argument("--limit", type=int)
    sub.add_parser("status")
    a = ap.parse_args(argv)
    db = connect(s.mongo, s.mongo_db)
    if a.cmd == "status":
        res = status(db)
    else:
        with httpx.Client(timeout=60, headers={"User-Agent": "doculib"}) as http:
            if a.cmd == "citations":
                res = {"stored": fetch_citations(db, http, refresh=a.refresh)}
            else:
                res = classify_designs(db, http, max_usd=a.max_usd, limit=a.limit, root=s.papers)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
