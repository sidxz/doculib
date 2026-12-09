"""python -m doculib.tools.meta {citations,status}: ranking metadata, filled offline."""

import argparse
import json

import httpx

from doculib.db import connect
from doculib.logs import configure
from doculib.meta import fetch_citations, status
from doculib.settings import get_settings


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    configure(s.log_level)
    ap = argparse.ArgumentParser(prog="python -m doculib.tools.meta")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("citations").add_argument("--refresh", action="store_true")
    sub.add_parser("status")
    a = ap.parse_args(argv)
    db = connect(s.mongo, s.mongo_db)
    if a.cmd == "status":
        res = status(db)
    else:
        with httpx.Client(timeout=60, headers={"User-Agent": "doculib"}) as http:
            res = {"stored": fetch_citations(db, http, refresh=a.refresh)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
