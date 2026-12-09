"""The doculib command line: `doculib serve` starts the server. It calls no model."""

import argparse
import sys

from doculib.logs import configure
from doculib.settings import get_settings


def serve(a: argparse.Namespace) -> None:
    import uvicorn  # only here: the module must import without loading the server

    uvicorn.run(  # the app is built, on the settings, as the server starts
        "doculib.web.app:create_app",
        factory=True,
        host=a.host,
        port=a.port,
        log_config=None,
        access_log=False,  # its line quotes the query string
    )


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="doculib", description="The doculib server.")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve", help="Start the server.", description="Start the server.")
    p.set_defaults(run=serve)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    return ap


def main(argv: list[str] | None = None) -> int:
    configure(get_settings().log_level)
    a = parser().parse_args(argv)
    try:
        a.run(a)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
