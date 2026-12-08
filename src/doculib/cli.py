"""The doculib command line: a thin client of the HTTP API, and `doculib serve` to start it."""

import argparse
import json
import os
import re
import sys
from collections.abc import Callable, Iterator
from typing import Any
from urllib.parse import quote

import httpx

from doculib.logs import configure
from doculib.settings import get_settings

DEFAULT_URL = "http://127.0.0.1:8100"
DROPPED = "the connection dropped before the answer was complete"
LISTS = {
    "supports": "Supporting",
    "refutes": "Refuting",
    "near_misses": "Near misses",
    "provisional": "Unjudged",
}
SIDES = ("supports", "refutes", "near_misses")  # the summary's sources, in the page's order
MAX_SOURCES = 40
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")  # Unicode's Cc, less tab and newline


class Failed(Exception):
    """A reason the command could not answer; it goes to stderr and the exit code is 1."""


class Unexpected(Exception):
    """A reply no doculib server sends: the address points at something else."""


def joined(*parts: object, sep: str = " ") -> str:
    return sep.join(str(x) for x in parts if x)


def plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def usd(x: float) -> str:
    return f"${x:.4f}"


def clean(text: str) -> str:
    """Server text made safe for a terminal: no control characters but newline and tab."""
    return CONTROL.sub("", text)


def say(text: str) -> None:
    print(clean(text), file=sys.stderr, flush=True)


def detail(r: httpx.Response) -> str:
    """The server's reason for a reply that is not a 200, as the page words it."""
    try:
        body = r.json()
    except ValueError:
        body = None
    d = body.get("detail") if isinstance(body, dict) else None
    if isinstance(d, list):  # FastAPI's 422
        return "; ".join(x["msg"] for x in d)
    return d if isinstance(d, str) else f"the server answered {r.status_code} {r.reason_phrase}"


def get(client: httpx.Client, path: str, **params: Any) -> dict[str, Any]:
    r = client.get(path, params=params)
    if r.status_code != 200:
        raise Failed(detail(r))
    try:
        body = r.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise Unexpected
    return body


def events(client: httpx.Client, path: str, body: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The NDJSON events of POST path, up to `done`; an `error` event or a cut stream is Failed."""
    with client.stream("POST", path, json=body) as r:
        if r.status_code != 200:
            r.read()
            raise Failed(detail(r))
        unreadable = False  # a line that is not JSON is a cut only if it is the last
        for line in r.iter_lines():
            if unreadable:
                raise Unexpected
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                unreadable = True
                continue
            if not isinstance(ev, dict) or "event" not in ev:
                raise Unexpected
            if ev["event"] == "error":
                raise Failed(ev["detail"])
            yield ev
            if ev["event"] == "done":
                return
    raise Failed(DROPPED)


def ask(client: httpx.Client, a: argparse.Namespace, include_context: bool) -> dict[str, Any]:
    """The support stream's answer; how far it has got goes to stderr."""
    body = {
        "claim": a.claim,
        "edition": a.edition,
        "limit": a.limit,
        "include_context": include_context,
    }
    tty, judged, to_judge = sys.stderr.isatty(), 0, 0
    try:
        for ev in events(client, "/v1/claims/support/stream", body):
            if ev["event"] == "claim":
                say(f"typed: {ev['typed_claim']['claim']}")
            elif ev["event"] == "provisional":
                to_judge = ev["to_judge"]
                say(
                    f"{ev['retrieved']} retrieved, {ev['dropped']} dropped by the gate,"
                    f" {to_judge} to judge"
                )
            elif ev["event"] == "verdict":
                judged += 1
                if tty:
                    print(f"\rverdicts {judged}/{to_judge}", end="", file=sys.stderr, flush=True)
                elif judged % 10 == 0 or judged == to_judge:
                    say(f"verdicts {judged}/{to_judge}")
    finally:
        if tty and judged:
            say("")  # ends the line the count was rewritten on
    answer: dict[str, Any] = ev["response"]  # events ends on `done` or raises
    return answer


def sentences(item: dict[str, Any]) -> list[str]:
    """The evidence, one sentence each when the passage's lines came with it."""
    if item["context"] and item["evidence_lines"]:
        return [item["context"][n - item["lines"][0]] for n in item["evidence_lines"]]
    return [item["evidence"]] if item["evidence"] else []


def item_lines(item: dict[str, Any]) -> list[str]:
    p = item["paper"]
    tags = joined(p["design"], item["evidence_kind"], item["strength"], sep=", ")
    head = joined(
        "-",
        p["id"],
        p["year"] and f"({p['year']})",
        tags and f"[{tags}]",
        p["title"],
        item["flagged"] and "[flagged]",
        p["is_retracted"] and "[RETRACTED]",
    )
    return [
        head,
        *(f"    > {s}" for s in sentences(item)),
        *([f"    Near miss: {item['reason']}"] if item["reason"] else []),
    ]


def foot(answer: dict[str, Any]) -> list[str]:
    """The cost and timing line, and the gate notice when it applies, worded as on the page."""
    c, t, cost, g = answer["counts"], answer["timing_ms"], answer["cost"], answer["gate"]
    line = (
        f"this ask {usd(cost['usd'])} · {usd(cost['usd_if_uncached'])} with nothing cached"
        f" · {t['total'] / 1000:.1f} s · {c['retrieved']} retrieved, {c['dropped']} dropped,"
        f" {c['neutral']} neutral, {c['refused']} refused"
        f" · judged by {answer['model_version']}"
    )
    if not (g and g["validated"] is False and g["dropped"] > 0):
        return [line]
    notice = (
        f"{plural(g['dropped'], 'passage was', 'passages were')} dropped by the Jev gate at"
        f" {g['threshold']}. That threshold has not been hand-checked yet."
    )
    return [line, notice]


def answer_text(answer: dict[str, Any]) -> str:
    out = []
    for key, label in LISTS.items():
        items, total = answer[key], answer["counts"][key]
        if key == "provisional" and not items:
            continue  # as the page hides an empty Unjudged tab
        count = total if len(items) == total else f"{len(items)} of {total}"
        out += [f"{label} ({count})", *(x for i in items for x in item_lines(i)), ""]
    return "\n".join(out + foot(answer))


def support(a: argparse.Namespace, client: httpx.Client) -> None:
    # the passages cost nothing more and give each evidence sentence its own line
    answer = ask(client, a, include_context=a.context or not a.json)
    print(json.dumps(answer) if a.json else clean(answer_text(answer)))


def cut(s: str | None, n: int) -> str | None:
    return None if s is None else str(s)[:n]


def source(n: int, side: str, item: dict[str, Any]) -> dict[str, Any]:
    """One numbered source, cut to the lengths /claims/summarize accepts, as the page builds it."""
    p, authors = item["paper"], item["paper"]["authors"] or []
    first_author = (f"{authors[0]} et al." if len(authors) > 1 else authors[0]) if authors else None
    return {
        "n": n,
        "side": side,
        "text": cut(item["evidence"] or " ".join(item["context"] or []), 4000),
        "title": cut(p["title"], 1000),
        "authors": cut(first_author, 1000),
        "journal": cut(p["journal"], 300),
        "year": p["year"],
        "design": cut(p["design"], 300),
        "evidence_kind": cut(item["evidence_kind"], 300),
        "reason": cut(item["reason"], 1000) if side == "near_misses" else None,
        "retracted": p["is_retracted"] is True,
    }


def sources(answer: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(source, item) numbered as the page numbers them: each paper's first passage, at most 40,
    taken from each side in turn so that no side crowds out another, then numbered side by side;
    a source with no text keeps its number but is not sent."""
    first: dict[str, dict[str, Any]] = {side: {} for side in SIDES}  # in rank order
    for side in SIDES:
        for item in answer[side]:
            first[side].setdefault(item["paper"]["id"], item)  # each paper's first passage
    papers = {side: list(firsts.values()) for side, firsts in first.items()}
    take = dict.fromkeys(SIDES, 0)
    while sum(take.values()) < MAX_SOURCES and any(take[s] < len(papers[s]) for s in SIDES):
        for s in SIDES:
            if take[s] < len(papers[s]) and sum(take.values()) < MAX_SOURCES:
                take[s] += 1
    numbered = [(side, item) for side in SIDES for item in papers[side][: take[side]]]
    pairs = [(source(n, side, item), item) for n, (side, item) in enumerate(numbered, 1)]
    return [(s, item) for s, item in pairs if s["text"]]


def summarize(a: argparse.Namespace, client: httpx.Client) -> None:
    answer = ask(client, a, include_context=True)  # as the page: a passage stands in for evidence
    pairs = sources(answer)
    if not pairs:
        raise Failed("no passage supports, refutes or nearly meets the claim; nothing to summarize")
    body = {
        "claim": answer["claim"],
        "sources": [s for s, _ in pairs],
        "found": {side: answer["counts"][side] for side in SIDES},
    }
    wrote = False
    try:
        for ev in events(client, "/v1/claims/summarize", body):
            if ev["event"] == "label":
                print(clean(ev["label"]) + "\n", flush=True)
            elif ev["event"] == "delta" and ev["text"]:
                print(clean(ev["text"]), end="", flush=True)
                wrote = True
    finally:
        if wrote:
            print()  # ends the summary's line, also before a failure goes to stderr
    print()  # ev is now `done`: events ends there or raises
    for s, item in pairs:
        p = item["paper"]
        print(
            clean(
                joined(
                    f"[{s['n']}]",
                    p["id"],
                    p["year"] and f"({p['year']})",
                    p["title"],
                    p["is_retracted"] and "[RETRACTED]",
                )
            )
        )
    print(f"\nevidence {usd(answer['cost']['usd'])} · summary {usd(ev['cost_usd'])}")


def search(a: argparse.Namespace, client: httpx.Client) -> None:
    body = get(client, "/v1/search", q=a.query, edition=a.edition, limit=a.limit)
    if a.json:
        print(json.dumps(body))
        return
    for h in body["results"]:
        print(
            clean(
                joined(
                    f"{h['score']:.3f}",
                    h["passage_id"],
                    h["section"],
                    h["paper"]["title"],
                    sep="  ",
                )
            )
        )
        if h["text"]:
            print(clean(f"    {h['text'][0]}"))


def paper(a: argparse.Namespace, client: httpx.Client) -> None:
    body = get(client, f"/v1/papers/{quote(a.id, safe='')}", edition=a.edition)
    if a.json:
        print(json.dumps(body))
        return
    m = body["meta"]
    facts = joined(
        m["journal"],
        m["year"],
        m["design"],
        m["citations"] is not None and plural(m["citations"], "citation", "citations"),
        m["doi"] and f"doi:{m['doi']}",
        m["is_retracted"] and "RETRACTED",
        sep=" · ",
    )
    lines = [joined(m["id"], m["title"], sep="  "), facts, ""]
    lines += [f"{n:>5}  {line}" for n, line in enumerate(body["lines"], 1)]
    print(clean("\n".join(lines)))


def serve(a: argparse.Namespace, client: None) -> None:
    import uvicorn  # only here: every other command must start without loading the server

    uvicorn.run(  # the app is built, on the settings, as the server starts
        "doculib.web.app:create_app",
        factory=True,
        host=a.host,
        port=a.port,
        log_config=None,
        access_log=False,  # its line quotes the query string
    )


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="doculib",
        description="Passages in the tuberculosis literature that support or"
        " refute a claim, from a doculib server.",
    )
    ap.add_argument("--url", help=f"the server (default: $DOCULIB_URL, else {DEFAULT_URL})")
    sub = ap.add_subparsers(dest="command", required=True)
    edition: dict[str, Any] = {"choices": ("personal", "public"), "default": "personal"}
    as_json: dict[str, Any] = {"action": "store_true", "help": "print the API's answer as JSON"}

    def command(
        name: str, run: Callable[[argparse.Namespace, Any], None], text: str
    ) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(run=run)
        return p

    p = command("serve", serve, "Start the server.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8100)
    p = command("support", support, "The passages that support or refute a claim.")
    p.add_argument("claim")
    p.add_argument("--edition", **edition)
    p.add_argument("--limit", type=int, default=25, help="the most items per list (default 25)")
    p.add_argument("--json", **as_json)
    p.add_argument("--context", action="store_true", help="with --json: include each whole passage")
    p = command("summarize", summarize, "A cited summary of a claim's evidence.")
    p.add_argument("claim")
    p.add_argument("--edition", **edition)
    p.add_argument(
        "--limit",
        type=int,
        default=200,  # the page's: the same sources, one cached summary
        help="the most items per list (default 200, as the page asks)",
    )
    p = command("search", search, "Passages that match a query.")
    p.add_argument("query")
    p.add_argument("--edition", **edition)
    p.add_argument("--limit", type=int, default=20, help="the most hits (default 20)")
    p.add_argument("--json", **as_json)
    p = command("paper", paper, "A paper's details and its numbered lines.")
    p.add_argument("id", help="PMC... or PMID...")
    p.add_argument("--edition", **edition)
    p.add_argument("--json", **as_json)
    return ap


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> int:
    configure(get_settings().log_level)
    a = parser().parse_args(argv)
    url = a.url or os.environ.get("DOCULIB_URL") or DEFAULT_URL
    try:
        if a.command != "serve":
            client = client or httpx.Client(base_url=url, timeout=None)  # noqa: S113 - an answer streams as long as the judge takes
        a.run(a, client)
        sys.stdout.flush()  # here, so a closed pipe is caught below and not at shutdown
    except Failed as e:
        say(str(e))
        return 1
    except Unexpected:
        say(f"{url} did not answer as a doculib server does")
        return 1
    except (httpx.UnsupportedProtocol, httpx.InvalidURL):
        say(f'"{url}" is not a usable server address; it should look like {DEFAULT_URL}')
        return 2
    except httpx.ConnectError:
        say(f'no doculib server at {url}; start one with "doculib serve"')
        return 2
    except httpx.TransportError:
        say(DROPPED)
        return 1
    except BrokenPipeError:  # stdout closed early, as by `| head`: stop quietly
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
