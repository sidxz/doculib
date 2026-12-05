"""The doculib command line: a thin client of the HTTP API, and `doculib serve` to start it."""

import argparse
import json
import os
import sys
from collections.abc import Iterator
from urllib.parse import quote

import httpx

DEFAULT_URL = "http://127.0.0.1:8100"
DROPPED = "the connection dropped before the answer was complete"
LISTS = {"supports": "Supporting", "refutes": "Refuting", "near_misses": "Near misses",
         "provisional": "Unjudged"}
SIDES = ("supports", "refutes", "near_misses")  # the summary's sources, in the page's order
MAX_SOURCES = 40


class Failed(Exception):
    """A reason the command could not answer; it goes to stderr and the exit code is 1."""


def joined(*parts: object, sep: str = " ") -> str:
    return sep.join(str(x) for x in parts if x)


def plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def usd(x: float) -> str:
    return f"${x:.4f}"


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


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


def get(client: httpx.Client, path: str, **params) -> dict:
    r = client.get(path, params=params)
    if r.status_code != 200:
        raise Failed(detail(r))
    return r.json()


def events(client: httpx.Client, path: str, body: dict) -> Iterator[dict]:
    """The NDJSON events of POST path, up to `done`; an `error` event or a cut stream is Failed."""
    with client.stream("POST", path, json=body) as r:
        if r.status_code != 200:
            r.read()
            raise Failed(detail(r))
        for line in r.iter_lines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                raise Failed(DROPPED) from None  # a line cut short
            if ev["event"] == "error":
                raise Failed(ev["detail"])
            yield ev
            if ev["event"] == "done":
                return
    raise Failed(DROPPED)


def ask(client: httpx.Client, a: argparse.Namespace, include_context: bool) -> dict:
    """The support stream's answer; how far it has got goes to stderr."""
    body = {"claim": a.claim, "edition": a.edition, "limit": a.limit,
            "include_context": include_context}
    tty, judged, to_judge = sys.stderr.isatty(), 0, 0
    try:
        for ev in events(client, "/claims/support/stream", body):
            if ev["event"] == "claim":
                say(f"typed: {ev['typed_claim']['claim']}")
            elif ev["event"] == "provisional":
                to_judge = ev["to_judge"]
                say(f"{ev['retrieved']} retrieved, {ev['dropped']} dropped by the gate,"
                    f" {to_judge} to judge")
            elif ev["event"] == "verdict":
                judged += 1
                if tty:
                    print(f"\rverdicts {judged}/{to_judge}", end="", file=sys.stderr, flush=True)
                elif judged % 10 == 0 or judged == to_judge:
                    say(f"verdicts {judged}/{to_judge}")
    finally:
        if tty and judged:
            say("")  # ends the line the count was rewritten on
    return ev["response"]  # events ends on `done` or raises


def sentences(item: dict) -> list[str]:
    """The evidence, one sentence each when the passage's lines came with it."""
    if item["context"] and item["evidence_lines"]:
        return [item["context"][n - item["lines"][0]] for n in item["evidence_lines"]]
    return [item["evidence"]] if item["evidence"] else []


def item_lines(item: dict) -> list[str]:
    p = item["paper"]
    tags = joined(p["design"], item["evidence_kind"], item["strength"], sep=", ")
    head = joined("-", p["id"], p["year"] and f"({p['year']})", tags and f"[{tags}]", p["title"],
                  item["flagged"] and "[flagged]", p["is_retracted"] and "[RETRACTED]")
    return [head, *(f"    > {s}" for s in sentences(item)),
            *([f"    Near miss: {item['reason']}"] if item["reason"] else [])]


def foot(answer: dict) -> list[str]:
    """The cost and timing line, and the gate notice when it applies, worded as on the page."""
    c, t, cost, g = answer["counts"], answer["timing_ms"], answer["cost"], answer["gate"]
    line = (f"this ask {usd(cost['usd'])} · {usd(cost['usd_if_uncached'])} with nothing cached"
            f" · {t['total'] / 1000:.1f} s · {c['retrieved']} retrieved, {c['dropped']} dropped,"
            f" {c['neutral']} neutral, {c['refused']} refused")
    if not (g and g["validated"] is False and g["dropped"] > 0):
        return [line]
    notice = (f"{plural(g['dropped'], 'passage was', 'passages were')} dropped by the Jev gate at"
              f" {g['threshold']}. That threshold has not been hand-checked yet.")
    return [line, notice]


def support(a: argparse.Namespace, client: httpx.Client) -> None:
    answer = ask(client, a, a.context)
    if a.json:
        print(json.dumps(answer))
        return
    out = []
    for key, label in LISTS.items():
        items, total = answer[key], answer["counts"][key]
        if key == "provisional" and not items:
            continue  # as the page hides an empty Unjudged tab
        count = total if len(items) == total else f"{len(items)} of {total}"
        out += [f"{label} ({count})", *(x for i in items for x in item_lines(i)), ""]
    print("\n".join(out + foot(answer)))


def cut(s: str | None, n: int) -> str | None:
    return None if s is None else str(s)[:n]


def source(n: int, side: str, item: dict) -> dict:
    """One numbered source, cut to the lengths /claims/summarize accepts, as the page builds it."""
    p, authors = item["paper"], item["paper"]["authors"] or []
    first_author = (f"{authors[0]} et al." if len(authors) > 1 else authors[0]) if authors else None
    return {"n": n, "side": side,
            "text": cut(item["evidence"] or " ".join(item["context"] or []), 4000),
            "title": cut(p["title"], 1000), "authors": cut(first_author, 1000),
            "journal": cut(p["journal"], 300), "year": p["year"],
            "design": cut(p["design"], 300), "evidence_kind": cut(item["evidence_kind"], 300),
            "reason": cut(item["reason"], 1000) if side == "near_misses" else None,
            "retracted": p["is_retracted"] is True}


def sources(answer: dict) -> list[tuple[dict, dict]]:
    """(source, item) numbered as the page numbers them: each paper's first passage, side by
    side, at most 40; a source with no text keeps its number but is not sent."""
    numbered = []
    for side in SIDES:
        seen = set()
        for item in answer[side]:
            if len(numbered) == MAX_SOURCES:
                break
            if item["paper"]["id"] not in seen:
                seen.add(item["paper"]["id"])
                numbered.append((side, item))
    pairs = [(source(n, side, item), item) for n, (side, item) in enumerate(numbered, 1)]
    return [(s, item) for s, item in pairs if s["text"]]


def summarize(a: argparse.Namespace, client: httpx.Client) -> None:
    answer = ask(client, a, include_context=True)  # as the page: a passage stands in for evidence
    pairs = sources(answer)
    if not pairs:
        raise Failed("no passage supports, refutes or nearly meets the claim; nothing to summarize")
    body = {"claim": answer["claim"], "sources": [s for s, _ in pairs]}
    for ev in events(client, "/claims/summarize", body):
        if ev["event"] == "delta":
            print(ev["text"], end="", flush=True)
    print("\n")  # ev is now `done`: events ends there or raises
    for s, item in pairs:
        p = item["paper"]
        print(joined(f"[{s['n']}]", p["id"], p["year"] and f"({p['year']})", p["title"],
                     p["is_retracted"] and "[RETRACTED]"))
    print(f"\nevidence {usd(answer['cost']['usd'])} · summary {usd(ev['cost_usd'])}")


def search(a: argparse.Namespace, client: httpx.Client) -> None:
    body = get(client, "/search", q=a.query, edition=a.edition, limit=a.limit)
    if a.json:
        print(json.dumps(body))
        return
    for h in body["results"]:
        print(joined(f"{h['score']:.3f}", h["passage_id"], h["section"], h["paper"]["title"],
                     sep="  "))
        if h["text"]:
            print(f"    {h['text'][0]}")


def paper(a: argparse.Namespace, client: httpx.Client) -> None:
    body = get(client, f"/papers/{quote(a.id, safe='')}", edition=a.edition)
    if a.json:
        print(json.dumps(body))
        return
    m = body["meta"]
    print(joined(m["id"], m["title"], sep="  "))
    print(joined(m["journal"], m["year"], m["design"],
                 m["citations"] is not None and plural(m["citations"], "citation", "citations"),
                 m["doi"] and f"doi:{m['doi']}", m["is_retracted"] and "RETRACTED", sep=" · "))
    print()
    for n, line in enumerate(body["lines"], 1):
        print(f"{n:>5}  {line}")


def serve(a: argparse.Namespace, client: httpx.Client) -> None:
    import uvicorn  # only here: every other command must start without loading the server

    uvicorn.run("doculib.api:app", host=a.host, port=a.port)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="doculib", description="Passages in the tuberculosis literature that support or"
        " refute a claim, from a doculib server.")
    ap.add_argument("--url", help=f"the server (default: $DOCULIB_URL, else {DEFAULT_URL})")
    sub = ap.add_subparsers(dest="command", required=True)
    edition = {"choices": ("personal", "public"), "default": "personal"}
    as_json = {"action": "store_true", "help": "print the API's answer as JSON"}

    def command(name: str, run, text: str) -> argparse.ArgumentParser:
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
    p.add_argument("--context", action="store_true", help="return each whole passage too")
    p = command("summarize", summarize, "A cited summary of a claim's evidence.")
    p.add_argument("claim")
    p.add_argument("--edition", **edition)
    p.add_argument("--limit", type=int, default=25, help="the most items per list (default 25)")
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
    a = parser().parse_args(argv)
    url = a.url or os.environ.get("DOCULIB_URL") or DEFAULT_URL
    try:
        a.run(a, client or httpx.Client(base_url=url, timeout=None))
    except Failed as e:
        say(str(e))
        return 1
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
