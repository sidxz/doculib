"""Step 3: Jev's typed questions on every candidate. Its only binding power is the drop."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Literal, cast

import httpx

from doculib.claims import Claim, Entity, claim_sha
from doculib.config import JEV_MODEL, JEV_URL, JEV_WORKERS, NEIGHBOUR
from doculib.db import Db
from doculib.decisions import Key, get, put_many, record, sha
from doculib.llm import KeyRefused, key_failed
from doculib.retrieve import Candidate

YNS = {
    "yes": "The passage says it does.",
    "no": "The passage says it does not, or is about a different one.",
    "not_stated": "The passage does not say.",
}
QUESTIONS = {
    "relevant": {
        "type": "noul",
        "instructions": "Does the passage bear on the CLAIM? " + NEIGHBOUR,
        "criteria": {
            "true": "It holds a finding a reader would file as supporting the claim, refuting it,"
            " or as a near miss (a near neighbour of the claim's entity, or the claim's"
            " entity under another organism or condition).",
            "false": "It only mentions the claim's subject in passing, or its finding is about an"
            " entity that is not the claim's and not a near neighbour.",
        },
    },
    "stance": {
        "type": "choice",
        "instructions": "What stance does the passage take on the CLAIM's assertion?",
        "criteria": {
            "supports": "It gives evidence that the assertion is true.",
            "refutes": "It gives evidence that the assertion is false.",
            "neutral": "It gives evidence on neither side.",
        },
    },
    "same_entity": {
        "type": "choice",
        "instructions": "Is the passage's finding about the CLAIM's gene, protein or compound,"
        " or one of its listed synonyms?",
        "criteria": YNS,
    },
    "same_organism": {
        "type": "choice",
        "instructions": "Is the passage's evidence from the CLAIM's organism? If the claim states"
        " no organism, answer not_stated.",
        "criteria": YNS,
    },
    "meets_conditions": {
        "type": "choice",
        "instructions": "Does the passage's evidence meet the CLAIM's conditions and fall under"
        " none of its exclusions?",
        "criteria": YNS,
    },
    "evidence_kind": {
        "type": "choice",
        "instructions": "What kind of evidence is the passage?",
        "criteria": {
            "own_data": "Results of this paper's own experiments.",
            "cites_other_work": "A result attributed to another paper.",
            "review_statement": "A general statement of the kind a review makes.",
            "background": "Background or methods, not a result.",
        },
    },
}
CLAIM_LAYOUT = (
    "CLAIM: {claim}\nENTITIES: {entities}\nORGANISM: {organism}\n"
    "CONDITIONS: {conditions}\nEXCLUSIONS: {exclusions}"
)
PASSAGE_HEADER = "PASSAGE ({title}, {year}; section: {section}):"
STATE_LAYOUT = CLAIM_LAYOUT + "\n\n" + PASSAGE_HEADER + "\n{text}"
JEV_PROMPT_SHA = sha(json.dumps(QUESTIONS, sort_keys=True) + STATE_LAYOUT + JEV_MODEL)


Stance = Literal["supports", "refutes", "neutral"]


@dataclass(frozen=True)
class JevDecision:
    relevant: float
    stance: Stance
    stance_p: dict[str, float]
    same_entity: str
    same_organism: str
    meets_conditions: str
    evidence_kind: str
    served_model: str


class DecisionError(Exception):
    pass


def jev_key(claim_sha_: str, cand: Candidate) -> Key:
    """The one place a Jev cache key is built; the experiment reads the same rows."""
    return Key("jev", JEV_MODEL, JEV_PROMPT_SHA, claim_sha_, cand.passage_id, cand.sha)


def claim_block(claim: Claim) -> str:
    def entity(e: Entity) -> str:
        return f"{e.name} (synonyms: {', '.join(e.synonyms)})" if e.synonyms else e.name

    return CLAIM_LAYOUT.format(
        claim=claim.claim,
        entities="; ".join(map(entity, claim.entities)) or "none",
        organism=claim.organism or "not stated",
        conditions="; ".join(claim.conditions) or "none",
        exclusions="; ".join(claim.exclusions) or "none",
    )


def passage_header(cand: Candidate) -> str:
    return PASSAGE_HEADER.format(
        title=cand.paper["title"] or "untitled",
        year=cand.paper["year"] or "n.d.",
        section=cand.section or "none",
    )


def state_text(claim: Claim, cand: Candidate) -> str:
    return f"{claim_block(claim)}\n\n{passage_header(cand)}\n" + "\n".join(cand.lines)


def post_json(
    http: httpx.Client, url: str, body: dict[str, Any], headers: dict[str, Any], tries: int = 3
) -> dict[str, Any]:
    """POST with retries on 429, 5xx and transport errors; a reply without answers is an error."""
    for i in range(tries):
        last = i == tries - 1
        try:
            r = http.post(url, json=body, headers=headers)
        except httpx.TransportError:
            if last:
                raise
            time.sleep(2**i)
            continue
        if (r.status_code == 429 or r.status_code >= 500) and not last:
            time.sleep(2**i)
            continue
        r.raise_for_status()
        try:
            data = r.json()
        except ValueError as e:
            raise DecisionError("reply is not JSON") from e
        if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
            raise DecisionError("reply has no answers")
        return data
    raise AssertionError("unreachable")


def normalize(raw: dict[str, Any]) -> JevDecision:
    a = raw["answers"]
    rel = a.get("relevant") or {}
    if rel.get("type") != "noul" or not isinstance(rel.get("noul"), int | float):
        raise DecisionError("relevant was refused or missing")

    def choice(q: str, refused: str = "not_stated") -> str:
        ans = a.get(q) or {"type": "refusal"}
        if ans.get("type") != "choice":
            return refused  # a refused choice keeps the passage; only `relevant` can drop it
        if ans.get("choice") not in QUESTIONS[q]["criteria"]:
            raise DecisionError(f"{q}: undeclared option {ans.get('choice')!r}")
        return str(ans["choice"])

    stance_p = (a.get("stance") or {}).get("probabilities") or {}
    return JevDecision(
        float(rel["noul"]),
        cast(Stance, choice("stance", "neutral")),  # one of its criteria, which are Stance's
        {k: float(v) for k, v in stance_p.items()},
        choice("same_entity"),
        choice("same_organism"),
        choice("meets_conditions"),
        choice("evidence_kind", "background"),
        raw.get("model") or "",
    )


def jev_all(
    db: Db,
    http: httpx.Client,
    claim: Claim,
    cands: list[Candidate],
    *,
    key: str | None,
    workers: int = JEV_WORKERS,
    tries: int = 3,
    fresh: bool = False,
    payer: str | None = None,
) -> dict[str, JevDecision | None]:
    """Jev's decision per passage id; None where Jev failed, which keeps the passage, unless the
    key failed: KeyRefused, once what was paid for is kept. `fresh` asks again and stores each
    answer in place of the old one. With no `key` nothing is asked: the cache is read, and every
    other passage is None. Each call is recorded as paid by `payer`, whose key it is."""
    cs = claim_sha(claim)
    keys = {c.passage_id: jev_key(cs, c) for c in cands}
    out: dict[str, JevDecision | None] = {}
    todo = []
    for c in cands:
        hit = None if fresh else get(db, keys[c.passage_id])
        if hit is None:
            todo.append(c)
        else:
            out[c.passage_id] = normalize(hit["response"])
    if todo and key is None:
        out |= dict.fromkeys(c.passage_id for c in todo)
    elif todo:
        headers = {"Authorization": f"Bearer {key}"}
        refused: list[int] = []  # the status of each call whose key failed

        def one(
            c: Candidate,
        ) -> tuple[Candidate, JevDecision | None, dict[str, Any] | None, float | None]:
            t0 = time.perf_counter()
            try:
                body = {"model": JEV_MODEL, "state": state_text(claim, c), "questions": QUESTIONS}
                raw = post_json(http, JEV_URL, body, headers, tries)
            except Exception as e:  # noqa: BLE001 - fail open: keep the passage, whatever broke;
                # but a failed key stops the ask; Jev is OpenRouter, whose 403 is moderation
                status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else 0
                if key_failed("openrouter", status):
                    refused.append(status)
                return c, None, None, None  # no reply, so no usage to record
            latency = time.perf_counter() - t0
            try:
                return c, normalize(raw), raw, latency
            except Exception:  # noqa: BLE001 - and never let one bad reply discard the others
                return c, None, raw, latency

        with ThreadPoolExecutor(workers) as pool:
            done = list(pool.map(one, todo))
        rows: list[tuple[Key, dict[str, Any], float | None, float | None]] = []
        calls: list[tuple[Key, dict[str, Any] | None, float | None, float | None, str]] = []
        for c, d, raw, latency in done:
            out[c.passage_id] = d
            if raw is None:
                continue  # no reply, so no usage to record
            usage = raw.get("usage") or {}
            calls.append(
                (
                    keys[c.passage_id],
                    usage | {"served_by": raw.get("model"), "payer": payer},
                    usage.get("cost"),
                    latency,
                    "malformed" if d is None else "answer",
                )
            )
            if d is not None:
                rows.append((keys[c.passage_id], raw, latency, usage.get("cost")))
        record(db, calls)  # first: a decision is never kept without the call that paid for it
        put_many(db, rows, replace=fresh)
        if refused:
            raise KeyRefused("openrouter", refused[0])  # Jev runs on the OpenRouter key
    return {c.passage_id: out[c.passage_id] for c in cands}
