"""Step 1: the claim or question, typed by Claude, cached on its text."""

import json
import sqlite3
import time

from pydantic import BaseModel, ConfigDict, ValidationError

from doculib.config import CLAIM_MODEL, EFFORT
from doculib.decisions import Key, get, put, record, sha
from doculib.llm import Call, cost, params, schema_of

CLAIM_SYSTEM = """\
You turn a claim or a question about tuberculosis research into a typed claim. Use only what the
input says; the one thing you add is synonyms.

- claim: one declarative sentence. A yes/no question becomes the claim its "yes" answer would
  make. Keep every qualifier the input gives, except its exclusions, which go only in
  "exclusions" (so "other than caseum" does not appear in this sentence).
- is_question: true when the input is a question.
- entities: each gene, protein, compound or process the claim is about, as the input names it,
  with the synonyms the literature uses for that same thing (gene symbol, protein name, Rv
  number, code names of a compound). Never list a different thing as a synonym: a paralog,
  another subunit or a related compound is a different entity (DnaN is not DnaE1).
- organism: the organism the evidence is about, as stated, or null when none is stated. In a
  claim about treating people it is the pathogen studied, never the patients: "in humans" is a
  condition, not an organism.
- conditions: what the evidence must be (an assay, a model, a growth state, the people or
  setting it comes from), as stated. Never the claim's own assertion: "X contributes to durable
  cure" is what the evidence is weighed against, so it gives no condition about cure.
- exclusions: what the input rules out, as stated ("other than caseum" gives "caseum or a caseum
  surrogate")."""


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    synonyms: list[str]


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    is_question: bool
    entities: list[Entity]
    organism: str | None
    conditions: list[str]
    exclusions: list[str]


class ClaimError(Exception):
    pass


def claim_prompt_sha(model: str) -> str:
    return sha(CLAIM_SYSTEM + json.dumps(schema_of(Claim), sort_keys=True) + EFFORT[model])


def claim_sha(claim: Claim) -> str:
    return sha(claim.model_dump_json())


def claim_key(text: str, model: str = CLAIM_MODEL) -> Key:
    """The one place the claim-typing cache key is built: on the text, whitespace normalised."""
    return Key("claim", model, claim_prompt_sha(model), sha(" ".join(text.split())))


def parse_claim(con: sqlite3.Connection, call: Call, text: str, model: str = CLAIM_MODEL,
                fresh: bool = False) -> Claim:
    """The typed claim, from the cache unless `fresh`, which asks again and stores the answer in
    place of the old one."""
    norm = " ".join(text.split())
    key = claim_key(norm, model)
    if not fresh and (hit := get(con, key)) is not None:
        if "refused" in hit["response"]:
            raise ClaimError(f"refused ({hit['response']['refused']})")
        return Claim.model_validate(hit["response"]["claim"])
    t0 = time.perf_counter()
    out, info = call(params(model, CLAIM_SYSTEM, norm, schema_of(Claim)))
    latency, usd = time.perf_counter() - t0, cost(model, info)

    def keep(outcome: str, response: dict | None = None) -> None:
        with con:  # the call is recorded whatever its outcome, with its decision if any
            record(con, [(key, info, usd, latency, outcome)])
            if response is not None:
                put(con, key, response, latency, usd, replace=fresh)

    if info["refusal"]:
        keep("refused", {"refused": info["refusal"]})
        raise ClaimError(f"refused ({info['refusal']})")
    if out is None:
        keep("cut_off" if info["stop_reason"] == "max_tokens" else "error")
        raise ClaimError(f"no answer (stop_reason {info['stop_reason']})")
    try:
        claim = Claim.model_validate_json(out)
    except ValidationError as e:
        keep("malformed")
        raise ClaimError("malformed claim") from e
    keep("answer", {"text": norm, "claim": claim.model_dump(), "claim_sha": claim_sha(claim)})
    return claim


def search_query(claim: Claim) -> str:
    """The claim sentence, then each name or synonym it does not already contain."""
    terms = [claim.claim]
    for e in claim.entities:
        for s in (e.name, *e.synonyms):
            if s.lower() not in " ".join(terms).lower():
                terms.append(s)
    return " ".join(terms)
