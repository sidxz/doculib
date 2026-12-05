"""Step 1: the claim or question, typed by Claude, cached on its text."""

import json
import sqlite3
import time

from pydantic import BaseModel, ConfigDict, ValidationError

from doculib.config import CLAIM_MODEL, EFFORT
from doculib.decisions import Key, get, put, record, sha
from doculib.llm import Call, cost, params, schema_of

CLAIM_SYSTEM = """\
You turn a claim or a question about tuberculosis research into a typed claim. A literature
search and a judge use it: the search looks for the claim and its synonyms, and the judge reads
each passage found against every field. Use only what the input says; the one thing you add is
synonyms.

- claim: one declarative sentence, the assertion each passage is judged for or against. A yes/no
  question becomes the claim its "yes" answer would make; any other question becomes a sentence
  stating what it asks, without filling in the answer. Keep the input's polarity, qualifiers,
  comparators and strength (contributes to, is associated with, causes), but leave its
  exclusions to "exclusions": this sentence goes into the search, where an excluded term would
  bring in the passages the input rules out.
- is_question: true when the input is a question.
- entities: each gene, protein, compound, regimen, test or process the claim is about, as the
  input names it, with the other names the literature uses for that same thing (gene symbol,
  protein name, locus tag, a compound's code names). The synonyms go into the search too, so a
  name for anything else (a paralog, another subunit of the same complex, a related compound)
  would bring in passages about a different entity: leave it out.
- organism: the species the claim is about, as the input names it (an abbreviation counts), or
  null when it names none; a disease name alone names no species. The judge sets aside data from
  any other species as a near miss, and checks no organism when this is null. The people,
  animals or cells evidence is gathered in are hosts, not the organism: a host the input names
  goes in conditions.
- conditions: what evidence must come from to count, as the input states it, each something a
  passage can be checked against before its result is known: an assay, a model, a growth state,
  a host, a population or setting. Keep alternatives the input gives together in one condition.
  The judge sets aside a passage that fails a condition as a near miss, so an outcome the claim
  asserts is never a condition: written as one, it would set aside the very passages that test
  it, those that refute it included.
- exclusions: what the input rules out, as stated, worded so a passage can be checked against
  it."""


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
