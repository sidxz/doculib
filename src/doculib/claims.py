"""Step 1: the claim or question, typed by Claude, cached on its text."""

import json
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from doculib.config import DEFAULT_MODELS, EFFORT
from doculib.db import Db
from doculib.decisions import Key, get, put, record, sha
from doculib.llm import Call, cost, params, schema_of

CLAIM_SYSTEM = """\
You turn a claim or question about tuberculosis research into a typed claim for literature search and evidence adjudication.

The search uses the claim, entity names and their synonyms. The judge evaluates the claim against each passage, using organism, conditions and exclusions to determine whether the evidence is within scope.

Preserve the meaning of the input. The only information you may add is established entity synonyms. Do not infer unstated scientific facts, experimental requirements or answers.

**claim:** One sentence expressing the scientific assertion or question to be evaluated. A yes/no question becomes the assertion its "yes" answer would establish. An open-ended question remains a question seeking the original information.

Preserve the subject, scientific relationship, polarity, qualifiers, comparators, quantifiers, alternatives and assertion strength. Preserve the distinction between an effect occurring and an effect having been demonstrated. Keep positive experimental context in the claim, but remove evidence-scope exclusions, which belong only in exclusions. Do not remove scientific negation.

**is_question:** True when the original input is a question; otherwise false.

**entities:** The explicitly named scientific entities central to the claim, as named in the input, together with established alternative names used in the literature.

Include relevant gene symbols, protein names, locus tags, compound identifiers, code names and established abbreviations. In particular, include known locus tags and other stable identifiers where available, as these are valuable for retrieving literature that uses different naming conventions.

Gene names, encoded protein names and locus tags may be alternative identifiers for the same research target even when they are not grammatically interchangeable.

Do not include identifiers of related but distinct entities, such as paralogs, orthologs, other complex subunits or related compounds. Do not invent identifiers or alter their spelling.

Do not extract organisms, hosts, diseases, experimental settings, generic outcomes or relational phrases such as "inhibitor of X" as separate entities. Extract the named entity X instead. A specifically named assay or process may be an entity when it is itself the subject of the claim, rather than merely its experimental context.

**organism:** The species the assertion concerns, as explicitly named in the input. Preserve its original designation, including abbreviations. Return null if no species is explicitly named. Do not infer an organism from a disease, target name or synonym.

An organism serving as a host or experimental model belongs in conditions, not organism. An organism that is itself the subject of investigation may belong here. If multiple species are explicitly compared, preserve the comparison in the claim rather than selecting one arbitrarily.

**conditions:** Explicit positive experimental or contextual requirements that determine where, how or in what setting evidence must have been obtained.

These may include an assay, experimental model, growth state, medium, host, population, trial type or study setting.

Extract only requirements that apply independently of whether the scientific assertion is supported or contradicted. Keep the subject of the assertion, its defining properties, intervention, scientific relationship and outcomes in the claim; do not repeat them as conditions.

Preserve alternatives together in a single condition. Extract only conditions applicable to the entire assertion; branch-specific requirements and scientific comparisons remain in the claim.

Use concise wording faithful to the input. Do not infer additional experimental requirements or duplicate exclusions here.

**exclusions:** Explicit restrictions on the scope of eligible evidence, as stated in the input. Word each exclusion so that it can be evaluated against an individual evidence observation.

An evidence-scope exclusion must appear only in exclusions, not in the claim, entities or conditions. Remove the excluded context from those fields while retaining the remaining positive assertion and experimental context.

Preserve the logical scope of each exclusion. Do not turn an exclusion that applies to one alternative into a restriction on the entire assertion.

Negative scientific findings, absence of an effect, unsuccessful experiments and numerical thresholds are not evidence-scope exclusions merely because they express negation or a limit.

Return only the fields defined by the output schema. Use empty arrays for absent list-valued fields and null for an unspecified organism."""  # noqa: E501 - the prompt's text is part of its cache key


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


def claim_key(text: str, model: str = DEFAULT_MODELS["claim"]) -> Key:
    """The one place the claim-typing cache key is built: on the text, whitespace normalised."""
    return Key("claim", model, claim_prompt_sha(model), sha(" ".join(text.split())))


def parse_claim(
    db: Db, call: Call, text: str, model: str = DEFAULT_MODELS["claim"], fresh: bool = False
) -> Claim:
    """The typed claim, from the cache unless `fresh`, which asks again and stores the answer in
    place of the old one."""
    norm = " ".join(text.split())
    key = claim_key(norm, model)
    hit = None if fresh else get(db, key)
    if hit is not None and "refused" not in hit["response"]:  # an old stored refusal is a miss
        return Claim.model_validate(hit["response"]["claim"])
    t0 = time.perf_counter()
    out, info = call(params(model, CLAIM_SYSTEM, norm, schema_of(Claim)))
    latency, usd = time.perf_counter() - t0, cost(model, info)

    def keep(outcome: str, response: dict[str, Any] | None = None) -> None:
        record(db, [(key, info, usd, latency, outcome)])  # whatever its outcome, then the answer
        if response is not None:
            put(db, key, response, latency, usd, replace=fresh)

    if info["refusal"]:
        keep("refused")  # not cached: the next ask retries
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
