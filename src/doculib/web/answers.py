"""The answer to a claim as the API gives it, and the requests that ask for one."""

import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from doculib.claims import search_query
from doculib.config import DROP
from doculib.folders import read_meta
from doculib.judge import Item, Judgement
from doculib.settings import Settings
from doculib.summary import ClaimModel, JudgeModel, SummaryRequest
from doculib.web.site import Site

Edition = Literal["personal", "public"]
LISTS = ("supports", "refutes", "near_misses", "neutral", "provisional")


class SupportRequest(BaseModel):
    claim: str = Field(min_length=3, max_length=590)
    edition: Edition = "personal"
    limit: int = Field(25, ge=1, le=200)
    include_context: bool = False
    claim_model: ClaimModel | None = None  # the server's setting when absent
    judge_model: JudgeModel | None = None
    fresh: bool = False  # skip the cache: ask every step again, store the answers in its place
    reread_flagged: bool = False  # experimental: judge each flagged passage again, whole paper
    # Jev drops a passage it finds less relevant than this; None is the server's, 0 drops nothing
    jev_threshold: float | None = Field(None, ge=0, le=1)

    def models(self, s: Settings) -> dict[str, Any]:
        """judge's keyword arguments for the models this request chose, the re-read, and Jev's
        drop: the server's, at this request's threshold when it chose one."""
        drop = (
            DROP if self.jev_threshold is None or DROP is None else (self.jev_threshold, *DROP[1:])
        )
        return {
            "claim_model": self.claim_model or s.claim_model,
            "model": self.judge_model or s.judge_model,
            "reread": self.reread_flagged,
            "drop": drop,
        }

    def as_run(self, s: Settings) -> dict[str, Any]:
        """The request as its run's record keeps it, the server's models filled in."""
        m = self.models(s)
        return self.model_dump() | {"claim_model": m["claim_model"], "judge_model": m["model"]}


def pinned_support(req: SupportRequest, site: Site) -> SupportRequest:
    """`req`, or with Settings off a copy that leaves every choice the panel makes to the server:
    its models and Jev's threshold, the cache always used, the re-read on."""
    if site.settings:
        return req
    return req.model_copy(
        update={
            "claim_model": None,
            "judge_model": None,
            "fresh": False,
            "reread_flagged": True,
            "jev_threshold": None,
        }
    )


def pinned_summary(req: SummaryRequest, site: Site) -> SummaryRequest:
    """As pinned_support, for a summary: the server's model and effort, the cache always used."""
    if site.settings:
        return req
    return req.model_copy(update={"model": None, "effort": None, "fresh": False})


def evidence(item: Item, include_context: bool, root: Path) -> dict[str, Any]:
    """One item as the API shows it; what Claude did not decide comes from Jev's answers."""
    v, jev = item.verdict or {}, item.jev or {}
    return {
        "passage_id": item.passage_id,
        "evidence": " ".join(item.evidence_text) or None,
        "evidence_lines": item.evidence,
        "lines": item.lines,
        "context": item.text if include_context else None,
        "section": item.section,
        "kind": item.kind,
        "bucket": item.bucket,
        "reason": item.reason,
        "flagged": item.flagged,
        "provisional": item.provisional,
        "decided_by": item.decided_by,
        "strength": v.get("strength"),
        "evidence_kind": v.get("evidence_kind", jev.get("evidence_kind")),
        "entity_match": v.get("entity_match", jev.get("same_entity")),
        "organism_match": v.get("organism_match", jev.get("same_organism")),
        "condition_match": v.get("condition_match", jev.get("meets_conditions")),
        "note": v.get("note"),
        "weight": item.weight,
        "reread": item.reread,
        "paper": item.paper | {"authors": read_meta(item.paper["id"], root)["authors"]},
    }


def support_body(
    j: Judgement, req: SupportRequest, root: Path, s: Settings, run_id: str | None = None
) -> dict[str, Any]:
    """The answer to POST /claims/support: each list cut to the limit, the counts before the cut;
    its id is the run's."""
    return {
        "id": run_id or str(uuid.uuid4()),
        "object": "claim_evidence",
        "claim": req.claim,
        "typed_claim": j.claim.model_dump(),
        "edition": req.edition,
        "model_version": j.model,
        "models": {
            "claim": req.models(s)["claim_model"],
            "judge": j.model,
            "summary": s.summary_model,
        },
        "gate": j.gate,
        "counts": {"retrieved": j.counts["candidates"]}
        | {k: v for k, v in j.counts.items() if k != "candidates"},
        **{
            k: [evidence(i, req.include_context, root) for i in getattr(j, k)[: req.limit]]
            for k in LISTS
        },
        "timing_ms": j.timing_ms,
        "cost": j.cost,
    }


def kept(j: Judgement, body: dict[str, Any]) -> dict[str, Any]:
    """What a finished run's record keeps: the answer without passage text (its id finds it)."""
    return {
        "typed_claim": body["typed_claim"],
        "query": search_query(j.claim),
        "retrieved": j.retrieved,
        "response": body | {k: [e | {"context": None} for e in body[k]] for k in LISTS},
    }
