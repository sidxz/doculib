"""The API's responses and stream events, each the keys the code puts in it, typed from the code
that fills them. A key that is there only sometimes (a re-read's, a cached answer's) is optional,
and every response is written without the optional keys it was not given (exclude_unset), so a
body keeps today's keys exactly (tests/fixtures/contract.json)."""

from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from doculib.claims import Claim
from doculib.config import Route
from doculib.review import Label
from doculib.web.answers import Edition

# --- papers ---


class Paper(BaseModel):
    id: str
    title: str
    journal: str
    year: int | None
    date: str | None
    doi: str | None
    pmid: int
    pmcid: str | None
    license_code: str | None
    has_fulltext: bool
    is_retracted: bool
    pub_types: list[str]
    source: str
    design: str | None
    design_source: Literal["pubmed", "jev"] | None
    citations: int | None


class Block(BaseModel):
    kind: str  # title, abstract, para, caption or table
    section: list[str]
    label: str
    first: int
    last: int


class PaperText(BaseModel):
    meta: Paper
    blocks: list[Block]
    lines: list[str]


class SearchHit(BaseModel):
    passage_id: str
    score: float
    section: str
    kind: str
    lines: list[int]  # [first, last]
    text: list[str]
    paper: Paper


class SearchTiming(BaseModel):
    search: int
    total: int


class SearchAnswer(BaseModel):
    query: str
    edition: Edition
    timing_ms: SearchTiming
    results: list[SearchHit]


# --- claims ---


class EvidencePaper(Paper):
    authors: list[str]


class RereadWas(BaseModel):
    """The first verdict's routing, before the whole paper was read."""

    bucket: str
    flagged: bool
    entity_match: str
    organism_match: str
    condition_match: str
    note: str | None


class Reread(BaseModel):
    was: RereadWas
    context_lines: list[int] | None
    context_text: list[str]


class EvidenceItem(BaseModel):
    passage_id: str
    evidence: str | None
    evidence_lines: list[int]
    lines: list[int]
    context: list[str] | None  # the passage's lines, when the request asked for them
    section: str
    kind: str
    bucket: str
    reason: str | None
    flagged: bool
    provisional: bool
    decided_by: str
    strength: str | None
    evidence_kind: str | None
    entity_match: str | None
    organism_match: str | None
    condition_match: str | None
    note: str | None
    weight: float
    reread: Reread | None
    paper: EvidencePaper


class SupportModels(BaseModel):
    claim: str
    judge: str
    summary: str


class Gate(BaseModel):
    threshold: float
    validated: bool
    dropped: int


class Counts(BaseModel):
    retrieved: int
    dropped: int
    jev_failed: int
    claude_failed: int
    refused: int
    supports: int
    refutes: int
    near_misses: int
    neutral: int
    provisional: int
    supports_retracted: int
    refutes_retracted: int
    reread: dict[str, int] | None = None  # only when the re-read ran: passages, papers, outcomes


class Timing(BaseModel):
    claim: int
    search: int
    jev: int
    judge: int
    reread: int | None = None  # only when the re-read ran
    total: int


class Served(BaseModel):
    usd: float
    calls: int


class StageCost(BaseModel):
    model: str | None
    usd: float
    usd_if_uncached: float
    calls: int
    cached: int
    cached_at: list[str] | None  # the oldest and newest cached answer
    served: dict[str, Served]  # by the model that served the calls


class ByStage(BaseModel):
    claim: StageCost
    jev: StageCost
    judge: StageCost
    reread: StageCost | None = None  # only when the re-read ran


class Cost(BaseModel):
    usd: float
    usd_if_uncached: float
    by_stage: ByStage


class SupportAnswer(BaseModel):
    id: str
    object: Literal["claim_evidence"]
    claim: str
    typed_claim: Claim
    edition: Edition
    model_version: str
    models: SupportModels
    gate: Gate | None
    counts: Counts
    supports: list[EvidenceItem]
    refutes: list[EvidenceItem]
    near_misses: list[EvidenceItem]
    neutral: list[EvidenceItem]
    provisional: list[EvidenceItem]
    timing_ms: Timing
    cost: Cost


class ReviewAnswer(BaseModel):
    verdict: Literal["Agree", "Caution", "Disagree"]
    answer: Label
    reason: str
    model: str
    searches: int
    cost_usd: float
    cached: bool
    created_at: str | None = None  # only when it came from the cache


# --- past runs ---


class PastRunEntry(BaseModel):
    id: str
    claim: str
    at: str  # when it was asked, UTC


class PastRuns(BaseModel):
    runs: list[PastRunEntry]  # newest first


class SummarySource(BaseModel):
    n: int
    side: str
    passage_id: str


class PastSummary(BaseModel):
    label: str | None
    text: str
    sources: list[SummarySource]
    model: str
    cost_usd: float
    cached: bool
    created_at: str | None = None  # only when it came from the cache
    latency_ms: int | None = None


class PastReview(ReviewAnswer):
    latency_ms: int | None = None


class PastRun(BaseModel):
    response: SupportAnswer  # each passage's lines read back as context, where its paper remains
    summary: PastSummary | None  # the last that came back
    review: PastReview | None


# --- PDFs ---


class Ranking(BaseModel):
    """Whether the added paper has what the ranking uses."""

    citations: bool
    design: bool


class PdfCheck(BaseModel):
    outcome: Literal["already_full_text", "abstract_only", "unknown_pmid", "new", "not_tb"]
    pmid: int
    id: str | None = None
    source: str | None = None
    removable: bool | None = None
    title: str | None = None


class PdfAdded(BaseModel):
    outcome: Literal[
        "added", "already_full_text", "unknown_pmid", "not_tb", "unreadable", "no_text", "mismatch"
    ]
    pmid: int
    id: str | None = None
    source: str | None = None
    removable: bool | None = None
    title: str | None = None
    reason: str | None = None  # unreadable: why
    first_lines: list[str] | None = None  # mismatch: what the PDF begins with
    was_abstract: bool | None = None
    lines: int | None = None
    passages: int | None = None
    ranking: Ranking | None = None


class PdfRemoved(BaseModel):
    outcome: Literal["removed"]
    pmid: int
    id: str
    now: Literal["abstract", "gone"]


class PdfLink(BaseModel):
    pmid: int
    url: str
    source: str


# --- the site ---


class Price(BaseModel):
    input: float
    output: float


class ModelChoice(BaseModel):
    id: str
    usd_per_million: Price


class Defaults(BaseModel):
    claim: str
    judge: str
    summary: str
    review: str
    jev_threshold: float | None


class ModelsAnswer(BaseModel):
    models: list[ModelChoice]
    steps: dict[str, list[str]]  # the models each step may use
    routes: dict[str, dict[str, list[str]]]  # route -> step -> the models that route serves
    defaults: Defaults


class FooterLink(BaseModel):
    label: str
    url: str


class Analytics(BaseModel):
    src: str
    website_id: str


class Me(BaseModel):
    signin: bool
    orcid: str | None
    name: str | None
    add_paper: bool
    footer_links: list[FooterLink]
    analytics: Analytics | None
    keys: dict[Route, str | None] | None
    agreed: bool


class AgreementIn(BaseModel):
    version: str


class Agreed(BaseModel):
    version: str


class BudgetIn(BaseModel):
    """A budget to keep; `usd` None removes it. `tz` is the browser's IANA time zone, in which
    the week starts Monday and the month on the 1st."""

    usd: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None
    reset: Literal["weekly", "monthly", "never"]
    tz: str

    @field_validator("tz")
    @classmethod
    def known_zone(cls, tz: str) -> str:
        try:
            ZoneInfo(tz)
        except (ValueError, OSError, ZoneInfoNotFoundError):  # OSError: a folder such as "America"
            raise ValueError(f"{tz!r} is not a time zone") from None
        return tz


class Budget(BaseModel):
    """The viewer's budget (usd and reset None when they set none) and what their keys paid for
    in its period: the week, the month (with no budget too) or all time."""

    usd: float | None
    reset: Literal["weekly", "monthly", "never"] | None
    spent: float
    period: Literal["week", "month", "all"]


class KeyIn(BaseModel):
    key: str


class KeyShown(BaseModel):
    route: Route
    shown: str


class KeyRemoved(BaseModel):
    route: Route
    removed: bool


class Health(BaseModel):
    status: Literal["ok"]


class ErrorDetail(BaseModel):
    """An error the API answers itself; a request that fails validation gets FastAPI's 422."""

    detail: str


# --- stream events: one JSON object a line ---


class StreamError(BaseModel):
    """Every stream's last line when it fails."""

    event: Literal["error"]
    status: int
    detail: str


class RunEvent(BaseModel):
    event: Literal["run"]
    id: str


class ClaimEvent(BaseModel):
    event: Literal["claim"]
    typed_claim: Claim


class ProvisionalEvent(BaseModel):
    event: Literal["provisional"]
    retrieved: int
    dropped: int
    to_judge: int
    items: list[EvidenceItem]


class ItemEvent(BaseModel):
    event: Literal["verdict", "reread"]
    bucket: str
    passage_id: str
    item: EvidenceItem


class RereadingEvent(BaseModel):
    event: Literal["rereading"]
    papers: int
    passages: int


class SupportDone(BaseModel):
    event: Literal["done"]
    response: SupportAnswer


SupportEvent = Annotated[
    RunEvent
    | ClaimEvent
    | ProvisionalEvent
    | ItemEvent
    | RereadingEvent
    | SupportDone
    | StreamError,
    Field(discriminator="event"),
]


class DeltaEvent(BaseModel):
    event: Literal["delta"]
    text: str


class LabelEvent(BaseModel):
    event: Literal["label"]
    label: str


class SummaryDone(BaseModel):
    event: Literal["done"]
    cost_usd: float
    cached: bool
    created_at: str | None = None  # only when it came from the cache
    model: str


SummaryEvent = Annotated[
    DeltaEvent | LabelEvent | SummaryDone | StreamError, Field(discriminator="event")
]


class StepEvent(BaseModel):
    event: Literal["step"]
    step: str


class AddDone(PdfAdded):
    event: Literal["done"]


AddPdfEvent = Annotated[StepEvent | AddDone | StreamError, Field(discriminator="event")]
EVENTS: dict[str, Any] = {
    "SupportEvent": SupportEvent,
    "SummaryEvent": SummaryEvent,
    "AddPdfEvent": AddPdfEvent,
}


def ndjson(union: str, also: dict[int | str, Any] | None = None) -> dict[str, Any]:
    """A stream route's decorator arguments: its body is NDJSON lines, each one of the union's
    events, and no JSON body is described; `also` adds other responses."""
    schema = {"$ref": f"#/components/schemas/{union}"}
    return {
        "response_class": StreamingResponse,
        "responses": {200: {"content": {"application/x-ndjson": {"schema": schema}}}}
        | (also or {}),
    }
