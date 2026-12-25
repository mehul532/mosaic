"""Versioned contracts shared by ingestion, agents, API, and evals."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from mosaic.domain.identifiers import normalize_cik, stable_id


class FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MutableModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceKind(str, Enum):
    text = "text"
    table = "table"
    fact = "fact"
    audio = "audio"
    news = "news"
    calculation = "calculation"


class ClaimType(str, Enum):
    numeric = "numeric"
    quote = "quote"
    factual = "factual"
    comparative = "comparative"
    forecast = "forecast"
    opinion = "opinion"
    synthesis = "synthesis"


class VerificationVerdict(str, Enum):
    supported = "supported"
    contradicted = "contradicted"
    insufficient_evidence = "insufficient_evidence"
    not_applicable = "not_applicable"


class ResearchLean(str, Enum):
    bull = "bull"
    neutral = "neutral"
    bear = "bear"


class SpecialistLens(str, Enum):
    fundamentals = "fundamentals"
    bull = "bull"
    bear = "bear"
    sentiment = "sentiment"


class RunStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    partial = "partial"
    failed = "failed"


class Company(FrozenModel):
    cik: str
    ticker: str = Field(min_length=1, max_length=12)
    name: str = Field(min_length=1)

    @field_validator("cik", mode="before")
    @classmethod
    def canonical_cik(cls, value: str | int) -> str:
        return normalize_cik(value)

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str) -> str:
        return value.strip().upper()


class SourceRef(FrozenModel):
    source_id: str
    source_url: HttpUrl | None = None
    retrieved_at: datetime
    content_sha256: str = Field(min_length=64, max_length=64)
    accession: str | None = None
    form: str | None = None
    filed_at: date | None = None
    parser_version: str | None = None


class EvidenceBase(FrozenModel):
    evidence_id: str
    kind: EvidenceKind
    company_cik: str
    source: SourceRef
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("company_cik", mode="before")
    @classmethod
    def canonical_cik(cls, value: str | int) -> str:
        return normalize_cik(value)


class TextEvidence(EvidenceBase):
    kind: Literal[EvidenceKind.text] = EvidenceKind.text
    text: str = Field(min_length=1)
    section_path: tuple[str, ...] = ()
    page: int | None = Field(default=None, ge=1)
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)


class TableEvidence(EvidenceBase):
    kind: Literal[EvidenceKind.table] = EvidenceKind.table
    title: str | None = None
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    section_path: tuple[str, ...] = ()
    page: int | None = Field(default=None, ge=1)


class FactEvidence(EvidenceBase):
    kind: Literal[EvidenceKind.fact] = EvidenceKind.fact
    taxonomy: str
    concept: str
    label: str | None = None
    value: Decimal
    unit: str
    period_start: date | None = None
    period_end: date
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    frame: str | None = None


class AudioEvidence(EvidenceBase):
    kind: Literal[EvidenceKind.audio] = EvidenceKind.audio
    transcript: str = Field(min_length=1)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    speaker: str | None = None
    model_revision: str | None = None


class NewsEvidence(EvidenceBase):
    kind: Literal[EvidenceKind.news] = EvidenceKind.news
    headline: str = Field(min_length=1)
    excerpt: str | None = None
    publisher: str
    published_at: datetime
    license_class: str = "metadata_only"


class CalculationInput(FrozenModel):
    name: str
    evidence_id: str
    value: Decimal
    unit: str


class CalculationEvidence(EvidenceBase):
    kind: Literal[EvidenceKind.calculation] = EvidenceKind.calculation
    metric: str
    formula: str
    inputs: tuple[CalculationInput, ...]
    value: Decimal
    unit: str
    rounding_policy: str


Evidence = Annotated[
    TextEvidence
    | TableEvidence
    | FactEvidence
    | AudioEvidence
    | NewsEvidence
    | CalculationEvidence,
    Field(discriminator="kind"),
]


class ResearchRequest(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    ticker: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9.-]{0,11}$")
    question: str = Field(min_length=8, max_length=2_000)
    as_of: datetime | None = None
    top_k: int = Field(default=8, ge=1, le=25)

    @field_validator("ticker")
    @classmethod
    def uppercase_ticker(cls, value: str) -> str:
        return value.upper()

    @field_validator("question")
    @classmethod
    def reject_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("question must not contain NUL characters")
        return value


class ResearchTask(FrozenModel):
    task_id: str
    lens: SpecialistLens
    question: str
    required_evidence_kinds: tuple[EvidenceKind, ...]


class RetrievalHit(FrozenModel):
    evidence_id: str
    fused_score: float = Field(ge=0)
    dense_score: float | None = None
    lexical_score: float | None = None
    reranker_score: float | None = None
    dense_rank: int | None = Field(default=None, ge=1)
    lexical_rank: int | None = Field(default=None, ge=1)
    fused_rank: int = Field(ge=1)


class ClaimDraft(FrozenModel):
    claim_id: str
    text: str = Field(min_length=1)
    claim_type: ClaimType
    evidence_ids: tuple[str, ...]
    numeric_value: Decimal | None = None
    unit: str | None = None
    period_end: date | None = None
    analysis_label: bool = False


class ClaimVerification(FrozenModel):
    claim_id: str
    revision: int = Field(ge=0)
    verdict: VerificationVerdict
    method: str
    score: float = Field(ge=0, le=1)
    evidence_ids: tuple[str, ...]
    rationale: str


class VerifiedClaim(FrozenModel):
    claim: ClaimDraft
    verification: ClaimVerification


class MemoSection(FrozenModel):
    title: str
    body: str
    claim_ids: tuple[str, ...] = ()
    insufficient_evidence: bool = False


class Prediction(FrozenModel):
    statement: str
    horizon: date
    measurement_rule: str
    evidence_ids: tuple[str, ...]


class RunMetrics(FrozenModel):
    groundedness: float = Field(ge=0, le=1)
    citation_coverage: float = Field(ge=0, le=1)
    revisions: int = Field(ge=0)
    latency_ms: int = Field(ge=0)
    provider_calls: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    estimated_cost_usd: Decimal = Field(ge=0)


class RunVersion(FrozenModel):
    graph: str
    prompts: str
    retrieval: str
    parser: str
    model_routes: str


class ResearchReport(FrozenModel):
    schema_version: Literal["1.0"] = "1.0"
    run_id: str
    status: RunStatus
    company: Company
    question: str
    data_snapshot_at: datetime
    lean: ResearchLean
    confidence: float = Field(ge=0, le=1)
    thesis: str
    sections: tuple[MemoSection, ...]
    claims: tuple[VerifiedClaim, ...]
    predictions: tuple[Prediction, ...] = ()
    warnings: tuple[str, ...] = ()
    metrics: RunMetrics
    versions: RunVersion
    disclaimer: str = "Informational research only; not investment advice."


class RunEvent(FrozenModel):
    sequence: int = Field(ge=0)
    run_id: str
    occurred_at: datetime
    node: str
    event: str
    detail: str | None = None


class HealthResponse(FrozenModel):
    status: Literal["ok"] = "ok"
    version: str


def make_claim_id(run_id: str, revision: int, text: str) -> str:
    return stable_id("clm", run_id, revision, text)
