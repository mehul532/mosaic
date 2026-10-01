"""Strict, auditable contracts for retrieval golden cases."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class QuestionType(str, Enum):
    single_fact = "single_fact"
    multi_hop = "multi_hop"
    structured_xbrl = "structured_xbrl"
    adversarial = "adversarial"


class ReviewerStatus(str, Enum):
    draft = "draft"
    source_verified = "source_verified"
    human_approved = "human_approved"
    rejected = "rejected"


class CitationRole(str, Enum):
    primary = "primary"
    supporting = "supporting"


class CitationReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    source_id: str
    accession: str | None = None
    form: str | None = None
    filed_at: date | None = None
    section_path: tuple[str, ...] = ()
    page: int | None = Field(default=None, ge=1)
    role: CitationRole = CitationRole.primary


class StructuredFactReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    taxonomy: str
    concept: str
    value: Decimal
    unit: str
    period_end: date
    fiscal_period: str | None = None


class RetrievalEvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    case_id: str
    snapshot_id: str
    ticker: str
    company_cik: str
    question: str = Field(min_length=8)
    question_type: QuestionType
    expected_answer: str = Field(min_length=1)
    gold_evidence_ids: tuple[str, ...] = Field(min_length=1)
    citations: tuple[CitationReference, ...] = Field(min_length=1)
    structured_fact: StructuredFactReference | None = None
    adversarial_tags: tuple[str, ...] = ()
    reviewer_status: ReviewerStatus
    reviewer_notes: str | None = None

    @model_validator(mode="after")
    def validate_case_shape(self) -> RetrievalEvalCase:
        if {citation.evidence_id for citation in self.citations} != set(self.gold_evidence_ids):
            raise ValueError("citation evidence ids must exactly match gold evidence ids")
        if (
            self.question_type == QuestionType.multi_hop
            and not 2 <= len(self.gold_evidence_ids) <= 3
        ):
            raise ValueError("multi-hop cases require two or three gold evidence ids")
        if self.question_type == QuestionType.structured_xbrl:
            if self.structured_fact is None:
                raise ValueError("structured XBRL cases require structured_fact")
            if self.structured_fact.evidence_id not in self.gold_evidence_ids:
                raise ValueError("structured fact must reference a gold evidence id")
        elif self.structured_fact is not None:
            raise ValueError("structured_fact is only valid for structured XBRL cases")
        if self.question_type == QuestionType.adversarial and not self.adversarial_tags:
            raise ValueError("adversarial cases require at least one adversarial tag")
        if self.question_type != QuestionType.adversarial and self.adversarial_tags:
            raise ValueError("adversarial tags are only valid for adversarial cases")
        return self
