"""Measure how often the claim checker approves a false sentence or rejects a true one."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from mosaic.domain.models import (
    ClaimDraft,
    ClaimType,
    Company,
    Evidence,
    FactEvidence,
    SourceRef,
    TextEvidence,
    VerificationVerdict,
)
from mosaic.storage.memory import InMemoryEvidenceStore
from mosaic.verification.claims import ClaimVerifier


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FactRecord(_Contract):
    label: str | None
    concept: str
    value: Decimal
    unit: str
    period_start: date | None
    period_end: date
    fiscal_year: int
    fiscal_period: str
    filed_at: date


class LabelledClaim(_Contract):
    claim_type: ClaimType
    evidence: str
    true: bool
    kind: str
    text: str


class ClaimManifest(_Contract):
    schema_version: Literal["1.0"]
    note: str
    company: Company
    evidence: dict[str, FactRecord | str]
    claims: tuple[LabelledClaim, ...]


class ClaimOutcome(LabelledClaim):
    verdict: VerificationVerdict
    rationale: str

    @property
    def approved(self) -> bool:
        return self.verdict == VerificationVerdict.supported


class ClaimRates(_Contract):
    false_claims: int = Field(ge=0)
    false_claims_approved: int = Field(ge=0)
    true_claims: int = Field(ge=0)
    true_claims_rejected: int = Field(ge=0)


class ClaimEvalReport(_Contract):
    overall: ClaimRates
    by_claim_type: dict[str, ClaimRates]
    mistakes: tuple[ClaimOutcome, ...]


def load_claim_manifest(path: Path) -> ClaimManifest:
    return ClaimManifest.model_validate_json(path.read_text(encoding="utf-8"))


def run_claim_eval(manifest: ClaimManifest) -> ClaimEvalReport:
    company = manifest.company
    records = {key: _record(key, value, company) for key, value in manifest.evidence.items()}
    verifier = ClaimVerifier(InMemoryEvidenceStore(records.values()))
    outcomes = []
    for index, case in enumerate(manifest.claims):
        record = records[case.evidence]
        fact = record if isinstance(record, FactEvidence) else None
        verdict = verifier.verify(
            ClaimDraft(
                claim_id=f"clm_{index}",
                text=case.text,
                claim_type=case.claim_type,
                evidence_ids=(record.evidence_id,),
                numeric_value=fact.value if fact else None,
                unit=fact.unit if fact else None,
                period_end=fact.period_end if fact else None,
            ),
            company_cik=company.cik,
            revision=0,
            company_names=(company.name, company.ticker),
        )
        outcomes.append(
            ClaimOutcome(**case.model_dump(), verdict=verdict.verdict, rationale=verdict.rationale)
        )
    kinds = sorted({outcome.claim_type.value for outcome in outcomes})
    return ClaimEvalReport(
        overall=_rates(outcomes),
        by_claim_type={
            kind: _rates(outcome for outcome in outcomes if outcome.claim_type.value == kind)
            for kind in kinds
        },
        mistakes=tuple(outcome for outcome in outcomes if outcome.approved != outcome.true),
    )


def _rates(outcomes: Iterable[ClaimOutcome]) -> ClaimRates:
    items = list(outcomes)
    return ClaimRates(
        false_claims=sum(not item.true for item in items),
        false_claims_approved=sum(item.approved and not item.true for item in items),
        true_claims=sum(item.true for item in items),
        true_claims_rejected=sum(item.true and not item.approved for item in items),
    )


def _record(key: str, value: FactRecord | str, company: Company) -> Evidence:
    source = SourceRef(
        source_id=f"src_{key}",
        retrieved_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
        content_sha256=hashlib.sha256(key.encode()).hexdigest(),
        filed_at=None if isinstance(value, str) else value.filed_at,
    )
    if isinstance(value, str):
        return TextEvidence(evidence_id=key, company_cik=company.cik, source=source, text=value)
    return FactEvidence(
        evidence_id=key,
        company_cik=company.cik,
        source=source,
        taxonomy="us-gaap",
        **value.model_dump(exclude={"filed_at"}),
    )
