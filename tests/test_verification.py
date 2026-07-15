from __future__ import annotations

from decimal import Decimal

from mosaic.demo import demo_evidence
from mosaic.domain.models import (
    ClaimDraft,
    ClaimType,
    FactEvidence,
    TextEvidence,
    VerificationVerdict,
)
from mosaic.storage.memory import InMemoryEvidenceStore
from mosaic.verification.claims import ClaimVerifier, aggregate_verdicts


def test_numeric_verification_matches_value_unit_and_period() -> None:
    records = demo_evidence()
    fact = next(record for record in records if isinstance(record, FactEvidence))
    claim = ClaimDraft(
        claim_id="clm_numeric",
        text="Net sales were 124.3 billion dollars.",
        claim_type=ClaimType.numeric,
        evidence_ids=(fact.evidence_id,),
        numeric_value=fact.value,
        unit=fact.unit,
        period_end=fact.period_end,
    )
    verdict = ClaimVerifier(InMemoryEvidenceStore(records)).verify(
        claim, company_cik="0000320193", revision=0
    )
    assert verdict.verdict == VerificationVerdict.supported
    assert verdict.method == "structured_numeric"


def test_numeric_verification_rejects_wrong_value() -> None:
    records = demo_evidence()
    fact = next(record for record in records if isinstance(record, FactEvidence))
    claim = ClaimDraft(
        claim_id="clm_wrong",
        text="Net sales were wrong.",
        claim_type=ClaimType.numeric,
        evidence_ids=(fact.evidence_id,),
        numeric_value=Decimal("999"),
        unit=fact.unit,
        period_end=fact.period_end,
    )
    verdict = ClaimVerifier(InMemoryEvidenceStore(records)).verify(
        claim, company_cik="0000320193", revision=0
    )
    assert verdict.verdict == VerificationVerdict.contradicted


def test_factual_verification_supports_exact_source_sentence() -> None:
    records = demo_evidence()
    text = next(record for record in records if isinstance(record, TextEvidence))
    claim = ClaimDraft(
        claim_id="clm_text",
        text=text.text,
        claim_type=ClaimType.factual,
        evidence_ids=(text.evidence_id,),
    )
    verdict = ClaimVerifier(InMemoryEvidenceStore(records)).verify(
        claim, company_cik="0000320193", revision=0
    )
    assert verdict.verdict == VerificationVerdict.supported


def test_missing_citation_is_insufficient() -> None:
    claim = ClaimDraft(
        claim_id="clm_missing",
        text="A claim without source evidence.",
        claim_type=ClaimType.factual,
        evidence_ids=("does_not_exist",),
    )
    verdict = ClaimVerifier(InMemoryEvidenceStore()).verify(
        claim, company_cik="0000320193", revision=0
    )
    assert verdict.verdict == VerificationVerdict.insufficient_evidence
    assert aggregate_verdicts([verdict]) == (0.0, 0.0)
