from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import pytest

from mosaic.demo import demo_evidence
from mosaic.domain.models import (
    ClaimDraft,
    ClaimType,
    ClaimVerification,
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


def _verify(text: str, claim_type: ClaimType, **fields: Any) -> ClaimVerification:
    claim = ClaimDraft(claim_id="clm_case", text=text, claim_type=claim_type, **fields)
    return ClaimVerifier(InMemoryEvidenceStore(demo_evidence())).verify(
        claim, company_cik="0000320193", revision=0, company_names=("Apple Inc.", "AAPL")
    )


def _net_sales(**overrides: Any) -> dict[str, Any]:
    fact = next(record for record in demo_evidence() if isinstance(record, FactEvidence))
    return {
        "evidence_ids": (fact.evidence_id,),
        "numeric_value": fact.value,
        "unit": fact.unit,
        "period_end": fact.period_end,
        **overrides,
    }


def _services_passage() -> TextEvidence:
    return next(record for record in demo_evidence() if isinstance(record, TextEvidence))


@pytest.mark.parametrize(
    ("overrides", "verdict"),
    [
        ({"unit": "shares"}, VerificationVerdict.insufficient_evidence),
        ({"period_end": date(2024, 12, 28)}, VerificationVerdict.insufficient_evidence),
        ({"evidence_ids": ()}, VerificationVerdict.insufficient_evidence),
        ({"numeric_value": Decimal("-124300000000")}, VerificationVerdict.contradicted),
        ({"unit": None}, VerificationVerdict.insufficient_evidence),
        ({"period_end": None}, VerificationVerdict.insufficient_evidence),
    ],
    ids=["unit", "period", "citation", "sign", "no-unit", "no-period"],
)
def test_numeric_verification_rejects_a_mismatch(
    overrides: dict[str, Any], verdict: VerificationVerdict
) -> None:
    result = _verify("Net sales were $124.3 billion.", ClaimType.numeric, **_net_sales(**overrides))
    assert result.verdict == verdict


def test_evidence_of_another_company_is_rejected() -> None:
    fact = next(record for record in demo_evidence() if isinstance(record, FactEvidence))
    claim = ClaimDraft(
        claim_id="clm_other",
        text="Net sales were $124.3 billion.",
        claim_type=ClaimType.numeric,
        **_net_sales(),
    )
    other = fact.model_copy(update={"company_cik": "0000789019"})
    verdict = ClaimVerifier(InMemoryEvidenceStore([other])).verify(
        claim, company_cik="0000320193", revision=0
    )
    assert verdict.verdict == VerificationVerdict.contradicted
    assert verdict.method == "company_boundary"


def test_quote_must_appear_in_the_cited_passage() -> None:
    evidence_ids = (_services_passage().evidence_id,)
    real = _verify(
        'Apple cited "continued growth in paid subscriptions".',
        ClaimType.quote,
        evidence_ids=evidence_ids,
    )
    invented = _verify(
        'Apple cited "record demand for devices".', ClaimType.quote, evidence_ids=evidence_ids
    )
    assert real.verdict == VerificationVerdict.supported
    assert invented.verdict == VerificationVerdict.contradicted


def test_unlabelled_opinion_is_not_passed_as_analysis() -> None:
    evidence_ids = (_services_passage().evidence_id,)
    unlabelled = _verify(
        "Services will keep growing.", ClaimType.opinion, evidence_ids=evidence_ids
    )
    labelled = _verify(
        "Services will keep growing.",
        ClaimType.opinion,
        evidence_ids=evidence_ids,
        analysis_label=True,
    )
    assert unlabelled.verdict == VerificationVerdict.insufficient_evidence
    assert labelled.verdict == VerificationVerdict.not_applicable


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        (
            "Services revenue decreased year over year, supported by continued growth in paid "
            "subscriptions.",
            VerificationVerdict.contradicted,
        ),
        (
            "Services revenue declined year over year, supported by continued growth in paid "
            "subscriptions.",
            VerificationVerdict.contradicted,
        ),
        ("Services revenue comes from advertising.", VerificationVerdict.insufficient_evidence),
    ],
    ids=["decreased", "declined", "low-overlap"],
)
def test_prose_claim_is_rejected_when_the_passage_does_not_carry_it(
    text: str, verdict: VerificationVerdict
) -> None:
    result = _verify(text, ClaimType.factual, evidence_ids=(_services_passage().evidence_id,))
    assert result.verdict == verdict


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        ("Net sales were $124.3 billion.", VerificationVerdict.supported),
        ("Net sales were $124B in the quarter.", VerificationVerdict.supported),
        ("Net sales were 124,300 million dollars.", VerificationVerdict.supported),
        ("Net sales was 124300000000 USD.", VerificationVerdict.supported),
        ("Net sales were $999 billion.", VerificationVerdict.insufficient_evidence),
        ("Net sales were $124.3 million.", VerificationVerdict.insufficient_evidence),
        ("Net sales were -$124.3 billion.", VerificationVerdict.insufficient_evidence),
        ("Net sales set a record.", VerificationVerdict.insufficient_evidence),
    ],
)
def test_numeric_claim_must_state_the_value_that_was_checked(
    text: str, verdict: VerificationVerdict
) -> None:
    assert _verify(text, ClaimType.numeric, **_net_sales()).verdict == verdict


def test_prose_claim_cannot_add_a_number_its_evidence_lacks() -> None:
    evidence_ids = (_services_passage().evidence_id,)
    result = _verify(
        "Services revenue increased 45% year over year, supported by continued growth in paid "
        "subscriptions.",
        ClaimType.factual,
        evidence_ids=evidence_ids,
    )
    assert result.verdict == VerificationVerdict.insufficient_evidence
    assert "45" in result.rationale


def test_opinion_cannot_state_a_number_its_evidence_lacks() -> None:
    result = _verify(
        "Apple looks cheap with $999 billion of net sales.",
        ClaimType.opinion,
        evidence_ids=(_services_passage().evidence_id,),
        analysis_label=True,
    )
    assert result.verdict == VerificationVerdict.insufficient_evidence
    assert "999" in result.rationale


def test_an_extract_may_stop_at_a_comma_but_not_before_a_condition() -> None:
    passage = _services_passage().model_copy(
        update={"text": "Margins will widen, unless component costs rise, which is possible."}
    )
    verifier = ClaimVerifier(InMemoryEvidenceStore([passage]))
    claim = ClaimDraft(
        claim_id="clm_cut",
        text="Margins will widen.",
        claim_type=ClaimType.factual,
        evidence_ids=(passage.evidence_id,),
    )
    result = verifier.verify(claim, company_cik="0000320193", revision=0)

    assert result.verdict == VerificationVerdict.insufficient_evidence
    assert "unless" in result.rationale


def test_negation_in_another_sentence_does_not_reject_a_verbatim_claim() -> None:
    passage = _services_passage()
    longer = passage.model_copy(
        update={"text": f"{passage.text} The company does not expect this to change."}
    )
    claim = ClaimDraft(
        claim_id="clm_verbatim",
        text=passage.text,
        claim_type=ClaimType.factual,
        evidence_ids=(passage.evidence_id,),
    )
    verdict = ClaimVerifier(InMemoryEvidenceStore([longer])).verify(
        claim, company_cik="0000320193", revision=0
    )
    assert verdict.verdict == VerificationVerdict.supported
