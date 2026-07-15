from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from mosaic.calculations import CalculationError, CalculationRegistry
from mosaic.demo import demo_evidence
from mosaic.domain.models import FactEvidence


def _fact() -> FactEvidence:
    return next(record for record in demo_evidence() if isinstance(record, FactEvidence))


def test_growth_rate_is_decimal_and_provenance_preserving() -> None:
    current = _fact()
    prior = current.model_copy(
        update={
            "evidence_id": "fac_prior",
            "value": Decimal("100000000000"),
            "period_start": date(2024, 9, 29),
            "period_end": date(2024, 12, 28),
        }
    )
    result = CalculationRegistry().growth_rate(current, prior)
    assert result.value == Decimal("24.30")
    assert {item.evidence_id for item in result.inputs} == {current.evidence_id, prior.evidence_id}


def test_margin_requires_same_period() -> None:
    numerator = _fact()
    denominator = numerator.model_copy(
        update={"evidence_id": "fac_other", "period_end": date(2024, 12, 28)}
    )
    with pytest.raises(CalculationError, match="different periods"):
        CalculationRegistry().margin(numerator, denominator)
