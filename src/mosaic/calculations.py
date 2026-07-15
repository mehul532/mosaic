"""Deterministic, provenance-preserving fundamental calculations."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal

from mosaic.domain.identifiers import stable_id
from mosaic.domain.models import CalculationEvidence, CalculationInput, FactEvidence, SourceRef


class CalculationError(ValueError):
    pass


class CalculationRegistry:
    def growth_rate(self, current: FactEvidence, prior: FactEvidence) -> CalculationEvidence:
        _ensure_compatible(current, prior)
        if prior.value == 0:
            raise CalculationError("growth rate is undefined when the prior value is zero")
        raw_value = ((current.value / prior.value) - Decimal(1)) * Decimal(100)
        return self._result(
            metric=f"{current.concept}_growth",
            formula="((current / prior) - 1) * 100",
            facts=(current, prior),
            names=("current", "prior"),
            value=raw_value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
            unit="percent",
        )

    def margin(self, numerator: FactEvidence, denominator: FactEvidence) -> CalculationEvidence:
        _ensure_compatible(numerator, denominator, require_same_period=True)
        if denominator.value == 0:
            raise CalculationError("margin is undefined when the denominator is zero")
        raw_value = (numerator.value / denominator.value) * Decimal(100)
        return self._result(
            metric=f"{numerator.concept}_margin",
            formula="(numerator / denominator) * 100",
            facts=(numerator, denominator),
            names=("numerator", "denominator"),
            value=raw_value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
            unit="percent",
        )

    def _result(
        self,
        *,
        metric: str,
        formula: str,
        facts: Sequence[FactEvidence],
        names: Sequence[str],
        value: Decimal,
        unit: str,
    ) -> CalculationEvidence:
        inputs = tuple(
            CalculationInput(
                name=name,
                evidence_id=fact.evidence_id,
                value=fact.value,
                unit=fact.unit,
            )
            for name, fact in zip(names, facts, strict=True)
        )
        source_hash = stable_id(
            "sha", *(fact.source.content_sha256 for fact in facts), length=64
        ).split("_", 1)[1]
        source = SourceRef(
            source_id=stable_id("src", metric, inputs),
            retrieved_at=datetime.now(timezone.utc),
            content_sha256=source_hash,
            parser_version="calculation-registry-v1",
        )
        return CalculationEvidence(
            evidence_id=stable_id("cal", metric, formula, inputs, value, unit),
            company_cik=facts[0].company_cik,
            source=source,
            metric=metric,
            formula=formula,
            inputs=inputs,
            value=value,
            unit=unit,
            rounding_policy="decimal half-up to 2 places",
        )


def _ensure_compatible(
    left: FactEvidence, right: FactEvidence, *, require_same_period: bool = False
) -> None:
    if left.company_cik != right.company_cik:
        raise CalculationError("facts belong to different companies")
    if left.unit != right.unit:
        raise CalculationError("facts use incompatible units")
    if require_same_period and (
        left.period_start != right.period_start or left.period_end != right.period_end
    ):
        raise CalculationError("facts use different periods")
