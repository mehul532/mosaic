"""Typed claim verification with deterministic checks before semantic checks."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from mosaic.domain.models import (
    AudioEvidence,
    CalculationEvidence,
    ClaimDraft,
    ClaimType,
    ClaimVerification,
    Evidence,
    FactEvidence,
    NewsEvidence,
    TableEvidence,
    TextEvidence,
    VerificationVerdict,
)
from mosaic.retrieval.hybrid import evidence_text, tokenize
from mosaic.storage.protocols import EvidenceStore

QUOTED_TEXT = re.compile(r"[\"“]([^\"”]{3,})[\"”]")
STATED_NUMBER = re.compile(
    r"(?<![\w.,])(?P<minus>[-\u2212]\s?)?[$\u20ac\u00a3]?(?P<digits>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s?(?P<scale>trillion|billion|million|thousand|tn|bn|mn|[tbmk]))?\b",
    re.IGNORECASE,
)
SCALE_EXPONENTS = {
    **dict.fromkeys(("trillion", "tn", "t"), 12),
    **dict.fromkeys(("billion", "bn", "b"), 9),
    **dict.fromkeys(("million", "mn", "m"), 6),
    **dict.fromkeys(("thousand", "k"), 3),
}
MAX_ROUNDING = Decimal("0.05")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
NEGATIONS = {
    *("no", "not", "never", "neither", "without"),
    *("decline", "declined", "declines", "declining"),
    *("decrease", "decreased", "decreases", "decreasing"),
    *("fall", "fallen", "falling", "falls", "fell"),
}


@dataclass(frozen=True)
class EntailmentResult:
    label: str
    score: float
    rationale: str


class EntailmentVerifier(Protocol):
    def verify(self, claim: str, evidence: str) -> EntailmentResult:
        """Return entailment, contradiction, or unknown."""


class LexicalEntailmentVerifier:
    """Auditable offline baseline; production can inject a pinned NLI model."""

    def verify(self, claim: str, evidence: str) -> EntailmentResult:
        claim_tokens = tokenize(claim)
        evidence_tokens = tokenize(evidence)
        if not claim_tokens or not evidence_tokens:
            return EntailmentResult("unknown", 0.0, "claim or evidence has no comparable tokens")
        claim_set = set(claim_tokens)
        evidence_set = set(evidence_tokens)
        coverage = len(claim_set & evidence_set) / len(claim_set)
        sentences = [set(tokenize(sentence)) for sentence in SENTENCE_BREAK.split(evidence)]
        closest = max(sentences, key=lambda sentence: len(claim_set & sentence))
        claim_negated = bool(claim_set & NEGATIONS)
        evidence_negated = bool(closest & NEGATIONS)
        if claim_negated != evidence_negated and coverage >= 0.55:
            return EntailmentResult(
                "contradiction",
                coverage,
                "claim and evidence have mismatched negation",
            )
        if coverage >= 0.58:
            return EntailmentResult(
                "entailment",
                min(1.0, coverage),
                f"offline lexical coverage is {coverage:.2f}",
            )
        return EntailmentResult(
            "unknown",
            coverage,
            f"offline lexical coverage is only {coverage:.2f}",
        )


class ClaimVerifier:
    def __init__(
        self,
        store: EvidenceStore,
        *,
        semantic_verifier: EntailmentVerifier | None = None,
        numeric_relative_tolerance: Decimal = Decimal("0.0001"),
    ) -> None:
        self._store = store
        self._semantic = semantic_verifier or LexicalEntailmentVerifier()
        self._numeric_relative_tolerance = numeric_relative_tolerance

    def verify(self, claim: ClaimDraft, *, company_cik: str, revision: int) -> ClaimVerification:
        evidence = self._store.get_many(claim.evidence_ids)
        found_ids = {record.evidence_id for record in evidence}
        missing = tuple(item for item in claim.evidence_ids if item not in found_ids)
        if not claim.evidence_ids:
            return self._result(
                claim,
                revision,
                VerificationVerdict.insufficient_evidence,
                "citation_presence",
                0,
                (),
                "claim has no evidence pointers",
            )
        if missing:
            return self._result(
                claim,
                revision,
                VerificationVerdict.insufficient_evidence,
                "citation_resolution",
                0,
                tuple(record.evidence_id for record in evidence),
                f"missing evidence ids: {', '.join(missing)}",
            )
        cross_company = [
            record.evidence_id for record in evidence if record.company_cik != company_cik
        ]
        if cross_company:
            return self._result(
                claim,
                revision,
                VerificationVerdict.contradicted,
                "company_boundary",
                0,
                tuple(record.evidence_id for record in evidence),
                f"evidence belongs to a different company: {', '.join(cross_company)}",
            )

        if claim.claim_type == ClaimType.numeric:
            return self._verify_numeric(claim, evidence, revision)
        if claim.claim_type == ClaimType.quote:
            return self._verify_quote(claim, evidence, revision)
        if claim.claim_type in {ClaimType.forecast, ClaimType.opinion}:
            if not claim.analysis_label:
                return self._result(
                    claim,
                    revision,
                    VerificationVerdict.insufficient_evidence,
                    "analysis_label",
                    0,
                    tuple(record.evidence_id for record in evidence),
                    "forward-looking or opinion claim is not labeled as analysis",
                )
            return self._result(
                claim,
                revision,
                VerificationVerdict.not_applicable,
                "premise_coverage",
                1,
                tuple(record.evidence_id for record in evidence),
                "analysis is labeled and its premises have evidence",
            )
        return self._verify_semantic(claim, evidence, revision)

    def _verify_numeric(
        self, claim: ClaimDraft, evidence: Sequence[Evidence], revision: int
    ) -> ClaimVerification:
        if claim.numeric_value is None:
            return self._result(
                claim,
                revision,
                VerificationVerdict.insufficient_evidence,
                "numeric_schema",
                0,
                tuple(record.evidence_id for record in evidence),
                "numeric claim omitted its machine-readable value",
            )
        numeric_value = claim.numeric_value
        candidates = [
            record
            for record in evidence
            if isinstance(record, (FactEvidence, CalculationEvidence))
            and claim.unit is not None
            and _units_match(claim.unit, record.unit)
            and (isinstance(record, CalculationEvidence) or record.period_end == claim.period_end)
        ]
        if not candidates:
            return self._result(
                claim,
                revision,
                VerificationVerdict.insufficient_evidence,
                "structured_numeric",
                0,
                tuple(record.evidence_id for record in evidence),
                "no cited structured fact matches the claim's unit and period",
            )
        closest = min(candidates, key=lambda record: abs(record.value - numeric_value))
        difference = abs(closest.value - numeric_value)
        scale = max(abs(closest.value), Decimal(1))
        relative_error = difference / scale
        if relative_error <= self._numeric_relative_tolerance:
            if not _states_value(claim.text, numeric_value):
                return self._result(
                    claim,
                    revision,
                    VerificationVerdict.insufficient_evidence,
                    "structured_numeric",
                    0,
                    (closest.evidence_id,),
                    f"the sentence does not state the checked value {numeric_value}",
                )
            return self._result(
                claim,
                revision,
                VerificationVerdict.supported,
                "structured_numeric",
                1,
                (closest.evidence_id,),
                "value, unit, and period match structured evidence",
            )
        return self._result(
            claim,
            revision,
            VerificationVerdict.contradicted,
            "structured_numeric",
            float(max(Decimal(0), Decimal(1) - relative_error)),
            (closest.evidence_id,),
            f"claimed value {claim.numeric_value} does not match cited value {closest.value}",
        )

    def _verify_quote(
        self, claim: ClaimDraft, evidence: Sequence[Evidence], revision: int
    ) -> ClaimVerification:
        quoted_spans = QUOTED_TEXT.findall(claim.text)
        if not quoted_spans:
            return self._result(
                claim,
                revision,
                VerificationVerdict.insufficient_evidence,
                "exact_quote",
                0,
                tuple(record.evidence_id for record in evidence),
                "quote claim contains no quoted span",
            )
        normalized_evidence = " ".join(_normalized_text(record) for record in evidence)
        missing = [span for span in quoted_spans if _normalize(span) not in normalized_evidence]
        if missing:
            return self._result(
                claim,
                revision,
                VerificationVerdict.contradicted,
                "exact_quote",
                0,
                tuple(record.evidence_id for record in evidence),
                "quoted text is absent from the cited evidence",
            )
        return self._result(
            claim,
            revision,
            VerificationVerdict.supported,
            "exact_quote",
            1,
            tuple(record.evidence_id for record in evidence),
            "every quoted span appears verbatim after whitespace normalization",
        )

    def _verify_semantic(
        self, claim: ClaimDraft, evidence: Sequence[Evidence], revision: int
    ) -> ClaimVerification:
        passages = [evidence_text(record) for record in evidence]
        unseen = _numbers(claim.text) - _numbers(" ".join(passages))
        if unseen:
            return self._result(
                claim,
                revision,
                VerificationVerdict.insufficient_evidence,
                "semantic_entailment",
                0,
                tuple(record.evidence_id for record in evidence),
                f"claim states numbers absent from its evidence: {', '.join(sorted(unseen))}",
            )
        results = [self._semantic.verify(claim.text, passage) for passage in passages]
        contradictions = [result for result in results if result.label == "contradiction"]
        if contradictions:
            strongest = max(contradictions, key=lambda result: result.score)
            return self._result(
                claim,
                revision,
                VerificationVerdict.contradicted,
                "semantic_entailment",
                strongest.score,
                tuple(record.evidence_id for record in evidence),
                strongest.rationale,
            )
        strongest = max(results, key=lambda result: result.score)
        verdict = (
            VerificationVerdict.supported
            if strongest.label == "entailment"
            else VerificationVerdict.insufficient_evidence
        )
        return self._result(
            claim,
            revision,
            verdict,
            "semantic_entailment",
            strongest.score,
            tuple(record.evidence_id for record in evidence),
            strongest.rationale,
        )

    @staticmethod
    def _result(
        claim: ClaimDraft,
        revision: int,
        verdict: VerificationVerdict,
        method: str,
        score: float,
        evidence_ids: tuple[str, ...],
        rationale: str,
    ) -> ClaimVerification:
        return ClaimVerification(
            claim_id=claim.claim_id,
            revision=revision,
            verdict=verdict,
            method=method,
            score=max(0, min(1, score)),
            evidence_ids=evidence_ids,
            rationale=rationale,
        )


def aggregate_verdicts(verdicts: Sequence[ClaimVerification]) -> tuple[float, float]:
    """Return factual groundedness and citation coverage."""

    if not verdicts:
        return 0.0, 0.0
    factual = [item for item in verdicts if item.verdict != VerificationVerdict.not_applicable]
    supported = sum(item.verdict == VerificationVerdict.supported for item in factual)
    groundedness = supported / len(factual) if factual else 1.0
    cited = sum(bool(item.evidence_ids) for item in verdicts)
    return groundedness, cited / len(verdicts)


def _units_match(left: str, right: str) -> bool:
    aliases = {
        "usd": "usd",
        "$": "usd",
        "percent": "percent",
        "%": "percent",
        "shares": "shares",
    }
    return aliases.get(left.lower(), left.lower()) == aliases.get(right.lower(), right.lower())


def _states_value(text: str, value: Decimal) -> bool:
    """Whether some number in the sentence equals the value at the precision it is written."""

    for match in STATED_NUMBER.finditer(text):
        digits = match["digits"].replace(",", "")
        exponent = SCALE_EXPONENTS.get((match["scale"] or "").lower(), 0)
        half_step = Decimal(5).scaleb(exponent - len(digits.partition(".")[2]) - 1)
        error = abs(Decimal(digits).scaleb(exponent) - abs(value))
        sign_flipped = match["minus"] and value > 0
        if error <= min(half_step, abs(value) * MAX_ROUNDING) and not sign_flipped:
            return True
    return False


def _numbers(text: str) -> set[str]:
    return {token for token in tokenize(text) if token[0].isdigit()}


def _normalized_text(record: Evidence) -> str:
    if isinstance(record, TextEvidence):
        return _normalize(record.text)
    if isinstance(record, AudioEvidence):
        return _normalize(record.transcript)
    if isinstance(record, NewsEvidence):
        return _normalize(f"{record.headline} {record.excerpt or ''}")
    if isinstance(record, TableEvidence):
        return _normalize(evidence_text(record))
    return _normalize(evidence_text(record))


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()
