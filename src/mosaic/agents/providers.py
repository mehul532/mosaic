"""Model-provider boundary and a deterministic implementation for CI."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from mosaic.agents.models import (
    CLAIM_REMOVED,
    NO_EVIDENCE,
    AgentDraft,
    MemoDraft,
    evidence_summary,
)
from mosaic.domain.identifiers import stable_id
from mosaic.domain.models import (
    AudioEvidence,
    ClaimDraft,
    ClaimType,
    ClaimVerification,
    Evidence,
    FactEvidence,
    MemoSection,
    NewsEvidence,
    ResearchLean,
    ResearchRequest,
    SpecialistLens,
    TableEvidence,
    TextEvidence,
    VerificationVerdict,
)
from mosaic.verification.wording import CLAUSE_BREAK, SENTENCE_BREAK

MAX_SENTENCE_CHARS = 600


class ModelProvider(Protocol):
    name: str

    def draft(
        self,
        *,
        run_id: str,
        lens: SpecialistLens,
        request: ResearchRequest,
        evidence: Sequence[Evidence],
    ) -> AgentDraft:
        """Produce a lens-specific draft with structured claims."""

    def write(
        self,
        *,
        request: ResearchRequest,
        drafts: Sequence[AgentDraft],
        prior_verdicts: Sequence[ClaimVerification],
        revision: int,
    ) -> MemoDraft:
        """Assemble or revise a memo."""


class DeterministicModelProvider:
    """A transparent provider that makes the full graph testable without keys."""

    name = "deterministic-v1"

    def draft(
        self,
        *,
        run_id: str,
        lens: SpecialistLens,
        request: ResearchRequest,
        evidence: Sequence[Evidence],
    ) -> AgentDraft:
        selected = _select_for_lens(lens, evidence)
        if selected is None:
            return AgentDraft(
                lens=lens,
                summary=f"No {lens.value} evidence was available for the requested snapshot.",
            )
        claim = _claim_from_evidence(run_id, lens, selected)
        return AgentDraft(
            lens=lens,
            summary=claim.text,
            claims=(claim,),
            evidence_ids=(selected.evidence_id,),
        )

    def write(
        self,
        *,
        request: ResearchRequest,
        drafts: Sequence[AgentDraft],
        prior_verdicts: Sequence[ClaimVerification],
        revision: int,
    ) -> MemoDraft:
        failed_ids = {
            verdict.claim_id
            for verdict in prior_verdicts
            if verdict.verdict
            in {VerificationVerdict.contradicted, VerificationVerdict.insufficient_evidence}
        }
        claims_by_lens = {
            draft.lens: tuple(claim for claim in draft.claims if claim.claim_id not in failed_ids)
            for draft in drafts
        }
        sections: list[MemoSection] = []
        claims: list[ClaimDraft] = []
        for lens in SpecialistLens:
            lens_claims = claims_by_lens.get(lens, ())
            claims.extend(lens_claims)
            original = next((draft for draft in drafts if draft.lens == lens), None)
            was_removed = bool(original and original.claims and not lens_claims)
            body = " ".join(claim.text for claim in lens_claims) if lens_claims else NO_EVIDENCE
            sections.append(
                MemoSection(
                    title=_lens_title(lens),
                    body=body,
                    claim_ids=tuple(claim.claim_id for claim in lens_claims),
                    insufficient_evidence=not lens_claims,
                )
            )
            if was_removed:
                sections[-1] = sections[-1].model_copy(update={"body": CLAIM_REMOVED})

        supported_lenses = sum(bool(claims_by_lens.get(lens)) for lens in SpecialistLens)
        confidence = supported_lenses / len(SpecialistLens)
        warnings: tuple[str, ...] = ()
        if supported_lenses < len(SpecialistLens):
            warnings = ("One or more analytical lenses have insufficient evidence.",)
        if revision:
            warnings += (f"Memo revised {revision} time(s) after claim verification.",)
        return MemoDraft(
            lean=ResearchLean.neutral,
            confidence=confidence,
            thesis=evidence_summary(sections, request.question),
            sections=tuple(sections),
            claims=tuple(claims),
            warnings=warnings,
        )


def _select_for_lens(lens: SpecialistLens, evidence: Sequence[Evidence]) -> Evidence | None:
    if lens == SpecialistLens.fundamentals:
        return next((record for record in evidence if isinstance(record, FactEvidence)), None)
    if lens == SpecialistLens.sentiment:
        return next(
            (record for record in evidence if isinstance(record, (AudioEvidence, NewsEvidence))),
            None,
        )
    text_records = [record for record in evidence if isinstance(record, TextEvidence)]
    if lens == SpecialistLens.bull:
        return text_records[0] if text_records else None
    if lens == SpecialistLens.bear:
        return (
            text_records[1]
            if len(text_records) > 1
            else (text_records[0] if text_records else None)
        )
    return None


def _claim_from_evidence(run_id: str, lens: SpecialistLens, evidence: Evidence) -> ClaimDraft:
    if isinstance(evidence, FactEvidence):
        label = evidence.label or evidence.concept
        period = (
            f"for the period from {evidence.period_start} through {evidence.period_end}"
            if evidence.period_start
            else f"as of {evidence.period_end}"
        )
        text = f"{label} was {evidence.value} {evidence.unit} {period}."
        return ClaimDraft(
            claim_id=stable_id("clm", run_id, lens, text),
            text=text,
            claim_type=ClaimType.numeric,
            evidence_ids=(evidence.evidence_id,),
            numeric_value=evidence.value,
            unit=evidence.unit,
            period_end=evidence.period_end,
        )
    if isinstance(evidence, TextEvidence):
        sentence = _first_sentence(evidence.text)
        return ClaimDraft(
            claim_id=stable_id("clm", run_id, lens, sentence),
            text=sentence,
            claim_type=ClaimType.factual,
            evidence_ids=(evidence.evidence_id,),
        )
    if isinstance(evidence, AudioEvidence):
        sentence = _first_sentence(evidence.transcript)
        return ClaimDraft(
            claim_id=stable_id("clm", run_id, lens, sentence),
            text=sentence,
            claim_type=ClaimType.factual,
            evidence_ids=(evidence.evidence_id,),
        )
    if isinstance(evidence, NewsEvidence):
        return ClaimDraft(
            claim_id=stable_id("clm", run_id, lens, evidence.headline),
            text=evidence.headline,
            claim_type=ClaimType.factual,
            evidence_ids=(evidence.evidence_id,),
        )
    if isinstance(evidence, TableEvidence):
        text = f"The cited table contains {len(evidence.rows)} data rows."
        return ClaimDraft(
            claim_id=stable_id("clm", run_id, lens, text),
            text=text,
            claim_type=ClaimType.factual,
            evidence_ids=(evidence.evidence_id,),
        )
    raise TypeError(f"deterministic provider cannot draft from {type(evidence)!r}")


def _first_sentence(text: str) -> str:
    """The first sentence, whole if it can be: what is cut off may hold an "unless"."""

    sentence = SENTENCE_BREAK.split(re.sub(r"\s+", " ", text).strip(), maxsplit=1)[0]
    if len(sentence) <= MAX_SENTENCE_CHARS:
        return sentence
    breaks = [match.start() for match in CLAUSE_BREAK.finditer(sentence, 1, MAX_SENTENCE_CHARS)]
    return sentence[: breaks[-1]] if breaks else sentence[:MAX_SENTENCE_CHARS]


def _lens_title(lens: SpecialistLens) -> str:
    return {
        SpecialistLens.fundamentals: "Fundamentals",
        SpecialistLens.bull: "Bull case",
        SpecialistLens.bear: "Bear case and red flags",
        SpecialistLens.sentiment: "Sentiment",
    }[lens]
