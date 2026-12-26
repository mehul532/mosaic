"""Internal agent artifacts kept separate from the public API contract."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from mosaic.domain.models import ClaimDraft, MemoSection, ResearchLean, SpecialistLens

NO_EVIDENCE = "Insufficient evidence for a grounded conclusion in this lens."
CLAIM_REMOVED = "A prior claim was removed because its evidence check failed."


def evidence_summary(sections: Sequence[MemoSection], question: str) -> str:
    """The thesis of a memo whose writer offers none that has been checked."""

    supported = sum(not section.insufficient_evidence for section in sections)
    return (
        f"The available public evidence supports {supported} of {len(sections)} analytical lenses "
        f"for the question: {question}"
    )


class AgentDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lens: SpecialistLens
    summary: str
    claims: tuple[ClaimDraft, ...] = ()
    evidence_ids: tuple[str, ...] = ()


class MemoDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lean: ResearchLean
    confidence: float = Field(ge=0, le=1)
    thesis: str
    sections: tuple[MemoSection, ...]
    claims: tuple[ClaimDraft, ...]
    warnings: tuple[str, ...] = ()
