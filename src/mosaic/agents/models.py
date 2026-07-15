"""Internal agent artifacts kept separate from the public API contract."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from mosaic.domain.models import ClaimDraft, MemoSection, ResearchLean, SpecialistLens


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
