"""Typed state for the Mosaic LangGraph."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from mosaic.agents.models import AgentDraft, MemoDraft
from mosaic.domain.models import (
    ClaimDraft,
    ClaimVerification,
    Company,
    ResearchRequest,
    ResearchTask,
    RetrievalHit,
)


class MosaicState(TypedDict, total=False):
    run_id: str
    request: ResearchRequest
    company: Company
    data_snapshot_at: str
    tasks: list[ResearchTask]
    retrieval_hits: list[RetrievalHit]
    evidence_ids: list[str]
    agent_drafts: Annotated[list[AgentDraft], operator.add]
    memo: MemoDraft
    claims: list[ClaimDraft]
    current_claim: ClaimDraft
    claim_verdicts: Annotated[list[ClaimVerification], operator.add]
    revision_count: int
    groundedness_score: float
    citation_coverage: float
    final_outcome: str
