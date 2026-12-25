from __future__ import annotations

from collections.abc import Sequence

from mosaic.agents.models import AgentDraft
from mosaic.agents.providers import DeterministicModelProvider
from mosaic.agents.service import ResearchService, StaticCompanyResolver
from mosaic.config import Settings
from mosaic.demo import demo_evidence
from mosaic.domain.models import (
    ClaimDraft,
    ClaimType,
    Evidence,
    ResearchReport,
    ResearchRequest,
    SpecialistLens,
)
from mosaic.storage.memory import InMemoryEvidenceStore, InMemoryRunStore

UNSUPPORTED = "Apple is insolvent."


def _run(
    provider: DeterministicModelProvider, **settings: int
) -> tuple[ResearchReport, InMemoryRunStore]:
    run_store = InMemoryRunStore()
    service = ResearchService(
        evidence_store=InMemoryEvidenceStore(demo_evidence()),
        run_store=run_store,
        resolver=StaticCompanyResolver(),
        provider=provider,
        settings=Settings(environment="test", **settings),
    )
    request = ResearchRequest(ticker="AAPL", question="What do services revenue trends suggest?")
    return service.run(request), run_store


def _claim(claim_id: str, text: str, evidence: Evidence) -> ClaimDraft:
    return ClaimDraft(
        claim_id=claim_id,
        text=text,
        claim_type=ClaimType.factual,
        evidence_ids=(evidence.evidence_id,),
    )


class UnsupportedDraftProvider(DeterministicModelProvider):
    """Draft one claim that its own evidence does not support, and nothing else."""

    def draft(
        self,
        *,
        run_id: str,
        lens: SpecialistLens,
        request: ResearchRequest,
        evidence: Sequence[Evidence],
    ) -> AgentDraft:
        if lens != SpecialistLens.bear:
            return AgentDraft(lens=lens, summary="")
        claim = _claim("clm_unsupported", UNSUPPORTED, evidence[0])
        return AgentDraft(lens=lens, summary=claim.text, claims=(claim,))


def test_rejected_claim_does_not_come_back_in_a_later_revision() -> None:
    report, run_store = _run(UnsupportedDraftProvider(), max_revisions=4)

    writer_details = [
        event.detail for event in run_store.list_events(report.run_id) if event.node == "writer"
    ]
    assert writer_details == [
        "revision 0; 1 claims",
        "revision 1; 0 claims",
        "revision 2; 0 claims",
        "revision 3; 0 claims",
        "revision 4; 0 claims",
    ]
