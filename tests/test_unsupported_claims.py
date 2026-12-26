from __future__ import annotations

from collections.abc import Sequence

from mosaic.agents.models import AgentDraft, MemoDraft
from mosaic.agents.providers import DeterministicModelProvider
from mosaic.agents.service import ResearchService, StaticCompanyResolver
from mosaic.config import Settings
from mosaic.demo import demo_evidence
from mosaic.domain.models import (
    ClaimDraft,
    ClaimType,
    ClaimVerification,
    Evidence,
    MemoSection,
    ResearchLean,
    ResearchReport,
    ResearchRequest,
    RunStatus,
    SpecialistLens,
    TextEvidence,
    VerificationVerdict,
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


class OverstatingWriter(DeterministicModelProvider):
    """Write one section that states nine supported claims and one unsupported claim."""

    def write(
        self,
        *,
        request: ResearchRequest,
        drafts: Sequence[AgentDraft],
        prior_verdicts: Sequence[ClaimVerification],
        revision: int,
    ) -> MemoDraft:
        source = next(record for record in demo_evidence() if isinstance(record, TextEvidence))
        claims = (
            *(_claim(f"clm_supported_{index}", source.text, source) for index in range(9)),
            _claim("clm_unsupported", UNSUPPORTED, source),
        )
        return MemoDraft(
            lean=ResearchLean.bear,
            confidence=0.9,
            thesis="Services revenue is growing.",
            sections=(
                MemoSection(
                    title="Bear case",
                    body=f"{source.text} {UNSUPPORTED}",
                    claim_ids=tuple(claim.claim_id for claim in claims),
                ),
            ),
            claims=claims,
        )


def test_passing_gate_still_removes_a_rejected_claim_from_the_memo() -> None:
    report, _ = _run(OverstatingWriter())

    assert report.status == RunStatus.completed
    assert report.metrics.groundedness == 0.9
    assert UNSUPPORTED not in report.sections[0].body
    assert "clm_unsupported" not in report.sections[0].claim_ids
    assert not report.sections[0].insufficient_evidence
    assert any("failed" in warning for warning in report.warnings)
    audited = {item.claim.claim_id: item.verification.verdict for item in report.claims}
    assert audited["clm_unsupported"] == VerificationVerdict.insufficient_evidence


def test_nothing_outside_the_checked_claims_reaches_the_reader() -> None:
    class FreeTextWriter(DeterministicModelProvider):
        """Return a sound memo with an unsupported sentence added in every text field."""

        def write(
            self,
            *,
            request: ResearchRequest,
            drafts: Sequence[AgentDraft],
            prior_verdicts: Sequence[ClaimVerification],
            revision: int,
        ) -> MemoDraft:
            memo = super().write(
                request=request, drafts=drafts, prior_verdicts=prior_verdicts, revision=revision
            )
            sections = tuple(
                section.model_copy(update={"body": f"{section.body} {UNSUPPORTED}"})
                for section in memo.sections
            )
            return memo.model_copy(update={"thesis": UNSUPPORTED, "sections": sections})

    report, _ = _run(FreeTextWriter())

    assert report.status == RunStatus.completed
    assert UNSUPPORTED not in report.thesis
    assert all(UNSUPPORTED not in section.body for section in report.sections)
    assert any("thesis was replaced" in warning for warning in report.warnings)


def test_a_thesis_that_is_a_checked_claim_is_kept() -> None:
    class ClaimedThesisWriter(DeterministicModelProvider):
        def write(
            self,
            *,
            request: ResearchRequest,
            drafts: Sequence[AgentDraft],
            prior_verdicts: Sequence[ClaimVerification],
            revision: int,
        ) -> MemoDraft:
            memo = super().write(
                request=request, drafts=drafts, prior_verdicts=prior_verdicts, revision=revision
            )
            return memo.model_copy(update={"thesis": memo.claims[0].text})

    report, _ = _run(ClaimedThesisWriter())

    assert report.thesis == report.claims[0].claim.text
    assert not any("thesis" in warning for warning in report.warnings)


def test_opinions_are_marked_and_do_not_count_as_grounded() -> None:
    class OpinionWriter(DeterministicModelProvider):
        def draft(
            self,
            *,
            run_id: str,
            lens: SpecialistLens,
            request: ResearchRequest,
            evidence: Sequence[Evidence],
        ) -> AgentDraft:
            claim = _claim(f"clm_{lens.value}", "Services will keep growing.", evidence[0])
            opinion = claim.model_copy(
                update={"claim_type": ClaimType.opinion, "analysis_label": True}
            )
            return AgentDraft(lens=lens, summary=claim.text, claims=(opinion,))

    report, _ = _run(OpinionWriter(), max_revisions=0)

    assert report.sections[0].body == "Analysis, not checked: Services will keep growing."
    assert report.metrics.groundedness == 0
    assert report.status == RunStatus.partial


def test_section_left_without_support_is_marked_insufficient() -> None:
    report, _ = _run(UnsupportedDraftProvider(), max_revisions=0)

    section = next(item for item in report.sections if item.title == "Bear case and red flags")
    assert report.status == RunStatus.partial
    assert UNSUPPORTED not in section.body
    assert section.claim_ids == ()
    assert section.insufficient_evidence
