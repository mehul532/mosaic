"""Application service that resolves companies and runs the bounded graph."""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal
from threading import Lock
from typing import Protocol, cast

from mosaic.agents.graph import build_research_graph
from mosaic.agents.models import MemoDraft
from mosaic.agents.providers import DeterministicModelProvider, ModelProvider
from mosaic.agents.state import MosaicState
from mosaic.config import Settings, get_settings
from mosaic.domain.models import (
    Company,
    ResearchReport,
    ResearchRequest,
    RunEvent,
    RunMetrics,
    RunStatus,
    RunVersion,
    VerifiedClaim,
)
from mosaic.retrieval.hybrid import HybridRetriever
from mosaic.storage.memory import InMemoryEvidenceStore, InMemoryRunStore
from mosaic.storage.protocols import EvidenceStore, RunStore
from mosaic.verification.claims import ClaimVerifier


class UnknownTickerError(ValueError):
    pass


class CompanyResolver(Protocol):
    def resolve(self, ticker: str) -> Company | None:
        """Resolve a ticker to a canonical filer."""


class StaticCompanyResolver:
    def __init__(self, companies: Mapping[str, Company] | None = None) -> None:
        defaults = (
            Company(cik="320193", ticker="AAPL", name="Apple Inc."),
            Company(cik="789019", ticker="MSFT", name="Microsoft Corporation"),
            Company(cik="1045810", ticker="NVDA", name="NVIDIA Corporation"),
            Company(cik="320187", ticker="NKE", name="NIKE, Inc."),
            Company(cik="64803", ticker="CVS", name="CVS Health Corporation"),
        )
        self._companies = {company.ticker: company for company in defaults}
        self._companies.update({key.upper(): value for key, value in (companies or {}).items()})

    def resolve(self, ticker: str) -> Company | None:
        return self._companies.get(ticker.upper())


class EventEmitter:
    def __init__(self, run_id: str, store: RunStore) -> None:
        self._run_id = run_id
        self._store = store
        self._sequence = 0
        self._lock = Lock()

    def __call__(self, node: str, event: str, detail: str | None) -> None:
        with self._lock:
            sequence = self._sequence
            self._sequence += 1
        self._store.append_event(
            RunEvent(
                sequence=sequence,
                run_id=self._run_id,
                occurred_at=datetime.now(timezone.utc),
                node=node,
                event=event,
                detail=detail,
            )
        )


class ResearchService:
    def __init__(
        self,
        *,
        evidence_store: EvidenceStore,
        run_store: RunStore,
        resolver: CompanyResolver,
        provider: ModelProvider,
        settings: Settings,
    ) -> None:
        self.evidence_store = evidence_store
        self.run_store = run_store
        self.resolver = resolver
        self.provider = provider
        self.settings = settings

    def run(self, request: ResearchRequest) -> ResearchReport:
        company = self.resolver.resolve(request.ticker)
        if company is None:
            raise UnknownTickerError(
                f"{request.ticker} is not in the local filer registry; "
                "ingest the SEC ticker map first"
            )
        run_id = str(uuid.uuid4())
        started = time.perf_counter()
        snapshot = request.as_of or datetime.now(timezone.utc)
        emitter = EventEmitter(run_id, self.run_store)
        retriever = HybridRetriever(
            self.evidence_store,
            candidate_limit=self.settings.max_retrieval_candidates,
        )
        verifier = ClaimVerifier(self.evidence_store)
        graph = build_research_graph(
            store=self.evidence_store,
            retriever=retriever,
            verifier=verifier,
            provider=self.provider,
            groundedness_threshold=self.settings.groundedness_threshold,
            max_revisions=self.settings.max_revisions,
            emit=emitter,
        )
        initial: MosaicState = {
            "run_id": run_id,
            "request": request,
            "company": company,
            "data_snapshot_at": snapshot.isoformat(),
        }
        result = cast(MosaicState, graph.invoke(initial, {"recursion_limit": 64}))
        latency_ms = int((time.perf_counter() - started) * 1_000)
        report = self._build_report(result, latency_ms)
        self.run_store.save_report(report)
        return report

    def _build_report(self, state: MosaicState, latency_ms: int) -> ResearchReport:
        revision = state.get("revision_count", 0)
        verdicts = {
            item.claim_id: item
            for item in state.get("claim_verdicts", ())
            if item.revision == revision
        }
        memo = cast(MemoDraft, state["memo"])
        verified = tuple(
            VerifiedClaim(claim=claim, verification=verdicts[claim.claim_id])
            for claim in memo.claims
            if claim.claim_id in verdicts
        )
        status = (
            RunStatus.completed if state.get("final_outcome") == "completed" else RunStatus.partial
        )
        warnings = memo.warnings
        if status == RunStatus.partial:
            warnings += (
                "The groundedness gate did not pass; unsupported sections are explicitly marked.",
            )
        return ResearchReport(
            run_id=state["run_id"],
            status=status,
            company=state["company"],
            question=state["request"].question,
            data_snapshot_at=datetime.fromisoformat(state["data_snapshot_at"]),
            lean=memo.lean,
            confidence=memo.confidence,
            thesis=memo.thesis,
            sections=memo.sections,
            claims=verified,
            warnings=warnings,
            metrics=RunMetrics(
                groundedness=state.get("groundedness_score", 0),
                citation_coverage=state.get("citation_coverage", 0),
                revisions=revision,
                latency_ms=latency_ms,
                provider_calls=4 + revision + 1,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=Decimal(0),
            ),
            versions=RunVersion(
                graph="mosaic-graph-v1",
                prompts="deterministic-v1",
                retrieval="hybrid-rrf-v1",
                parser="filing-html-v1/companyfacts-v1",
                model_routes=self.provider.name,
            ),
        )


def build_default_service(settings: Settings | None = None) -> ResearchService:
    resolved_settings = settings or get_settings()
    return ResearchService(
        evidence_store=InMemoryEvidenceStore(),
        run_store=InMemoryRunStore(),
        resolver=StaticCompanyResolver(),
        provider=DeterministicModelProvider(),
        settings=resolved_settings,
    )
