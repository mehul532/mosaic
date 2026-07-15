"""Storage boundaries used by the core without binding it to PostgreSQL."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Protocol

from mosaic.domain.models import Company, Evidence, ResearchReport, RunEvent


class EvidenceStore(Protocol):
    def register_company(self, company: Company) -> None:
        """Persist or refresh the canonical company identity."""

    def upsert(self, records: Iterable[Evidence]) -> int:
        """Store records and return the number of inserted or changed records."""

    def link_source_artifact(self, source_id: str, object_key: str) -> None:
        """Attach immutable raw-object provenance to a normalized source."""

    def get(self, evidence_id: str) -> Evidence | None:
        """Return one evidence record."""

    def get_many(self, evidence_ids: Iterable[str]) -> list[Evidence]:
        """Return known records in input order."""

    def list_for_company(self, company_cik: str) -> list[Evidence]:
        """Return evidence belonging to a canonical CIK."""


class RunStore(Protocol):
    def begin_run(
        self,
        *,
        run_id: str,
        company: Company,
        question: str,
        data_snapshot_at: datetime,
        max_revisions: int,
        provider_name: str,
    ) -> None:
        """Create an idempotent running record before any events are emitted."""

    def next_event_sequence(self, run_id: str) -> int:
        """Return the next unused event sequence for a run."""

    def fail_run(self, run_id: str, detail: str) -> None:
        """Record a terminal execution failure without fabricating a report."""

    def save_report(self, report: ResearchReport) -> None:
        """Persist a terminal report."""

    def get_report(self, run_id: str) -> ResearchReport | None:
        """Return a terminal report."""

    def append_event(self, event: RunEvent) -> None:
        """Persist an ordered run event."""

    def list_events(self, run_id: str) -> list[RunEvent]:
        """Return events in sequence order."""
