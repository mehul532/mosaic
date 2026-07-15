"""Storage boundaries used by the core without binding it to PostgreSQL."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from mosaic.domain.models import Evidence, ResearchReport, RunEvent


class EvidenceStore(Protocol):
    def upsert(self, records: Iterable[Evidence]) -> int:
        """Store records and return the number of inserted or changed records."""

    def get(self, evidence_id: str) -> Evidence | None:
        """Return one evidence record."""

    def get_many(self, evidence_ids: Iterable[str]) -> list[Evidence]:
        """Return known records in input order."""

    def list_for_company(self, company_cik: str) -> list[Evidence]:
        """Return evidence belonging to a canonical CIK."""


class RunStore(Protocol):
    def save_report(self, report: ResearchReport) -> None:
        """Persist a terminal report."""

    def get_report(self, run_id: str) -> ResearchReport | None:
        """Return a terminal report."""

    def append_event(self, event: RunEvent) -> None:
        """Persist an ordered run event."""

    def list_events(self, run_id: str) -> list[RunEvent]:
        """Return events in sequence order."""
