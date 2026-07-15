"""Thread-safe deterministic stores for development and tests."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime
from threading import RLock

from mosaic.domain.identifiers import normalize_cik
from mosaic.domain.models import Company, Evidence, ResearchReport, RunEvent


class InMemoryEvidenceStore:
    def __init__(self, records: Iterable[Evidence] = ()) -> None:
        self._records: dict[str, Evidence] = {}
        self._lock = RLock()
        self.upsert(records)

    def register_company(self, company: Company) -> None:
        """The in-memory store does not need a separate company table."""

    def link_source_artifact(self, source_id: str, object_key: str) -> None:
        del source_id, object_key

    def upsert(self, records: Iterable[Evidence]) -> int:
        changed = 0
        with self._lock:
            for record in records:
                previous = self._records.get(record.evidence_id)
                if previous is None or _meaningful_body(previous) != _meaningful_body(record):
                    self._records[record.evidence_id] = record
                    changed += 1
        return changed

    def get(self, evidence_id: str) -> Evidence | None:
        with self._lock:
            return self._records.get(evidence_id)

    def get_many(self, evidence_ids: Iterable[str]) -> list[Evidence]:
        with self._lock:
            return [self._records[item] for item in evidence_ids if item in self._records]

    def list_for_company(self, company_cik: str) -> list[Evidence]:
        canonical = normalize_cik(company_cik)
        with self._lock:
            return sorted(
                (record for record in self._records.values() if record.company_cik == canonical),
                key=lambda record: record.evidence_id,
            )


class InMemoryRunStore:
    def __init__(self) -> None:
        self._reports: dict[str, ResearchReport] = {}
        self._events: dict[str, list[RunEvent]] = defaultdict(list)
        self._lock = RLock()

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
        del run_id, company, question, data_snapshot_at, max_revisions, provider_name

    def next_event_sequence(self, run_id: str) -> int:
        with self._lock:
            events = self._events.get(run_id, ())
            return max((event.sequence for event in events), default=-1) + 1

    def fail_run(self, run_id: str, detail: str) -> None:
        del run_id, detail

    def save_report(self, report: ResearchReport) -> None:
        with self._lock:
            self._reports[report.run_id] = report

    def get_report(self, run_id: str) -> ResearchReport | None:
        with self._lock:
            return self._reports.get(run_id)

    def append_event(self, event: RunEvent) -> None:
        with self._lock:
            events = self._events[event.run_id]
            if events and event.sequence <= events[-1].sequence:
                raise ValueError("run event sequence must be strictly increasing")
            events.append(event)

    def list_events(self, run_id: str) -> list[RunEvent]:
        with self._lock:
            return list(self._events.get(run_id, ()))


def _meaningful_body(record: Evidence) -> dict[str, object]:
    body = record.model_dump(mode="json")
    body.pop("created_at", None)
    source = body.get("source")
    if isinstance(source, dict):
        source.pop("retrieved_at", None)
    return body
