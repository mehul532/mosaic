"""Idempotent orchestration from first-party SEC endpoints into typed evidence."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from mosaic.domain.models import Company, Evidence, FactEvidence
from mosaic.ingestion.filings import FilingParser
from mosaic.ingestion.xbrl import CompanyFactsNormalizer, canonical_company_facts_bytes
from mosaic.sources.sec import DATA_BASE_URL, SECClient, filing_document_url
from mosaic.storage.artifacts import ArtifactStore
from mosaic.storage.protocols import EvidenceStore


class FilingSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    accession: str
    filed_at: date
    form: str
    primary_document: str


class SECIngestionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    company: Company
    filings: tuple[FilingSelection, ...]
    filing_evidence_count: int = Field(ge=0)
    fact_evidence_count: int = Field(ge=0)
    stored_evidence_count: int = Field(ge=0)
    changed_evidence_count: int = Field(ge=0)
    artifact_keys: tuple[str, ...] = ()


class SECIngestionFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ticker: str
    error_type: str
    detail: str


class SECBatchIngestionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requested_tickers: tuple[str, ...]
    started_at: datetime
    completed_at: datetime
    results: tuple[SECIngestionResult, ...]
    failures: tuple[SECIngestionFailure, ...]


class SECIngestionService:
    def __init__(
        self,
        *,
        client: SECClient,
        store: EvidenceStore,
        filing_parser: FilingParser | None = None,
        facts_normalizer: CompanyFactsNormalizer | None = None,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self._client = client
        self._store = store
        self._filing_parser = filing_parser or FilingParser()
        self._facts_normalizer = facts_normalizer or CompanyFactsNormalizer()
        self._artifact_store = artifact_store

    async def ingest(
        self,
        ticker: str,
        *,
        forms: tuple[str, ...] = ("10-K", "10-Q"),
        limit_per_form: int = 3,
        fact_years: int = 5,
    ) -> SECIngestionResult:
        if limit_per_form < 1:
            raise ValueError("limit_per_form must be at least 1")
        if fact_years < 1:
            raise ValueError("fact_years must be at least 1")
        normalized_forms = tuple(dict.fromkeys(form.strip().upper() for form in forms))
        ticker_map = await self._client.fetch_ticker_map()
        company = ticker_map.get(ticker.strip().upper())
        if company is None:
            raise ValueError(f"{ticker.upper()} is not present in the SEC company ticker map")

        return await self._ingest_company(
            company,
            forms=normalized_forms,
            limit_per_form=limit_per_form,
            fact_years=fact_years,
        )

    async def ingest_batch(
        self,
        tickers: tuple[str, ...],
        *,
        forms: tuple[str, ...] = ("10-K", "10-Q"),
        limit_per_form: int = 3,
        fact_years: int = 5,
    ) -> SECBatchIngestionResult:
        """Ingest a de-duplicated basket while preserving per-company failures."""

        if limit_per_form < 1:
            raise ValueError("limit_per_form must be at least 1")
        if fact_years < 1:
            raise ValueError("fact_years must be at least 1")
        requested = tuple(
            dict.fromkeys(ticker.strip().upper() for ticker in tickers if ticker.strip())
        )
        if not requested:
            raise ValueError("at least one ticker is required")
        normalized_forms = tuple(dict.fromkeys(form.strip().upper() for form in forms))
        started_at = datetime.now(timezone.utc)
        ticker_map = await self._client.fetch_ticker_map()
        results: list[SECIngestionResult] = []
        failures: list[SECIngestionFailure] = []
        for ticker in requested:
            company = ticker_map.get(ticker)
            if company is None:
                failures.append(
                    SECIngestionFailure(
                        ticker=ticker,
                        error_type="UnknownTicker",
                        detail=f"{ticker} is not present in the SEC company ticker map",
                    )
                )
                continue
            try:
                result = await self._ingest_company(
                    company,
                    forms=normalized_forms,
                    limit_per_form=limit_per_form,
                    fact_years=fact_years,
                )
            except Exception as exc:
                failures.append(
                    SECIngestionFailure(
                        ticker=ticker,
                        error_type=type(exc).__name__,
                        detail=str(exc)[:2_000],
                    )
                )
            else:
                results.append(result)
        return SECBatchIngestionResult(
            requested_tickers=requested,
            started_at=started_at,
            completed_at=datetime.now(timezone.utc),
            results=tuple(results),
            failures=tuple(failures),
        )

    async def _ingest_company(
        self,
        company: Company,
        *,
        forms: tuple[str, ...],
        limit_per_form: int,
        fact_years: int,
    ) -> SECIngestionResult:

        submissions = await self._client.fetch_submissions(company.cik)
        selected = select_recent_filings(
            submissions,
            forms=forms,
            limit_per_form=limit_per_form,
        )
        facts_payload = await self._client.fetch_company_facts(company.cik)

        filing_evidence: list[Evidence] = []
        artifact_links: dict[str, str] = {}
        for filing in selected:
            source_url = filing_document_url(
                company.cik,
                filing.accession,
                filing.primary_document,
            )
            raw_document = await self._client.fetch_filing_document(
                company.cik,
                filing.accession,
                filing.primary_document,
            )
            parsed = self._filing_parser.parse(
                raw_document,
                company_cik=company.cik,
                source_url=source_url,
                accession=filing.accession,
                form=filing.form,
                filed_at=filing.filed_at,
            )
            filing_evidence.extend(parsed)
            if self._artifact_store is not None and parsed:
                stored = self._artifact_store.put(raw_document, media_type="text/html")
                artifact_links[parsed[0].source.source_id] = stored.object_key

        all_facts = self._facts_normalizer.normalize(
            facts_payload,
            source_url=(f"{DATA_BASE_URL}/api/xbrl/companyfacts/CIK{company.cik}.json"),
        )
        cutoff = datetime.now(timezone.utc).date() - timedelta(days=366 * fact_years)
        facts = [
            fact for fact in all_facts if _retain_fact(fact, forms=forms, filed_on_or_after=cutoff)
        ]
        if self._artifact_store is not None and facts:
            stored_facts = self._artifact_store.put(
                canonical_company_facts_bytes(facts_payload),
                media_type="application/json",
            )
            artifact_links[facts[0].source.source_id] = stored_facts.object_key
        evidence = [*filing_evidence, *facts]
        self._store.register_company(company)
        changed = self._store.upsert(evidence)
        for source_id, object_key in artifact_links.items():
            self._store.link_source_artifact(source_id, object_key)
        return SECIngestionResult(
            company=company,
            filings=tuple(selected),
            filing_evidence_count=len(filing_evidence),
            fact_evidence_count=len(facts),
            stored_evidence_count=len(evidence),
            changed_evidence_count=changed,
            artifact_keys=tuple(sorted(artifact_links.values())),
        )


def select_recent_filings(
    submissions: dict[str, Any],
    *,
    forms: tuple[str, ...],
    limit_per_form: int,
) -> list[FilingSelection]:
    recent = submissions.get("filings", {}).get("recent", {})
    if not isinstance(recent, dict):
        return []
    required_columns = ("accessionNumber", "filingDate", "form", "primaryDocument")
    columns = [recent.get(name) for name in required_columns]
    if not all(isinstance(column, list) for column in columns):
        return []

    allowed = set(forms)
    grouped: dict[str, list[FilingSelection]] = defaultdict(list)
    for accession, filed_raw, form_raw, document in zip(*columns, strict=False):
        form = str(form_raw).upper()
        if form not in allowed:
            continue
        try:
            selection = FilingSelection(
                accession=str(accession),
                filed_at=date.fromisoformat(str(filed_raw)),
                form=form,
                primary_document=str(document),
            )
        except ValueError:
            continue
        grouped[form].append(selection)

    selected: list[FilingSelection] = []
    for form in forms:
        ordered = sorted(
            grouped.get(form, ()),
            key=lambda item: (item.filed_at, item.accession),
            reverse=True,
        )
        selected.extend(ordered[:limit_per_form])
    return sorted(selected, key=lambda item: (item.filed_at, item.accession), reverse=True)


def _retain_fact(
    fact: FactEvidence,
    *,
    forms: tuple[str, ...],
    filed_on_or_after: date,
) -> bool:
    return bool(
        fact.source.form in forms
        and fact.source.filed_at is not None
        and fact.source.filed_at >= filed_on_or_after
    )
