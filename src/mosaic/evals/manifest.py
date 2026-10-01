"""Corpus snapshots and source-level golden-manifest validation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from mosaic.domain.models import Evidence, FactEvidence
from mosaic.evals.contracts import QuestionType, RetrievalEvalCase
from mosaic.storage.postgres import PostgresDatabase

_EVIDENCE_ADAPTER: TypeAdapter[Evidence] = TypeAdapter(Evidence)


def _distribution(single_fact: int, multi_hop: int, adversarial: int) -> dict[QuestionType, int]:
    return {
        QuestionType.single_fact: single_fact,
        QuestionType.multi_hop: multi_hop,
        QuestionType.structured_xbrl: 1,
        QuestionType.adversarial: adversarial,
    }


RETRIEVAL_V1_DISTRIBUTION: dict[str, dict[QuestionType, int]] = {
    "AAPL": _distribution(2, 1, 1),
    "BDX": _distribution(2, 1, 1),
    "STZ": _distribution(2, 1, 1),
    "NKE": _distribution(2, 1, 1),
    "CVS": _distribution(2, 2, 0),
    "LYB": _distribution(2, 2, 0),
    "ISRG": _distribution(2, 1, 1),
    "ROK": _distribution(2, 1, 1),
    "TER": _distribution(2, 2, 0),
    "SYM": _distribution(1, 2, 1),
}


class SnapshotCompany(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ticker: str
    company_cik: str
    name: str
    evidence_count: int = Field(ge=0)
    evidence_digest: str = Field(min_length=64, max_length=64)


class SnapshotSource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    company_cik: str
    accession: str | None = None
    form: str | None = None
    filed_at: date | None = None
    content_sha256: str = Field(min_length=64, max_length=64)
    parser_version: str | None = None
    evidence_count: int = Field(ge=0)


class CorpusSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    snapshot_id: str
    created_at: datetime
    tickers: tuple[str, ...]
    companies: tuple[SnapshotCompany, ...]
    sources: tuple[SnapshotSource, ...]


class ManifestValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    cases: int = Field(ge=0)
    issues: tuple[str, ...]


def build_corpus_snapshot(database: PostgresDatabase, tickers: tuple[str, ...]) -> CorpusSnapshot:
    requested = tuple(dict.fromkeys(ticker.strip().upper() for ticker in tickers if ticker.strip()))
    if not requested:
        raise ValueError("at least one ticker is required")
    with database.pool.connection() as connection:
        company_rows = connection.execute(
            """
            SELECT cik, ticker, name FROM companies
            WHERE upper(ticker) = ANY(%s)
            ORDER BY upper(ticker)
            """,
            (list(requested),),
        ).fetchall()
        found = {str(row["ticker"]).upper() for row in company_rows}
        missing = sorted(set(requested) - found)
        if missing:
            detail = ", ".join(missing)
            raise ValueError(f"snapshot companies are missing from the corpus: {detail}")
        companies: list[SnapshotCompany] = []
        for row in company_rows:
            evidence_rows = connection.execute(
                "SELECT evidence_id FROM evidence WHERE company_cik = %s ORDER BY evidence_id",
                (row["cik"],),
            ).fetchall()
            identifiers = [str(item["evidence_id"]) for item in evidence_rows]
            digest = hashlib.sha256("\n".join(identifiers).encode()).hexdigest()
            companies.append(
                SnapshotCompany(
                    ticker=str(row["ticker"]).upper(),
                    company_cik=str(row["cik"]),
                    name=str(row["name"]),
                    evidence_count=len(identifiers),
                    evidence_digest=digest,
                )
            )
        source_rows = connection.execute(
            """
            SELECT
                source.source_id, source.company_cik, source.accession, source.form,
                source.filed_at, source.content_sha256, source.parser_version,
                count(evidence.evidence_id) AS evidence_count
            FROM source_artifacts AS source
            JOIN companies ON companies.cik = source.company_cik
            LEFT JOIN evidence ON evidence.source_id = source.source_id
            WHERE upper(companies.ticker) = ANY(%s)
            GROUP BY source.source_id
            ORDER BY source.company_cik, source.filed_at, source.source_id
            """,
            (list(requested),),
        ).fetchall()
    sources = tuple(
        SnapshotSource(
            source_id=str(row["source_id"]),
            company_cik=str(row["company_cik"]),
            accession=str(row["accession"]) if row["accession"] else None,
            form=str(row["form"]) if row["form"] else None,
            filed_at=row["filed_at"],
            content_sha256=str(row["content_sha256"]),
            parser_version=str(row["parser_version"]) if row["parser_version"] else None,
            evidence_count=int(row["evidence_count"]),
        )
        for row in source_rows
    )
    stable_payload = {
        "tickers": requested,
        "companies": [company.model_dump(mode="json") for company in companies],
        "sources": [source.model_dump(mode="json") for source in sources],
    }
    digest = hashlib.sha256(
        json.dumps(stable_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return CorpusSnapshot(
        snapshot_id=f"snp_{digest[:24]}",
        created_at=datetime.now(timezone.utc),
        tickers=requested,
        companies=tuple(companies),
        sources=sources,
    )


def write_snapshot(snapshot: CorpusSnapshot, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")


def load_snapshot(path: Path) -> CorpusSnapshot:
    return CorpusSnapshot.model_validate_json(path.read_text(encoding="utf-8"))


def validate_retrieval_manifest(
    cases: list[RetrievalEvalCase],
    *,
    database: PostgresDatabase,
    snapshot: CorpusSnapshot,
    enforce_distribution: bool = True,
) -> ManifestValidationReport:
    issues: list[str] = []
    if not cases:
        return ManifestValidationReport(valid=False, cases=0, issues=("manifest is empty",))
    if any(case.snapshot_id != snapshot.snapshot_id for case in cases):
        issues.append("one or more cases do not reference the supplied snapshot")
    company_by_ticker = {company.ticker: company for company in snapshot.companies}
    for case in cases:
        snapshot_company = company_by_ticker.get(case.ticker)
        if snapshot_company is None or snapshot_company.company_cik != case.company_cik:
            issues.append(f"{case.case_id}: ticker/CIK does not match the frozen snapshot")
    current = build_corpus_snapshot(database, snapshot.tickers)
    if current.snapshot_id != snapshot.snapshot_id:
        issues.append("database corpus has drifted from the frozen snapshot")
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        issues.append("case ids must be unique")
    normalized_questions = [(case.company_cik, case.question.casefold().strip()) for case in cases]
    if len(normalized_questions) != len(set(normalized_questions)):
        issues.append("questions must be unique within a company")
    if enforce_distribution:
        if set(snapshot.tickers) != set(RETRIEVAL_V1_DISTRIBUTION):
            issues.append("snapshot ticker basket does not match retrieval_v1")
        actual = Counter((case.ticker, case.question_type) for case in cases)
        expected = {
            (ticker, question_type): count
            for ticker, distribution in RETRIEVAL_V1_DISTRIBUTION.items()
            for question_type, count in distribution.items()
        }
        if actual != Counter(expected):
            issues.append("case distribution does not match retrieval_v1")

    evidence_ids = sorted({item for case in cases for item in case.gold_evidence_ids})
    with database.pool.connection() as connection:
        rows = connection.execute(
            "SELECT evidence_id, company_cik, body FROM evidence WHERE evidence_id = ANY(%s)",
            (evidence_ids,),
        ).fetchall()
    evidence_by_id = {
        str(row["evidence_id"]): _EVIDENCE_ADAPTER.validate_python(row["body"]) for row in rows
    }
    missing = sorted(set(evidence_ids) - set(evidence_by_id))
    if missing:
        issues.append(f"missing evidence ids: {', '.join(missing[:10])}")
    for case in cases:
        for citation in case.citations:
            evidence = evidence_by_id.get(citation.evidence_id)
            if evidence is None:
                continue
            if evidence.company_cik != case.company_cik:
                issues.append(f"{case.case_id}: citation crosses the company boundary")
            source = evidence.source
            expected_source = (
                source.source_id,
                source.accession,
                source.form,
                source.filed_at,
                tuple(getattr(evidence, "section_path", ())),
                getattr(evidence, "page", None),
            )
            supplied_source = (
                citation.source_id,
                citation.accession,
                citation.form,
                citation.filed_at,
                citation.section_path,
                citation.page,
            )
            if supplied_source != expected_source:
                issues.append(f"{case.case_id}: citation metadata does not match stored evidence")
        if case.structured_fact is not None:
            evidence = evidence_by_id.get(case.structured_fact.evidence_id)
            if not isinstance(evidence, FactEvidence):
                issues.append(f"{case.case_id}: structured reference is not FactEvidence")
            elif (
                evidence.taxonomy,
                evidence.concept,
                evidence.value,
                evidence.unit,
                evidence.period_end,
                evidence.fiscal_period,
            ) != (
                case.structured_fact.taxonomy,
                case.structured_fact.concept,
                case.structured_fact.value,
                case.structured_fact.unit,
                case.structured_fact.period_end,
                case.structured_fact.fiscal_period,
            ):
                issues.append(f"{case.case_id}: structured fact does not match stored evidence")
        if case.question_type == QuestionType.multi_hop:
            locators = {(citation.accession, citation.section_path) for citation in case.citations}
            if len(locators) < 2:
                issues.append(f"{case.case_id}: multi-hop citations are not independently located")
    return ManifestValidationReport(valid=not issues, cases=len(cases), issues=tuple(issues))
