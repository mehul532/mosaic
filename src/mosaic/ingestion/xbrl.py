"""Normalize SEC Company Facts without losing period, unit, or accession."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from mosaic.domain.identifiers import normalize_cik, stable_id
from mosaic.domain.models import FactEvidence, SourceRef


class CompanyFactsNormalizer:
    version = "companyfacts-v1"

    def normalize(
        self,
        payload: dict[str, Any],
        *,
        source_url: str,
        retrieved_at: datetime | None = None,
    ) -> list[FactEvidence]:
        canonical_cik = normalize_cik(payload.get("cik", ""))
        retrieved = retrieved_at or datetime.now(timezone.utc)
        canonical_payload = canonical_company_facts_bytes(payload)
        raw_digest = hashlib.sha256(canonical_payload).hexdigest()
        source = SourceRef(
            source_id=stable_id("src", source_url, raw_digest),
            source_url=source_url,
            retrieved_at=retrieved,
            content_sha256=raw_digest,
            parser_version=self.version,
        )
        results: dict[str, FactEvidence] = {}
        taxonomies = payload.get("facts", {})
        if not isinstance(taxonomies, dict):
            return []

        for taxonomy, concepts in taxonomies.items():
            if not isinstance(concepts, dict):
                continue
            for concept, concept_payload in concepts.items():
                if not isinstance(concept_payload, dict):
                    continue
                label = concept_payload.get("label")
                units = concept_payload.get("units", {})
                if not isinstance(units, dict):
                    continue
                for unit, records in units.items():
                    if not isinstance(records, list):
                        continue
                    for record in records:
                        fact = self._normalize_record(
                            canonical_cik=canonical_cik,
                            source=source,
                            taxonomy=str(taxonomy),
                            concept=str(concept),
                            label=str(label) if label else None,
                            unit=str(unit),
                            record=record,
                        )
                        if fact is not None:
                            results[fact.evidence_id] = fact
        return sorted(results.values(), key=lambda fact: fact.evidence_id)

    def _normalize_record(
        self,
        *,
        canonical_cik: str,
        source: SourceRef,
        taxonomy: str,
        concept: str,
        label: str | None,
        unit: str,
        record: Any,
    ) -> FactEvidence | None:
        if not isinstance(record, dict) or "val" not in record or "end" not in record:
            return None
        accession = str(record.get("accn", "")).strip()
        form = str(record.get("form", "")).strip()
        filed_raw = record.get("filed")
        if not accession or not form or not filed_raw:
            return None
        try:
            value = Decimal(str(record["val"]))
            period_end = date.fromisoformat(str(record["end"]))
            period_start = date.fromisoformat(str(record["start"])) if record.get("start") else None
            filed_at = date.fromisoformat(str(filed_raw))
        except (InvalidOperation, ValueError):
            return None
        evidence_id = stable_id(
            "fac",
            canonical_cik,
            taxonomy,
            concept,
            unit,
            period_start,
            period_end,
            accession,
            value,
        )
        fact_source = source.model_copy(
            update={"accession": accession, "form": form, "filed_at": filed_at}
        )
        return FactEvidence(
            evidence_id=evidence_id,
            company_cik=canonical_cik,
            source=fact_source,
            taxonomy=taxonomy,
            concept=concept,
            label=label,
            value=value,
            unit=unit,
            period_start=period_start,
            period_end=period_end,
            fiscal_year=_optional_int(record.get("fy")),
            fiscal_period=str(record["fp"]) if record.get("fp") else None,
            frame=str(record["frame"]) if record.get("frame") else None,
        )


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def canonical_company_facts_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
