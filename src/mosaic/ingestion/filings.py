"""Section-aware SEC filing HTML normalization."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import date, datetime, timezone

from bs4 import BeautifulSoup, Tag

from mosaic.domain.identifiers import normalize_cik, stable_id
from mosaic.domain.models import SourceRef, TableEvidence, TextEvidence

ITEM_HEADING = re.compile(r"^\s*item\s+(\d+[a-z]?|[ivx]+)\s*[.:-]?\s*(.*)$", re.IGNORECASE)


class FilingParser:
    version = "filing-html-v1"

    def __init__(self, *, max_chunk_characters: int = 2_400) -> None:
        if max_chunk_characters < 400:
            raise ValueError("max_chunk_characters must be at least 400")
        self._max_chunk_characters = max_chunk_characters

    def parse(
        self,
        raw_html: bytes,
        *,
        company_cik: str | int,
        source_url: str,
        accession: str,
        form: str,
        filed_at: date,
        retrieved_at: datetime | None = None,
    ) -> list[TextEvidence | TableEvidence]:
        canonical_cik = normalize_cik(company_cik)
        retrieved = retrieved_at or datetime.now(timezone.utc)
        content_sha256 = hashlib.sha256(raw_html).hexdigest()
        source = SourceRef(
            source_id=stable_id("src", source_url, content_sha256),
            source_url=source_url,
            retrieved_at=retrieved,
            content_sha256=content_sha256,
            accession=accession,
            form=form,
            filed_at=filed_at,
            parser_version=self.version,
        )
        soup = BeautifulSoup(raw_html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        evidence: list[TextEvidence | TableEvidence] = []
        section_path: tuple[str, ...] = (form, "Preamble")
        paragraph_buffer: list[str] = []

        def flush_buffer() -> None:
            if not paragraph_buffer:
                return
            for chunk in self._split_paragraphs(paragraph_buffer):
                evidence_id = stable_id(
                    "txt",
                    source.source_id,
                    self.version,
                    section_path,
                    chunk,
                )
                evidence.append(
                    TextEvidence(
                        evidence_id=evidence_id,
                        company_cik=canonical_cik,
                        source=source,
                        text=chunk,
                        section_path=section_path,
                    )
                )
            paragraph_buffer.clear()

        body = soup.body or soup
        for element in body.find_all(["h1", "h2", "h3", "h4", "p", "div", "table"]):
            if _has_selected_ancestor(element):
                continue
            if element.name == "table":
                flush_buffer()
                parsed_table = _parse_table(element)
                if parsed_table is not None:
                    columns, rows = parsed_table
                    evidence_id = stable_id(
                        "tbl", source.source_id, self.version, section_path, columns, rows
                    )
                    evidence.append(
                        TableEvidence(
                            evidence_id=evidence_id,
                            company_cik=canonical_cik,
                            source=source,
                            columns=columns,
                            rows=rows,
                            section_path=section_path,
                        )
                    )
                continue

            text = _clean_text(element.get_text(" ", strip=True))
            if not text:
                continue
            heading_match = ITEM_HEADING.match(text)
            is_heading_tag = element.name in {"h1", "h2", "h3", "h4"}
            if heading_match or (is_heading_tag and len(text) <= 160):
                flush_buffer()
                heading = (
                    text
                    if not heading_match
                    else f"Item {heading_match.group(1).upper()} {heading_match.group(2)}".strip()
                )
                section_path = (form, heading)
            elif len(text) >= 30:
                paragraph_buffer.append(text)

        flush_buffer()
        return evidence

    def _split_paragraphs(self, paragraphs: Iterable[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_length = 0
        for paragraph in paragraphs:
            if current and current_length + len(paragraph) + 2 > self._max_chunk_characters:
                chunks.append("\n\n".join(current))
                current = []
                current_length = 0
            if len(paragraph) > self._max_chunk_characters:
                if current:
                    chunks.append("\n\n".join(current))
                    current = []
                    current_length = 0
                chunks.extend(_split_long_text(paragraph, self._max_chunk_characters))
                continue
            current.append(paragraph)
            current_length += len(paragraph) + 2
        if current:
            chunks.append("\n\n".join(current))
        return chunks


def _parse_table(table: Tag) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...]] | None:
    raw_rows = []
    for row in table.find_all("tr"):
        cells = tuple(
            _clean_text(cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"])
        )
        if any(cells):
            raw_rows.append(cells)
    if len(raw_rows) < 2:
        return None
    width = max(len(row) for row in raw_rows)
    normalized = [row + ("",) * (width - len(row)) for row in raw_rows]
    first_has_headers = bool(table.find("th"))
    columns = (
        normalized[0]
        if first_has_headers
        else tuple(f"column_{index + 1}" for index in range(width))
    )
    rows = normalized[1:] if first_has_headers else normalized
    return columns, tuple(rows)


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _has_selected_ancestor(element: Tag) -> bool:
    return any(parent.name in {"p", "table", "h1", "h2", "h3", "h4"} for parent in element.parents)


def _split_long_text(text: str, limit: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > limit:
            chunks.append(current)
            current = ""
        if len(sentence) > limit:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                sentence[index : index + limit] for index in range(0, len(sentence), limit)
            )
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks
