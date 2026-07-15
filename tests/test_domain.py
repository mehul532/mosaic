from __future__ import annotations

import pytest

from mosaic.domain.identifiers import normalize_cik, stable_id
from mosaic.domain.models import Company, ResearchRequest


def test_cik_is_canonical_and_ticker_is_uppercase() -> None:
    company = Company(cik=320193, ticker="aapl", name="Apple Inc.")
    assert company.cik == "0000320193"
    assert company.ticker == "AAPL"


def test_invalid_cik_is_rejected() -> None:
    with pytest.raises(ValueError):
        normalize_cik("not-a-cik")


def test_stable_id_is_order_independent_for_mappings() -> None:
    assert stable_id("x", {"a": 1, "b": 2}) == stable_id("x", {"b": 2, "a": 1})


def test_research_request_rejects_short_question() -> None:
    with pytest.raises(ValueError):
        ResearchRequest(ticker="AAPL", question="why?")
