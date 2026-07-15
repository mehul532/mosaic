from __future__ import annotations

import httpx
import pytest

from mosaic.sources.sec import SECClient, SECIdentityError


def test_sec_client_requires_contact_email() -> None:
    with pytest.raises(SECIdentityError):
        SECClient(user_agent="anonymous bot")


@pytest.mark.asyncio
async def test_sec_client_declares_identity_and_normalizes_cik() -> None:
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(request.headers)
        assert request.url.path == "/submissions/CIK0000320193.json"
        return httpx.Response(200, json={"cik": "320193", "name": "Apple Inc."})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = SECClient(
            user_agent="Mosaic Test research@example.com",
            requests_per_second=10,
            client=http_client,
        )
        payload = await client.fetch_submissions("320193")

    assert payload["cik"] == "320193"
    assert seen_headers["user-agent"] == "Mosaic Test research@example.com"


@pytest.mark.asyncio
async def test_sec_filing_path_rejects_traversal() -> None:
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200))
    ) as http_client:
        client = SECClient(
            user_agent="Mosaic Test research@example.com",
            client=http_client,
        )
        with pytest.raises(Exception, match="basename"):
            await client.fetch_filing_document("320193", "0000320193-26-000001", "../secret.txt")
