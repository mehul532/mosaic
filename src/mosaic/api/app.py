"""Versioned HTTP API for Mosaic research runs."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from mosaic import __version__
from mosaic.agents.service import ResearchService, UnknownTickerError, build_default_service
from mosaic.domain.models import HealthResponse, ResearchReport, ResearchRequest, RunEvent


def create_app(service: ResearchService | None = None) -> FastAPI:
    research_service = service or build_default_service()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        research_service.close()

    app = FastAPI(
        title="Mosaic Research API",
        version=__version__,
        description="Auditable, claim-verified public-equity research.",
        lifespan=lifespan,
    )
    if research_service.settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(research_service.settings.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["content-type"],
        )

    @app.get("/healthz", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(version=__version__)

    @app.post("/v1/research", response_model=ResearchReport)
    def create_research(request: ResearchRequest) -> ResearchReport:
        try:
            return research_service.run(request)
        except UnknownTickerError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/research/{run_id}", response_model=ResearchReport)
    def get_research(run_id: UUID) -> ResearchReport:
        report = research_service.run_store.get_report(str(run_id))
        if report is None:
            raise HTTPException(status_code=404, detail="research run not found")
        return report

    @app.get("/v1/research/{run_id}/events", response_model=list[RunEvent])
    def get_events(run_id: UUID) -> list[RunEvent]:
        if research_service.run_store.get_report(str(run_id)) is None:
            raise HTTPException(status_code=404, detail="research run not found")
        return research_service.run_store.list_events(str(run_id))

    return app
