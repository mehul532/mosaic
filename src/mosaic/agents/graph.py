"""Explicit, topology-testable LangGraph for research and claim verification."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, cast

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from mosaic.agents.providers import ModelProvider
from mosaic.agents.state import MosaicState
from mosaic.domain.identifiers import stable_id
from mosaic.domain.models import (
    EvidenceKind,
    ResearchTask,
    SpecialistLens,
)
from mosaic.retrieval.hybrid import Retriever
from mosaic.storage.protocols import EvidenceStore
from mosaic.verification.claims import ClaimVerifier, aggregate_verdicts

EventCallback = Callable[[str, str, str | None], None]


def build_research_graph(
    *,
    store: EvidenceStore,
    retriever: Retriever,
    verifier: ClaimVerifier,
    provider: ModelProvider,
    groundedness_threshold: float,
    max_revisions: int,
    emit: EventCallback | None = None,
    checkpointer: Any | None = None,
) -> Any:
    emit_event = emit or (lambda _node, _event, _detail: None)

    def validate(state: MosaicState) -> dict[str, Any]:
        if state["request"].ticker != state["company"].ticker:
            raise ValueError("request ticker does not match the resolved company")
        emit_event("validate", "completed", state["company"].cik)
        return {"revision_count": 0, "claim_verdicts": [], "agent_drafts": []}

    def plan(state: MosaicState) -> dict[str, Any]:
        tasks = [
            ResearchTask(
                task_id=stable_id("tsk", state["run_id"], lens.value, state["request"].question),
                lens=lens,
                question=state["request"].question,
                required_evidence_kinds=_lens_kinds(lens),
            )
            for lens in SpecialistLens
        ]
        emit_event("plan", "completed", f"{len(tasks)} tasks")
        return {"tasks": tasks}

    def retrieve(state: MosaicState) -> dict[str, Any]:
        hits = retriever.search(
            company_cik=state["company"].cik,
            query=state["request"].question,
            top_k=state["request"].top_k,
            as_of=state["request"].as_of,
        )
        emit_event("retrieve", "completed", f"{len(hits)} evidence hits")
        return {"retrieval_hits": hits, "evidence_ids": [hit.evidence_id for hit in hits]}

    def specialist(lens: SpecialistLens) -> Callable[[MosaicState], dict[str, Any]]:
        def run(state: MosaicState) -> dict[str, Any]:
            evidence = store.get_many(state.get("evidence_ids", ()))
            draft = provider.draft(
                run_id=state["run_id"],
                lens=lens,
                request=state["request"],
                evidence=evidence,
            )
            emit_event(lens.value, "completed", f"{len(draft.claims)} claims")
            return {"agent_drafts": [draft]}

        return run

    def writer(state: MosaicState) -> dict[str, Any]:
        current_revision = state.get("revision_count", 0)
        prior = [
            verdict
            for verdict in state.get("claim_verdicts", ())
            if verdict.revision < current_revision
        ]
        memo = provider.write(
            request=state["request"],
            drafts=state.get("agent_drafts", ()),
            prior_verdicts=prior,
            revision=current_revision,
        )
        emit_event("writer", "completed", f"revision {current_revision}; {len(memo.claims)} claims")
        return {"memo": memo}

    def extract_claims(state: MosaicState) -> dict[str, Any]:
        claims = list(state["memo"].claims)
        emit_event("extract_claims", "completed", f"{len(claims)} atomic claims")
        return {"claims": claims}

    def dispatch_claims(state: MosaicState) -> str | list[Send]:
        if not state.get("claims"):
            return "aggregate"
        return [
            Send(
                "verify_claim",
                {
                    "current_claim": claim,
                    "company": state["company"],
                    "revision_count": state.get("revision_count", 0),
                },
            )
            for claim in state["claims"]
        ]

    def verify_claim(state: MosaicState) -> dict[str, Any]:
        verdict = verifier.verify(
            state["current_claim"],
            company_cik=state["company"].cik,
            revision=state.get("revision_count", 0),
            company_names=(state["company"].name, state["company"].ticker),
        )
        emit_event("verify_claim", verdict.verdict.value, verdict.claim_id)
        return {"claim_verdicts": [verdict]}

    def aggregate(state: MosaicState) -> dict[str, Any]:
        revision = state.get("revision_count", 0)
        current_ids = {claim.claim_id for claim in state.get("claims", ())}
        verdicts = [
            verdict
            for verdict in state.get("claim_verdicts", ())
            if verdict.revision == revision and verdict.claim_id in current_ids
        ]
        groundedness, coverage = aggregate_verdicts(verdicts)
        emit_event("aggregate", "completed", f"groundedness={groundedness:.3f}")
        return {"groundedness_score": groundedness, "citation_coverage": coverage}

    def route_after_aggregate(state: MosaicState) -> Literal["revise", "finalize"]:
        passing = (
            bool(state.get("claims"))
            and state.get("groundedness_score", 0) >= groundedness_threshold
            and state.get("citation_coverage", 0) == 1
        )
        if passing or state.get("revision_count", 0) >= max_revisions:
            return "finalize"
        return "revise"

    def revise(state: MosaicState) -> dict[str, Any]:
        next_revision = state.get("revision_count", 0) + 1
        emit_event("revise", "started", f"revision {next_revision}")
        return {"revision_count": next_revision}

    def finalize(state: MosaicState) -> dict[str, Any]:
        passing = (
            bool(state.get("claims"))
            and state.get("groundedness_score", 0) >= groundedness_threshold
            and state.get("citation_coverage", 0) == 1
        )
        outcome = "completed" if passing else "partial"
        emit_event("finalize", outcome, None)
        return {"final_outcome": outcome}

    builder = StateGraph(MosaicState)
    builder.add_node("validate", validate)
    builder.add_node("plan", plan)
    builder.add_node("retrieve", retrieve)
    for lens in SpecialistLens:
        builder.add_node(lens.value, cast(Any, specialist(lens)))
    builder.add_node("writer", writer)
    builder.add_node("extract_claims", extract_claims)
    builder.add_node("verify_claim", verify_claim)
    builder.add_node("aggregate", aggregate)
    builder.add_node("revise", revise)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "validate")
    builder.add_edge("validate", "plan")
    builder.add_edge("plan", "retrieve")
    for lens in SpecialistLens:
        builder.add_edge("retrieve", lens.value)
        builder.add_edge(lens.value, "writer")
    builder.add_edge("writer", "extract_claims")
    builder.add_conditional_edges("extract_claims", dispatch_claims, ["verify_claim", "aggregate"])
    builder.add_edge("verify_claim", "aggregate")
    builder.add_conditional_edges(
        "aggregate", route_after_aggregate, {"revise": "revise", "finalize": "finalize"}
    )
    builder.add_edge("revise", "writer")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)


def graph_edges(graph: Any) -> set[tuple[str, str]]:
    """Expose topology for tests and architecture documentation."""

    drawable = graph.get_graph()
    return {(cast(str, edge.source), cast(str, edge.target)) for edge in drawable.edges}


def _lens_kinds(lens: SpecialistLens) -> tuple[EvidenceKind, ...]:
    if lens == SpecialistLens.fundamentals:
        return (EvidenceKind.fact, EvidenceKind.calculation, EvidenceKind.table)
    if lens == SpecialistLens.sentiment:
        return (EvidenceKind.audio, EvidenceKind.news, EvidenceKind.text)
    return (EvidenceKind.text, EvidenceKind.news, EvidenceKind.table)
