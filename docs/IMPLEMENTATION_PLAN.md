# Mosaic executable implementation plan

This plan is dependency-ordered. A phase is complete only when its acceptance
criteria pass; elapsed-week labels are planning estimates, not status claims.

## Phase 0 — contracts and foundations

### Deliverables

- Python package, FastAPI service, CLI, configuration, structured logging.
- Versioned domain/API schemas for companies, sources, evidence, claims, runs,
  and reports.
- PostgreSQL/pgvector schema plus an in-memory repository for deterministic CI.
- SEC client with declared identity, rate limiting, retries, and fixture tests.
- Docker and GitHub Actions scaffolding.

### Acceptance criteria

- `make check` passes without API keys or network access.
- `/healthz` and `/v1/research` validate against the documented schema.
- SEC fixtures resolve a ticker/CIK, parse a filing, and normalize XBRL facts
  idempotently.
- Every stored evidence record has a stable id and complete provenance.

## Phase 1 — ingestion, hybrid retrieval, and single-agent QA

### Deliverables

- Submissions, filing HTML, and Company Facts ingestion with incremental hashes.
- Section-aware filing parser and table-preserving artifacts.
- Postgres full-text + pgvector candidate generation, reciprocal-rank fusion,
  metadata filtering, and pluggable cross-encoder reranking.
- Deterministic calculation registry for common fundamentals.
- Cited single-agent answer path and 50–100 reviewed eval examples.

### Acceptance criteria

- Reingesting an unchanged accession performs zero re-embedding writes.
- Retrieval exposes lexical, dense, fused, and reranked ranks in traces.
- Numeric fixture questions select the correct concept, period, unit, and value.
- Baseline Recall@k/MRR/context precision and citation accuracy are reproducible.

## Phase 2 — bounded multi-agent graph and enrichment

### Deliverables

- Typed LangGraph planner, four parallel specialists, writer, atomic claim
  extractor, typed verification fan-out, aggregator, and bounded revise edge.
- Deterministic local model provider plus one production LLM adapter.
- Lazy Hugging Face adapters for ASR, NER, tone, reranking, extractive QA/NLI,
  table QA, and document retrieval.
- 200–300 reviewed examples across 15–20 companies and all question types.

### Acceptance criteria

- Graph topology test proves the only cycle is verifier-to-writer and is capped
  at three revisions.
- A deliberately unsupported claim is removed or marked insufficient evidence.
- Specialists execute concurrently and preserve isolated outputs.
- Claim-verifier false-pass rate is reported by claim type.

## Phase 3 — evaluation and LLMOps hardening

### Deliverables

- Versioned prompts/model routes, JSONL and Langfuse trace exporters.
- Per-run call/token/cost/latency budgets and cache versioning.
- Paired baseline comparison with machine-readable and Markdown reports.
- CI smoke gate and a full scheduled eval workflow.
- Durable queue/checkpoint path and retry/dead-letter policy.

### Acceptance criteria

- A prompt or retrieval change generates a baseline diff.
- CI fails on configured regressions and explains which cases regressed.
- Traces join API request, graph nodes, retrieval hits, verifier verdicts, and
  final report without recording secrets.
- Interrupted runs resume without repeating completed graph supersteps.

## Phase 4 — product surface and calibration

### Deliverables

- React UI for request creation, streaming run progress, memo, claim/evidence
  inspection, insufficiency states, and eval dashboard.
- MCP server exposing typed retrieval, calculation, and research tools.
- Prediction ledger and filing-triggered calibration worker.
- Deployment runbook, demo fixtures, architecture diagram, and demo script.

### Acceptance criteria

- A user can navigate from any memo claim to its exact source span or fact.
- A real refusal/partial-result scenario is present in the demo fixture.
- Calibration reports score only predeclared prediction rules and horizons.
- The deployed service passes smoke, contract, migration, and eval checks.

## Implementation order within this repository

1. Lock domain contracts and configuration.
2. Build repository and source adapters against deterministic fixtures.
3. Implement parsing, facts, calculation, retrieval, and reranking as separately
   testable components.
4. Implement claim verification before the writer graph so the safety gate is a
   real dependency, not a late wrapper.
5. Assemble and topology-test the LangGraph workflow.
6. Expose API/CLI run paths and event records.
7. Add eval manifests, metrics, baselines, and CI gating.
8. Add production adapters, persistence, UI, and optional MCP/calibration.

## Definition of done for every task

- Typed public boundary and migration impact documented.
- Unit tests plus a representative failure-path test.
- No network or paid credential required for the default test suite.
- Trace fields and cost/latency behavior accounted for.
- Eval impact stated; baseline updated only with an explicit rationale.
- User-facing and operator documentation updated.

## Initial work packages

| ID | Work package | Depends on | Verification |
| --- | --- | --- | --- |
| FND-001 | Package/config/logging scaffold | — | import, config, CLI tests |
| DOM-001 | Evidence/claim/report contracts | FND-001 | schema snapshots, validation tests |
| SEC-001 | Rate-aware SEC client | DOM-001 | mocked HTTP and limiter tests |
| ING-001 | Filing parser and stable chunks | SEC-001 | HTML fixtures, idempotency tests |
| XBRL-001 | Company Facts normalization | SEC-001 | period/unit/accession fixtures |
| RET-001 | In-memory hybrid baseline | ING-001 | Recall@k/MRR fixture tests |
| VER-001 | Typed claim verifier | DOM-001, XBRL-001 | supported/contradicted/unknown tests |
| AGT-001 | Bounded LangGraph workflow | RET-001, VER-001 | topology and refusal tests |
| API-001 | Research and health endpoints | AGT-001 | ASGI contract tests |
| EVA-001 | Eval runner and regression gate | RET-001, VER-001, AGT-001 | deterministic baseline diff |
| PG-001 | Postgres/pgvector repository | DOM-001 | migration and integration tests |
| OPS-001 | Docker/CI/runbooks | API-001, EVA-001, PG-001 | container smoke and CI checks |

## Completed work packages as of 2026-07-16

`FND-001`, `DOM-001`, `SEC-001`, `ING-001`, `XBRL-001`, `RET-001`, `VER-001`,
`AGT-001`, `API-001`, `EVA-001`, and `PG-001` have executable implementations
and tests. `OPS-001` has a local container and CI path; external API deployment,
production monitoring, backup/restore, and load evidence remain open.
