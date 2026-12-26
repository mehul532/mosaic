# Implementation status

This file separates what exists in the repository today from the longer
operational work in the 10–12 week roadmap. It prevents scaffold completion or
synthetic smoke scores from being presented as production results.

## Implemented and verified

- Versioned Pydantic evidence, claim, report, run, and API contracts.
- Stable content-derived ids and canonical 10-digit CIK handling.
- Rate-aware SEC client with required contact identity, retries, a hard
  10-request/second ceiling, and path-traversal rejection.
- Section-aware filing HTML normalization, table preservation, and Company
  Facts XBRL normalization retaining unit, period, accession, form, and frame.
- Decimal calculation registry with evidence-preserving growth and margin
  formulas. The research workflow does not call it yet.
- Credential-free hybrid retrieval baseline exposing lexical, dense, RRF, and
  reranker scores/ranks.
- Typed claim verification for citation presence, company boundary, structured
  numeric values, exact quotes, word-overlap support for prose, and analysis
  labels. The claims are the writer's own structured list: no step extracts
  claims from prose, so the thesis is not checked. The README lists what the
  checks miss.
- Real LangGraph `StateGraph` with four parallel specialists, atomic claim fan-
  out, verdict aggregation, and a revision cap (`MOSAIC_MAX_REVISIONS`, three by
  default).
- FastAPI health, create-run, result, and run-event endpoints with explicit
  browser-origin allowlisting.
- Deterministic eval runner, retrieval/verifier metrics, CI smoke manifest, and
  a GitHub Actions backend/frontend gate.
- PostgreSQL 16 + pgvector schema for immutable artifacts, hybrid evidence,
  runs, events, and calibration predictions.
- Durable PostgreSQL repositories for canonical companies, evidence, source
  metadata, research lifecycle, ordered events, and terminal reports.
- PostgreSQL-native full-text and pgvector candidate generation, reciprocal-
  rank fusion, metadata filtering, and reranking with exposed stage scores.
- Versioned embedding-model registry and resumable evidence-embedding store;
  exact model/company-filtered pgvector search prevents cross-model ANN mixing.
- Batch SEC basket ingestion with independent failure capture, idempotence-gated
  corpus snapshots, strict golden-case contracts, and source-level validation.
- Paired retrieval benchmark reporting Recall@k, MRR, ID context precision,
  multi-hop completeness, latency, coverage, per-slice results, and a
  predeclared candidate recommendation rule.
- Strictly allowlisted LangGraph PostgreSQL checkpoints keyed by research run,
  with the official checkpoint schema applied through `mosaic db-setup`.
- Idempotent SEC ingestion orchestration covering ticker resolution, recent
  10-K/10-Q selection, filing HTML, a five-year Company Facts window, and
  content-addressed compressed raw-artifact snapshots.
- Containerized durable API path, deterministic PostgreSQL demo seeding, and a
  real pgvector/checkpoint integration test in CI.
- Docker runtime for the API and a local Postgres/pgvector service definition.
- Responsive React analyst workbench with query input, four-lens memo, claim
  audit, evidence-method inspection, partial-result states, and local demo data.
- Private deployed frontend at
  `https://mosaic-equity-research.mehulgarg596.chatgpt.site`.

## Deliberately synthetic or local-only

- `evals/golden/claims_v1.json` is a synthetic claim set, written alongside the
  rules it tests.
- `demo_evidence()` and `evals/golden/smoke.jsonl` are synthetic fixtures. Their
  1.0 Recall@5/MRR result validates plumbing only and is not a quality claim.
- `DeterministicModelProvider`, `HashingEmbedder`, `LexicalCrossEncoder`, and
  `LexicalEntailmentVerifier` make the entire graph testable without credentials;
  they are baselines, not production model choices.
- The zero-config default API deliberately remains in-memory. Setting
  `MOSAIC_STORAGE_BACKEND=postgres` selects the durable repository, database
  hybrid retriever, dynamic company resolver, and Postgres checkpointer.
- The deployed frontend contains the verified demo and expects a separately
  deployed API through `NEXT_PUBLIC_MOSAIC_API_URL`. No Python API was published
  as part of the static frontend deployment.

## Remaining production work

1. Add conditional HTTP validators and polling to SEC ingestion. The
   ten-company batch has been run and frozen (`evals/snapshots`).
2. Replace the local artifact adapter with S3-compatible object storage for a
   multi-instance deployment and add retention/backup policy.
3. Improve retrieval: the pinned BGE-M3 comparison has been run and BGE-M3 was
   not promoted (`evals/benchmarks/embedding-v1-audit.md`). Reranker, NLI/QA,
   ASR, NER, tone, table-QA, and visual-document adapters remain unbenchmarked.
4. Add a production writer/critic model adapter, prompt registry, token/cost
   accounting, budget enforcement, JSONL/Langfuse traces, and cache versioning.
5. Create and human-review the planned 200–300 golden cases after the initial
   50-case, ten-company retrieval set, and measure the claim checker's
   false-pass rate on claims from real filings; `claims_v1.json` is synthetic.
   Check in an approved baseline diff before enabling merge blocks.
6. Add worker leases, convert synchronous API execution to a durable queue, stream real graph
   events to the UI, and deploy the Python service.
7. Return the cited passage, accession, and URL with each claim; a report now
   carries evidence ids only. Resume interrupted runs from their checkpoints; a
   repeated run id now starts the graph again.
8. Add licensed earnings-call/news providers, object storage, the MCP server,
   prediction-scoring worker, and filing-triggered calibration reports.
9. Run security/load tests, backup/restore drills, and deployment smoke tests.

## Claims that are safe to make now

- The repository contains a working bounded multi-agent graph and deterministic
  claim-verification vertical slice.
- The same vertical slice runs durably against PostgreSQL/pgvector with
  persisted events, reports, raw-source pointers, and graph checkpoints.
- The default test suite is credential-free and currently covers the happy
  path plus a real capped-revision partial-result path.
- The UI and API build successfully and the frontend is privately deployed.

Do not claim a 200–300-case golden set, production hallucination reduction,
processed earnings-call count, cost/report savings, or calibration performance
until those measurements exist and are reviewed.
