# Mosaic architecture

Status: accepted for implementation  
Last updated: 2026-07-16

This is the target design. [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md)
says which parts exist.

## 1. Goals and invariants

Mosaic produces an auditable equity-research memo from public information. It is
not a stock-price predictor, an autonomous trading system, or a source of
material non-public information.

The system is designed around six invariants:

1. **Every externally checkable memo claim has evidence.** A claim without an
   evidence pointer is unsupported, even when it happens to be true.
2. **Numbers come from structured facts when structured facts exist.** XBRL
   facts and deterministic calculations are authoritative for reported
   financial metrics; prose retrieval is supporting context.
3. **Provenance is immutable.** Source documents, normalized artifacts, chunks,
   facts, prompts, model versions, and run configuration are versioned.
4. **The agent graph is bounded.** A run may revise a memo at most three times.
   It then returns a partial result with explicit insufficiency markers.
5. **Model output never silently changes system state.** Pydantic/JSON Schema
   validates every boundary, and tools mediate all retrieval and calculation.
6. **The core is runnable without paid credentials.** Deterministic providers
   support local development and CI; production model adapters are optional.

## 2. Refined system boundary

```mermaid
flowchart LR
    S["Public sources"] --> I["Ingestion and normalization"]
    I --> A["Immutable artifacts"]
    A --> E["Enrichment workers"]
    E --> C["Evidence store"]
    Q["Research request"] --> G["Bounded LangGraph workflow"]
    C --> R["Typed retrieval tools"]
    R --> G
    G --> V["Claim verification pipeline"]
    V --> G
    G --> M["Cited memo or explicit partial memo"]
    G --> O["Traces, costs, latency, eval samples"]
    M --> K["Calibration ledger"]
```

Mosaic has five deployable concerns, but starts as a modular monolith:

- `api`: request validation, run lifecycle, result and event endpoints.
- `worker`: ingestion, enrichment, research runs, and later calibration jobs.
- `postgres`: metadata, lexical search, vectors, facts, checkpoints, run state.
- `object storage`: raw filings, audio, transcripts, and rendered page images.
- `web`: a thin React client that consumes only the versioned API contract.

The monolith boundary keeps a solo build operable. Modules communicate through
typed interfaces so ingestion and workers can be split into services when load
requires it.

## 3. Data and provenance model

### 3.1 Canonical identifiers

- Company: zero-padded 10-digit SEC CIK; ticker is an alias, never the key.
- Filing: SEC accession number.
- Source artifact: `sha256(raw_bytes)` plus source URL and retrieval timestamp.
- Chunk: hash of artifact id, parser version, section path, page/span, and text.
- XBRL fact: CIK, taxonomy, concept, unit, period, frame, accession, and value.
- Research run: UUID plus a frozen `data_snapshot_at` timestamp.
- Evidence: stable `evidence_id` referencing a chunk, fact, audio segment, news
  item, or deterministic calculation.

Raw artifacts are append-only. Reprocessing creates new normalized versions;
it does not mutate evidence previously cited by a memo. Amendments are new
filings and remain distinguishable from the filing they amend.

### 3.2 Evidence union

All agents consume a common `Evidence` contract with source-specific payloads:

- `TextEvidence`: exact quote, section path, page/span, accession, source URL.
- `FactEvidence`: concept, value, unit, start/end/instant, fiscal period, form.
- `AudioEvidence`: transcript span with start/end seconds and media URL.
- `NewsEvidence`: publisher, headline, published time, URL, licensed excerpt.
- `CalculationEvidence`: formula, inputs (other evidence ids), and result.

This prevents flattened financial tables and lets the verifier dispatch by
claim type.

## 4. Ingestion and enrichment

### 4.1 SEC path

The first-party path is:

1. Resolve ticker to CIK from the SEC-maintained mapping.
2. Poll Submissions JSON for new accessions.
3. Fetch the primary filing document and selected exhibits.
4. Fetch Company Facts XBRL and retain accession/period/unit dimensions.
5. Store raw bytes, content hashes, HTTP metadata, and parser version.
6. Parse filing structure into section-aware chunks; never use only fixed token
   windows. Tables remain typed objects and may also get a text rendering solely
   for discovery.
7. Embed only new chunk hashes and upsert metadata indexes idempotently.

The client requires a descriptive `User-Agent`, uses conditional requests,
retries only transient failures with jitter, and enforces an aggregate ceiling
below the SEC's published 10 requests/second limit.

### 4.2 Earnings calls and news

Provider adapters isolate licensing and availability changes. Stored metadata
must record whether text was provider-supplied or ASR-generated. ASR segments
retain timestamps and model revision. News storage is limited to metadata and
licensed excerpts unless the selected provider grants full-text storage.

### 4.3 Hugging Face workloads

Models are configuration, not domain logic. Production defaults are selected by
an eval on Mosaic's own corpus and pinned to a model revision. Initial candidate
families are BGE-M3 for embeddings and BGE rerankers for cross-encoding. ASR,
NER, tone, document QA, table QA, and NLI/extractive QA load behind lazy provider
interfaces so API startup does not require every model or a GPU.

## 5. Retrieval and numeric reasoning

Retrieval is a plan of typed subqueries, not one vector query:

- Text: PostgreSQL full-text search plus pgvector dense search, metadata filters,
  reciprocal-rank fusion, then cross-encoder reranking.
- Facts: deterministic SQL over XBRL dimensions. Ambiguous units or periods are
  returned as ambiguity, not guessed.
- Visual exhibits: page/region retrieval with OCR and layout metadata.
- Audio: transcript segment retrieval with timestamp-preserving neighbors.

Dense and lexical candidate lists are logged separately. Retrieval returns a
small evidence envelope and stable ids; full source content stays in the store.
This keeps LangGraph checkpoints small and makes retrieval evaluation possible.

Evidence ingestion and embedding materialization are separate operations.
`embedding_models` pins provider, model id, revision, dimensions, normalization,
and encoding configuration; `evidence_embeddings` keys each vector by both
model space and evidence id and records the source-text hash. Benchmark queries
perform exact cosine search after company and model filtering so an approximate
mixed-model index cannot contaminate model selection. Once an embedding winner
is approved, it may receive its own partial HNSW index for serving.

Derived metrics use a calculation registry. Each formula names its concepts,
period selection rule, unit rule, and rounding policy. Calculations emit
`CalculationEvidence`; an LLM may request a calculation but may not perform the
authoritative arithmetic in prose.

## 6. Bounded orchestration

```mermaid
flowchart TD
    A["Validate company and request"] --> B["Plan typed research tasks"]
    B --> C["Retrieve and rerank evidence"]
    C --> D1["Fundamentals specialist"]
    C --> D2["Bull-case specialist"]
    C --> D3["Bear-case specialist"]
    C --> D4["Sentiment specialist"]
    D1 --> E["Writer"]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> F["Extract atomic claims"]
    F --> G["Verify claims in parallel"]
    G --> H["Aggregate verdicts"]
    H -->|"pass"| J["Finalize"]
    H -->|"fail and revisions < 3"| E
    H -->|"fail and revisions = 3"| K["Finalize partial memo"]
```

LangGraph's `StateGraph` owns the transitions. Parallel specialists and claim
checks use reducers; a Postgres checkpointer enables resume. The state contains
ids and compact outputs, not full documents. Each run freezes graph, prompt,
model, retrieval, parser, and data-snapshot versions.

The original single critic is deliberately decomposed:

1. Extract atomic claims and classify them as numeric, quote, factual,
   comparative, forecast/opinion, or synthesis.
2. Resolve every citation pointer and reject missing or cross-company evidence.
3. Run deterministic checks for quotes, dates, periods, units, and XBRL values.
4. Run NLI/semantic entailment for prose claims and require the supporting span.
5. Aggregate per-claim verdicts into coverage and groundedness scores.

Extractive QA can locate a span but cannot by itself prove entailment or catch
negation. A claim passes only when the verifier appropriate to its type passes.
Forward-looking opinions are labeled as analysis and must cite their premises;
they are not mislabeled as verified facts.

## 7. Output contract and failure policy

The API returns a versioned `ResearchReport` with:

- thesis and lean (bull, neutral, bear) with confidence;
- fundamentals, catalysts, risks, sentiment, and valuation sections;
- atomic claims with evidence ids and verification verdicts;
- 2–3 falsifiable predictions with horizon and measurement rule;
- run metadata, groundedness, coverage, cost, and latency;
- explicit warnings and insufficiency markers.

Hard failures stop the run: unknown CIK, invalid request, unavailable mandatory
source, corrupt contract, or evidence crossing company boundaries. Recoverable
model/provider failures are retried within policy. After three failed revisions,
unsupported claims are removed or marked `insufficient_evidence`; they are never
silently included as fact.

## 8. Evaluation design

The eval harness has independent datasets and metrics:

| Layer | Primary measures | Gate behavior |
| --- | --- | --- |
| Parsing | section/table boundary accuracy, provenance completeness | zero missing required provenance |
| Retrieval | Recall@k, MRR, ID context precision, all-required@k | compare dense, lexical, fused, reranked stages |
| Facts | exact concept/period/unit match, calculation accuracy | exact match for gold numeric cases |
| Verification | precision/recall/F1 by verdict and claim type | prioritize low false-pass rate |
| Generation | claim coverage, groundedness, citation accuracy, relevance | paired regression against approved baseline |
| System | success rate, revisions, p50/p95 latency, cost/report | budgets are tracked and enforced separately |

The golden set is source-controlled as manifests containing question, snapshot,
gold evidence ids, copied source locators, acceptable answers, question type,
and reviewer status. Machine source verification and human approval are
separate states. LLM-generated examples are never admitted to an approved set
without human verification. CI uses a small deterministic smoke set; scheduled
or manually approved jobs run the full model-backed suite. Baseline changes
require a checked-in diff and rationale.

## 9. Observability, security, and compliance

- OpenTelemetry-style run/span ids join API, graph, retrieval, model, and DB logs.
- Local JSONL traces are the credential-free default; Langfuse is an adapter.
- Prompt/model inputs are redacted according to source license and retention
  policy. Secrets are never placed in graph state, prompts, or trace attributes.
- Per-run budgets cap tokens, provider calls, retrieval candidates, concurrency,
  wall time, and revisions.
- Source allowlists, SSRF-safe fetchers, content-size limits, and MIME validation
  protect ingestion.
- Output includes an informational-research disclaimer and provenance, but the
  stronger control is factual: the system only uses recorded public sources.

## 10. Deployment and scaling decisions

The reference deployment uses Docker, FastAPI, a worker process, PostgreSQL with
pgvector, and S3-compatible object storage. A managed queue may replace the
initial database-backed job lease when concurrent load warrants it.

Scale by measured bottleneck:

- partition by CIK/sector only after index/filter metrics justify it;
- batch embeddings and ASR on separate GPU workers;
- use content hashes for incremental indexing and cache invalidation;
- key caches by company, data snapshot, filters, prompt/model version, and source
  license so results cannot leak across companies or stale snapshots;
- apply admission control and per-provider concurrency limits at the worker.

## 11. Rejected or deferred choices

- **One generic `retrieved_chunks` list:** rejected because facts, tables, audio,
  and licensed news require different semantics.
- **An LLM-only critic:** rejected because it is hard to audit and can agree with
  its own hallucination.
- **Flattening XBRL into text:** rejected for numeric correctness.
- **A semantic cache keyed only by query:** rejected due to stale and cross-
  company answers.
- **Microservices in phase 0:** deferred; they add operational cost before load
  or ownership boundaries justify them.
- **Price prediction/backtesting claims:** out of scope. Calibration measures
  whether stated premises and near-term fundamental predictions later held.
