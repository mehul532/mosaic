# Mosaic

> **Status:** under active development. [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) tracks what is implemented and verified versus the remaining roadmap.

Mosaic is an auditable equity-research copilot. It retrieves public company
evidence, drafts a four-lens memo from structured claims that carry evidence ids,
and checks each claim against the evidence it cites before returning the memo.

The key behavior is a bounded groundedness loop: a claim that fails its check is
dropped from the next draft, for at most three revisions, and a section left
without support is marked as insufficient evidence. Reported financial numbers
come from structured XBRL facts rather than prose.

There is no language model in the repository yet. The only writer, the
`deterministic` provider, copies sentences and XBRL facts from the retrieved
evidence, so a memo is a checked extract, not an analysis.

What the checks do:

- **Numbers:** the sentence has to name the metric, value, unit and period of one
  XBRL fact, and say nothing else. A true figure under the wrong metric, company or
  period is rejected, and so is "fell to $4.8 billion" when the fact gives no direction.
- **Prose:** the claim has to be a sentence of the source, or its beginning up to a
  comma, in the same words. It is rejected if what it leaves out holds a "not",
  "could", "if" or similar.
- **Quotes:** the quote has to be in the source, and the words around it may only
  say who said it.
- **Everything else:** the thesis and the sections are rebuilt from claims that
  passed. Opinions are printed as "Analysis, not checked".

On 68 labelled claims about an invented company
([`claims_v1.json`](evals/golden/claims_v1.json)) the checker approves none of the
44 false ones and rejects 5 of the 24 true ones, four of them paraphrases. The
earlier word-overlap checker approved 36 of the 44. The set was written alongside the
rules, so it guards against regressions; it does not estimate the error rate on real
filings.

Known gaps: a figure stated without its period passes, an extract can lose the
meaning that the sentences around it gave it, and the writer still chooses the section
titles, the lean and the confidence.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the decisions and
[docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for the executable
roadmap. [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) is the
authoritative boundary between working code and remaining production work.

## Local quick start

```bash
make install
make check
make demo
make run
```

The `deterministic` provider and the default in-memory repository require no API
keys or network access. Live SEC ingestion requires a descriptive contact in
`MOSAIC_SEC_USER_AGENT`; copy `.env.example` and replace the placeholder email.

## Durable local stack

The Docker path runs the API against PostgreSQL/pgvector, applies both the
application and LangGraph checkpoint schemas, and persists raw artifacts and
database data in named volumes:

```bash
docker compose up --build -d
docker compose exec api mosaic seed-demo
curl -s http://127.0.0.1:8000/healthz
```

Run the same path directly from the virtual environment with:

```bash
docker compose up -d postgres
mosaic db-setup
mosaic seed-demo
MOSAIC_STORAGE_BACKEND=postgres make run
```

Live SEC ingestion is the only step that requires a real contact identity. The
`seed-demo` records are synthetic but filed under Apple's CIK, so ingestion
refuses a database that holds them. Give SEC evidence its own:

```bash
docker compose exec postgres createdb -U mosaic mosaic_sec
export MOSAIC_DATABASE_URL=postgresql+psycopg://mosaic:mosaic@localhost:5432/mosaic_sec
mosaic db-setup
cp .env.example .env.local
# Replace contact@example.com in .env.local with a genuine reachable address.
mosaic ingest-sec AAPL --forms 10-K 10-Q --limit-per-form 3 --fact-years 5
```

The command resolves the SEC ticker map, selects recent filings, snapshots raw
HTML and Company Facts into a content-addressed artifact store, normalizes
section/table/fact evidence, and can be rerun without duplicating unchanged
evidence. Embeddings are a separate, explicitly versioned operation.

## Multi-company retrieval benchmark

Ingest the fixed ten-company basket once, then rerun it with `--snapshot-output`.
The snapshot is written only when every ticker succeeds and the second pass
reports zero changed evidence:

```bash
mosaic ingest-sec-batch AAPL BDX STZ NKE CVS LYB ISRG ROK TER SYM \
  --output artifacts/ingestion/sec-basket-v1.json
mosaic ingest-sec-batch AAPL BDX STZ NKE CVS LYB ISRG ROK TER SYM \
  --output artifacts/ingestion/sec-basket-v1-rerun.json \
  --snapshot-output evals/snapshots/sec-basket-v1.json
```

Materialize the transparent baseline, preflight and download the pinned BGE-M3
candidate, then build its resumable embedding space:

```bash
make install-ml
mosaic embed-evidence --model-key mosaic-hashing-v1@d1024
.venv/bin/hf download BAAI/bge-m3 \
  --revision 5617a9f61b028005a4858fdac845db406aefb181 \
  --exclude 'onnx/*' --exclude 'imgs/*' \
  --exclude '*.jpg' --exclude '*.webp' \
  --cache-dir artifacts/hf-cache --dry-run
.venv/bin/hf download BAAI/bge-m3 \
  --revision 5617a9f61b028005a4858fdac845db406aefb181 \
  --exclude 'onnx/*' --exclude 'imgs/*' \
  --exclude '*.jpg' --exclude '*.webp' \
  --cache-dir artifacts/hf-cache
mosaic embed-evidence --model-key baai-bge-m3@5617a9f
```

Validate the source-level manifest before running the controlled comparison:

```bash
.venv/bin/python scripts/build_retrieval_v1.py
mosaic validate-eval-manifest evals/golden/retrieval_v1.jsonl \
  --snapshot evals/snapshots/sec-basket-v1.json
mosaic benchmark-retrieval evals/golden/retrieval_v1.jsonl \
  --snapshot evals/snapshots/sec-basket-v1.json \
  --baseline-key mosaic-hashing-v1@d1024 \
  --candidate-key baai-bge-m3@5617a9f --k 5
```

The benchmark keeps lexical retrieval, company filters, RRF, candidate depth,
and the lexical reranker fixed. It reports Recall@5, MRR, ID-based context
precision, multi-hop all-required@5, latency, model coverage, and per-case stage
scores. Results remain labelled provisional until every case is human-approved.

On the July 2026 basket the hashing baseline reaches Recall@5 of 0.43 and BGE-M3
0.31, so retrieval still misses more than half of the gold evidence for the 50
questions ([audit](evals/benchmarks/embedding-v1-audit.md)). The scores can be
recomputed from the committed per-case results but not by ingesting again: each
new filing changes the snapshot, and the raw filings are not in the repository.
They measure retrieval only; `mosaic eval-claims` measures the claim checks.

## API

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s -X POST http://127.0.0.1:8000/v1/research \
  -H 'content-type: application/json' \
  -d '{"ticker":"AAPL","question":"What are the main fundamental risks?"}'
```

An empty local evidence store returns an explicit partial report. Run
`mosaic demo` for a fixture-backed happy path, and
`mosaic demo --question "Who audits the company?"` for a refusal.

## Repository map

- `src/mosaic/domain`: versioned contracts and identifiers.
- `src/mosaic/sources`: public-source clients and policies.
- `src/mosaic/ingestion`: filing/XBRL normalization.
- `src/mosaic/retrieval`: hybrid candidate generation and reranking.
- `src/mosaic/verification`: typed claim checks.
- `src/mosaic/agents`: the bounded LangGraph workflow.
- `src/mosaic/evals`: deterministic metrics and regression runner.
- `migrations`: PostgreSQL/pgvector schema.
- `docker`: production entrypoint and schema bootstrap.
- `web`: React product surface.

Mosaic is an informational research tool, not investment advice or an automated
trading system.
