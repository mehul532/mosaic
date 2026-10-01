# Mosaic

> **Status:** under active development. [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) tracks what is implemented and verified versus the remaining roadmap.

Mosaic is an auditable, agentic equity-research copilot. It retrieves public
company evidence, drafts a multi-lens memo, decomposes that memo into atomic
claims, and verifies each claim before returning it.

The key behavior is a bounded groundedness loop: unsupported factual claims are
revised up to three times, then removed or explicitly marked as insufficient
evidence. Reported financial numbers are sourced from structured XBRL facts and
deterministic calculations rather than inferred from prose.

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

The default `deterministic` provider and in-memory repository require no API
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

Live SEC ingestion is the only step that requires a real contact identity:

```bash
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

## API

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s -X POST http://127.0.0.1:8000/v1/research \
  -H 'content-type: application/json' \
  -d '{"ticker":"AAPL","question":"What are the main fundamental risks?"}'
```

An empty local evidence store returns an explicit partial report. Run
`mosaic demo` for a fixture-backed happy path and refusal example.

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
