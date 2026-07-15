# Mosaic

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
- `web`: React product surface.

Mosaic is an informational research tool, not investment advice or an automated
trading system.
