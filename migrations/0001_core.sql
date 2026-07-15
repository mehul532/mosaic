BEGIN;

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS companies (
    cik text PRIMARY KEY CHECK (cik ~ '^\d{10}$'),
    ticker text NOT NULL,
    name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX IF NOT EXISTS companies_ticker_upper_idx ON companies (upper(ticker));

CREATE TABLE IF NOT EXISTS source_artifacts (
    source_id text PRIMARY KEY,
    company_cik text NOT NULL REFERENCES companies(cik),
    kind text NOT NULL,
    source_url text,
    retrieved_at timestamptz NOT NULL,
    content_sha256 char(64) NOT NULL,
    accession text,
    form text,
    filed_at date,
    parser_version text,
    object_key text,
    http_etag text,
    http_last_modified text,
    UNIQUE (company_cik, content_sha256, parser_version)
);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_id text PRIMARY KEY,
    source_id text NOT NULL REFERENCES source_artifacts(source_id),
    company_cik text NOT NULL REFERENCES companies(cik),
    kind text NOT NULL CHECK (kind IN ('text', 'table', 'fact', 'audio', 'news', 'calculation')),
    body jsonb NOT NULL,
    search_text text NOT NULL DEFAULT '',
    textsearch tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED,
    embedding vector(1024),
    embedding_model text,
    embedding_revision text,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS evidence_company_kind_idx ON evidence (company_cik, kind);
CREATE INDEX IF NOT EXISTS evidence_textsearch_idx ON evidence USING gin (textsearch);
CREATE INDEX IF NOT EXISTS evidence_embedding_hnsw_idx
    ON evidence USING hnsw (embedding vector_cosine_ops)
    WHERE embedding IS NOT NULL;

CREATE TABLE IF NOT EXISTS research_runs (
    run_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    company_cik text NOT NULL REFERENCES companies(cik),
    question text NOT NULL,
    data_snapshot_at timestamptz NOT NULL,
    status text NOT NULL,
    graph_version text NOT NULL,
    prompt_version text NOT NULL,
    retrieval_version text NOT NULL,
    model_routes jsonb NOT NULL,
    budget jsonb NOT NULL,
    report jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz
);

CREATE TABLE IF NOT EXISTS run_events (
    run_id uuid NOT NULL REFERENCES research_runs(run_id) ON DELETE CASCADE,
    sequence integer NOT NULL,
    occurred_at timestamptz NOT NULL,
    node text NOT NULL,
    event text NOT NULL,
    detail text,
    trace_id text,
    PRIMARY KEY (run_id, sequence)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES research_runs(run_id) ON DELETE CASCADE,
    statement text NOT NULL,
    horizon date NOT NULL,
    measurement_rule text NOT NULL,
    evidence_ids text[] NOT NULL,
    outcome jsonb,
    scored_at timestamptz
);

COMMIT;

