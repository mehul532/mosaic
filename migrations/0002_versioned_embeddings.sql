BEGIN;

CREATE TABLE IF NOT EXISTS embedding_models (
    model_key text PRIMARY KEY,
    provider text NOT NULL,
    model_id text NOT NULL,
    revision text NOT NULL,
    dimensions integer NOT NULL CHECK (dimensions = 1024),
    normalized boolean NOT NULL,
    configuration jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS evidence_embeddings (
    model_key text NOT NULL REFERENCES embedding_models(model_key) ON DELETE CASCADE,
    evidence_id text NOT NULL REFERENCES evidence(evidence_id) ON DELETE CASCADE,
    search_text_sha256 char(64) NOT NULL,
    dimensions integer NOT NULL CHECK (dimensions = 1024),
    normalized boolean NOT NULL,
    embedding vector(1024) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model_key, evidence_id)
);

CREATE INDEX IF NOT EXISTS evidence_embeddings_evidence_idx
    ON evidence_embeddings (evidence_id, model_key);

-- Preserve the already-ingested transparent baseline without treating the
-- legacy single-vector column as the long-term source of truth.
INSERT INTO embedding_models (
    model_key, provider, model_id, revision, dimensions, normalized, configuration
)
VALUES (
    'mosaic-hashing-v1@d1024',
    'hashing',
    'mosaic-hashing-v1',
    'd1024',
    1024,
    true,
    '{"algorithm":"blake2b-signed-token-hashing"}'::jsonb
)
ON CONFLICT (model_key) DO NOTHING;

INSERT INTO evidence_embeddings (
    model_key, evidence_id, search_text_sha256, dimensions, normalized, embedding
)
SELECT
    'mosaic-hashing-v1@d1024',
    evidence_id,
    encode(digest(search_text, 'sha256'), 'hex'),
    1024,
    true,
    embedding
FROM evidence
WHERE embedding IS NOT NULL
  AND embedding_model = 'mosaic-hashing-v1'
ON CONFLICT (model_key, evidence_id) DO NOTHING;

COMMIT;
