# Frozen corpus snapshots

`sec-basket-v1.json` identifies the ten-company corpus of 2026-07-16 behind the
committed benchmarks: evidence counts and digests, not the filings themselves.
`ingest-sec-batch --snapshot-output` writes a snapshot only when every ticker
succeeds and a second pass reports zero changed evidence.
