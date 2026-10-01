# Frozen corpus snapshots

`sec-basket-v1.json` is intentionally absent until the ten-company SEC batch
has succeeded twice and the second pass reports zero changed evidence. The
`ingest-sec-batch --snapshot-output` command enforces that boundary.
