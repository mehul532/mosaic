# Mosaic evaluations

`golden/smoke.jsonl` is a synthetic, deterministic CI set. It validates metric
plumbing and catches obvious retrieval regressions; it is not evidence of
production quality and must never be reported as the planned human-reviewed
200–300-case golden set.

Each production case freezes a data snapshot and includes ticker/CIK, expected
answer, exact evidence ids, copied citation metadata, typed question category,
and reviewer status. Structured cases also preserve taxonomy concept, value,
unit, period, and fiscal period. LLM-assisted case generation is allowed only
before a human verifies the source and answer.

`source_verified` means Mosaic's validator confirmed that every id and copied
locator matches the frozen database record. It is not a synonym for human
review. Only `human_approved` cases support a non-provisional benchmark claim.

Run the smoke gate with:

```bash
mosaic eval evals/golden/smoke.jsonl --output artifacts/eval-smoke.json
```

`golden/claims_v1.json` holds 68 labelled claims about an invented company, 44 of
them false. Each numeric claim carries the right value, unit and period in its hidden
fields, so only its sentence can be wrong. The command below prints every mistake and
fails if a false claim is approved:

```bash
mosaic eval-claims evals/golden/claims_v1.json
```

The live retrieval-v1 workflow is documented in the repository README. The
validator enforces the 19 single-fact, 14 multi-hop, 10 structured-XBRL, and 7
adversarial allocation across the fixed ten-company basket.

The golden-set construction and review limits are documented in
`golden/retrieval_v1.provenance.md`. Run the stage-isolated retrieval ablation
with:

```bash
.venv/bin/mosaic ablate-retrieval evals/golden/retrieval_v1.jsonl \
  --snapshot evals/snapshots/sec-basket-v1.json \
  --baseline-key mosaic-hashing-v1@d1024 \
  --candidate-key baai-bge-m3@5617a9f \
  --k 5
```

The checked-in outputs are `benchmarks/retrieval-ablation-v1.{json,md}`; the
interpretation and flipped-case review are in
`benchmarks/embedding-v1-audit.md`.
