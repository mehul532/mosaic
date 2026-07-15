# Mosaic evaluations

`golden/smoke.jsonl` is a synthetic, deterministic CI set. It validates metric
plumbing and catches obvious retrieval regressions; it is not evidence of
production quality and must never be reported as the planned human-reviewed
200–300-case golden set.

Each production case must freeze a data snapshot and include exact evidence ids,
question type, acceptable answer(s), and reviewer status. LLM-assisted case
generation is allowed only before a human verifies the source and answer.

Run the smoke gate with:

```bash
mosaic eval evals/golden/smoke.jsonl --output artifacts/eval-smoke.json
```

