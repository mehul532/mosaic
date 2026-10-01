# Embedding v1 result audit

Status: **candidate not promoted; quality conclusion remains provisional**

This audit was triggered because BGE-M3's broad regression against the hashing
baseline was large enough to suspect benchmark leakage or an integration error.

## Cheapest checks

1. **Golden-set provenance:** the 50 required-evidence sets were selected by
   direct inspection of the frozen evidence/XBRL records. Neither retriever's
   ranked output nominated the gold IDs. See
   `evals/golden/retrieval_v1.provenance.md`.
2. **BGE query instruction:** no instruction prefix is configured or applied.
   Queries and documents are passed unchanged to the pinned model's normalized
   `encode` call. A unit test now guards that behavior.

## Representative flipped cases

### `ret_stz_xbrl_01` — hashing win, period confusion

The gold record is FY 2026 revenue (`fac_ad4ca61b86ab90da6fd7a761`,
$9.139B). BGE returned the same taxonomy concept for other periods, including
FY 2025 (`fac_743e7333f683d6bdb37c237f`, $2.1642B), but not the requested record.
This is a genuine numeric-period failure rather than an equivalent citation.

### `ret_isrg_adversarial_01` — hashing win, adjacent-number confusion

The gold passage (`txt_4d60e67b1d3fefb9aa4abcce`) states that $2.37B of
$2.53B in purchase commitments is due within one year. Hashing ranked it first;
BGE's top five were unrelated financial/disclosure passages. This is a genuine
miss on the deliberately adversarial wording.

### `ret_stz_multi_01` — BGE partial win, alternate-evidence warning

BGE retrieved the gold agricultural/weather-risk passage
(`txt_7165d4dd696721a373daf84f`) and also a materially equivalent version from
another filing (`txt_c05f9f2b0ccb1cfb9e51da21`). The duplicate is not credited
by ID-based scoring. BGE still missed the distinct competition passage, so the
case remains only partially complete, but it demonstrates that the current gold
sets do not enumerate every substantively valid citation.

## Stage-isolated ablation

All five runs disable reranking. The full results and per-type slices are in
`retrieval-ablation-v1.json` and `retrieval-ablation-v1.md`.

| Stage | Recall@5 | MRR | Context precision@5 | All required@5 |
|---|---:|---:|---:|---:|
| Lexical only | 0.0400 | 0.0167 | 0.0107 | 0.0400 |
| Dense hashing | 0.4100 | 0.2613 | 0.0840 | 0.4000 |
| Dense BGE-M3 | 0.2200 | 0.1850 | 0.0480 | 0.2000 |
| Fused hashing | 0.4300 | 0.2680 | 0.0880 | 0.4200 |
| Fused BGE-M3 | 0.2400 | 0.1883 | 0.0520 | 0.2200 |

The regression originates in the dense BGE channel, not in RRF or the lexical
reranker. RRF adds 0.02 Recall@5 to both dense systems. Comparing the fused
no-reranker result with the original paired benchmark shows that reranking lifts
BGE Recall@5 from 0.24 to 0.31 while hashing remains at 0.43; the reranker is not
causing the broad loss.

The largest BGE weakness is structured XBRL retrieval (dense-only Recall@5
0.10 versus hashing 0.90). On prose, the result is more nuanced: BGE has higher
single-fact MRR and higher multi-hop recall in the no-reranker ablation, but
lower single-fact recall and lower adversarial recall.

## Decision

Do not promote BGE-M3 into the deployed retriever yet. This is not recorded as
a general finding that hashing is the better semantic model. The next benchmark
revision should:

- route structured XBRL questions through deterministic concept/period filters
  rather than asking either dense model to distinguish financial facts;
- have an independent human review the 50 cases and add materially equivalent
  evidence IDs where appropriate; and
- repair or replace the overly strict PostgreSQL `websearch_to_tsquery` lexical
  channel, whose standalone Recall@5 is only 0.04.

Latency is recorded for operations planning only and is not used in this model
decision.
