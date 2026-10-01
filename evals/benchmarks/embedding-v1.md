# Mosaic embedding benchmark v1

Status: **Provisional**  
Snapshot: `snp_46c32f7c6558802cb113cac5`  
Manifest SHA-256: `501ccaae93f8308760d3a5d89e8760b3821f757ba0fd2b70e32b47a717588c64`  
Recommendation: **retain_baseline**

| Metric | mosaic-hashing-v1@d1024 | baai-bge-m3@5617a9f | Delta |
|---|---:|---:|---:|
| Recall@k | 0.4300 | 0.3100 | -0.1200 |
| MRR | 0.2570 | 0.2223 | -0.0347 |
| ID context precision@k | 0.0880 | 0.0680 | -0.0200 |
| All required@k | 0.4200 | 0.2800 | -0.1400 |

## Decision evidence

- candidate did not improve overall Recall@k
- candidate MRR regressed by more than 0.01
- candidate context precision regressed by more than 0.01
- candidate Recall@k regressed for adversarial by more than 0.05
- candidate Recall@k regressed for single_fact by more than 0.05
- candidate Recall@k regressed for structured_xbrl by more than 0.05

## Fixed retrieval configuration

- PostgreSQL web-search lexical retrieval
- Exact pgvector cosine search inside the company and model embedding space
- RRF `k=60`, candidate limit `40`,
  final `k=5`
- Mosaic lexical reranker v1

The candidate is the only changed retrieval variable. This report is not a
trading-performance claim.
