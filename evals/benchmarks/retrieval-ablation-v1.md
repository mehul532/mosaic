# Mosaic retrieval stage ablation v1

Status: **Provisional**  
Snapshot: `snp_46c32f7c6558802cb113cac5`  
Manifest SHA-256: `501ccaae93f8308760d3a5d89e8760b3821f757ba0fd2b70e32b47a717588c64`

All runs disable the lexical reranker. Company filtering, search text, candidate
limit `40`, RRF constant `60`, and final depth
`5` remain fixed.

| Stage | Recall@5 | MRR | ID context precision@5 | All required@5 |
|---|---:|---:|---:|---:|
| lexical-only | 0.0400 | 0.0167 | 0.0107 | 0.0400 |
| dense-only-hashing | 0.4100 | 0.2613 | 0.0840 | 0.4000 |
| dense-only-bge-m3 | 0.2200 | 0.1850 | 0.0480 | 0.2000 |
| fused-hashing | 0.4300 | 0.2680 | 0.0880 | 0.4200 |
| fused-bge-m3 | 0.2400 | 0.1883 | 0.0520 | 0.2200 |

## By question type

| Stage | Type | Recall@5 | MRR | ID context precision@5 |
|---|---|---:|---:|---:|
| lexical-only | adversarial | 0.1429 | 0.0476 | 0.0286 |
| lexical-only | multi_hop | 0.0000 | 0.0000 | 0.0000 |
| lexical-only | single_fact | 0.0526 | 0.0263 | 0.0175 |
| lexical-only | structured_xbrl | 0.0000 | 0.0000 | 0.0000 |
| dense-only-hashing | adversarial | 0.5714 | 0.3619 | 0.1143 |
| dense-only-hashing | multi_hop | 0.0357 | 0.0143 | 0.0143 |
| dense-only-hashing | single_fact | 0.3684 | 0.2412 | 0.0737 |
| dense-only-hashing | structured_xbrl | 0.9000 | 0.5750 | 0.1800 |
| dense-only-bge-m3 | adversarial | 0.4286 | 0.3214 | 0.0857 |
| dense-only-bge-m3 | multi_hop | 0.0714 | 0.0714 | 0.0286 |
| dense-only-bge-m3 | single_fact | 0.3158 | 0.2632 | 0.0632 |
| dense-only-bge-m3 | structured_xbrl | 0.1000 | 0.1000 | 0.0200 |
| fused-hashing | adversarial | 0.7143 | 0.5048 | 0.1429 |
| fused-hashing | multi_hop | 0.0357 | 0.0143 | 0.0143 |
| fused-hashing | single_fact | 0.3684 | 0.2061 | 0.0737 |
| fused-hashing | structured_xbrl | 0.9000 | 0.5750 | 0.1800 |
| fused-bge-m3 | adversarial | 0.5714 | 0.4643 | 0.1143 |
| fused-bge-m3 | multi_hop | 0.0714 | 0.0595 | 0.0286 |
| fused-bge-m3 | single_fact | 0.3158 | 0.2281 | 0.0632 |
| fused-bge-m3 | structured_xbrl | 0.1000 | 0.1000 | 0.0200 |
