# Retrieval v1 golden-set provenance

Status: **source-verified and provisional; not human-approved**

The 50 required-evidence sets were authored by inspecting evidence records and
structured XBRL facts directly in the frozen PostgreSQL corpus for snapshot
`snp_46c32f7c6558802cb113cac5`. Neither the hashing retriever nor BGE-M3 ranked
or nominated the evidence IDs used as gold citations. The manifest builder
records those selected IDs explicitly and copies their source metadata from the
stored evidence at generation time.

Validation checks that every ID exists in the frozen snapshot, belongs to the
question's company, agrees with its accession/form/section metadata, and (for
structured cases) matches the cited concept, value, unit, period, and fiscal
period. It also enforces the 50-case company/type distribution and multi-hop
requirements.

## Known limitations

- One author selected and source-verified the cases; no independent human has
  approved them yet.
- A required-evidence set may omit another passage that supports an equivalent
  answer. ID-based scoring treats such a passage as non-gold even when it is
  substantively useful.
- Small slices are noisy: the adversarial and structured categories contain
  seven and ten cases respectively.
- The frozen corpus also holds the four synthetic `seed-demo` records for Apple
  (parser version `demo-v1`) among its 96,294. None of them appears in the top
  five of any committed run.

Accordingly, benchmark results using this manifest are diagnostic and remain
provisional until an independent reviewer checks the questions, answers, and
whether each gold set covers materially equivalent evidence.
