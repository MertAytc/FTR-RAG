# FTR-001–FTR-075 chunk labels (v10)

This output applies existing GoldChunks v3 STRICT/ACCEPTABLE/PARTIAL labels to the development candidate pool, restores v3-labeled question–chunk pairs missing from that candidate pool when their chunk IDs exist in the current corpus, and adds STRICT for current chunks where the full expert passage is verified. It does not claim new expert adjudication.

- Candidate question-chunk rows: 979
- Positive gold rows: 615
- Label counts: `{"ACCEPTABLE": 72, "PARTIAL": 460, "EXCLUDED_FROM_GOLD": 334, "STRICT_GOLD": 83, "EXCLUDED_PRIOR": 3, "EXCLUDED_MISSING_CANONICAL_CHUNK": 27}`
- Questions with any positive gold chunk: 71/75
- Exact full-passage matches in current corpus: 45

The 979 audit rows comprise 760 crosswalk candidates plus 219 prior v3 question–chunk associations absent from that candidate pool. Twenty-seven prior IDs are absent from the current canonical corpus and cannot be retrieval targets.

`EXCLUDED_FROM_GOLD` is an administrative exclusion from positive gold because the supplied prior labels and exact-passage check do not support inclusion. It does not mean the chunk is known irrelevant. The full candidate audit is in `all_candidate_chunk_labels.csv`; positive labels only are in `gold_chunk_labels.csv`.

This is not component-level consensus: do not infer that every required answer component is covered, and do not compute final recall over all 75 from this file without component-level confirmation.

No local LLM labels were used. Two local model attempts were stopped before producing a complete, auditable review; this output relies only on prior v3 labels and existing full-passage verification. The reproducible mapping is in `apply_existing_gold_labels.py`.
