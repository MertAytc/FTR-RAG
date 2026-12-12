# Correction note: v8 candidate review linkage

Commit `4737227` published v7, a scoped correction based on the frozen crosswalk tables. During the subsequent source audit, the existing `expert_chunk_candidate_review.csv` was found to contain 760 development candidate rows with broad per-question C01 references and evidence quotes. V7 did not join that separate review pool. V8 adds those rows, preserves their proposal labels as unreviewed, directly verifies every quote and canonical chunk ID, and documents the component-granularity mismatch. No v7 output or human review form was overwritten.

The exact-passage candidate count remains 27 chunk rows across 18 questions. These rows are not complete answer-component gold. All 140 granular evidence components remain unresolved; 27 yes/no polarity-only rows remain outside evidence recall. No pilot was run.
