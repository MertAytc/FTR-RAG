# FTR-001–FTR-075 assistant-assisted crosswalk v9

Created 2026-12-12 (Europe/Istanbul). Development only: FTR-001–FTR-075. This is an assistant-assisted component-to-canonical-chunk review against expert-supplied answer/passage references; it is not independent expert adjudication.

## Results

- Required evidence components: 140. Labels: 6 STRICT_GOLD, 1 ACCEPTABLE, 0 PARTIAL, 0 REJECTED, 133 UNRESOLVED. The 27 answer-polarity-only entries are excluded from retrieval evidence components.
- Fully mapped answers: FTR-009 and FTR-042 (2/75). FTR-009 has two strict components supported by `61d9683f478b91e26d738c7e`, 2025 ISCOS SCI guideline, PDF p.4, Motor skills.
- Retrieval-recall-eligible complete-gold questions: 1/75 (FTR-009); eligible denominator n=1. FTR-042 has 4 strict and 1 acceptable component in `4eef687074348ec0700f5fbc`, PDF p.20, Table 6, but expert reference expects Clarify/extra context; it is separate from recall.
- Previous v3 tags remain candidate leads, not automatic gold. Other component links remain unresolved absent inspected direct support.
- Source CC BY 4.0 status was checked for these two documents only. The complete fixed corpus has 13,895 mixed-source chunks and remains uncleared for cloud transfer.
- No Colab/Kaggle transfer, retrieval, BM25, generation, memory, metric run, or run ID exists. `metadata_mode=all` was not runtime-asserted.

## Pilot gate

Do not run the fixed-corpus Colab pilot yet. Uploading only the two mapped sources would change the pre-registered corpus; transferring the fixed corpus/index lacks documented source-level rights. A matching Dense index artifact is also absent. Condition D additionally requires ethics/institutional approval. Any future result at n=1 is descriptive only.

## Next step

Supply written cloud-processing/redistribution permission for all fixed corpus sources and its matching Dense index, or provide a permission-cleared corpus/index with manifest and hashes. Then assert `metadata_mode=all` in the live runtime before smoke testing.
