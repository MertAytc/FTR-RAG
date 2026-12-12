# v8 crosswalk execution log

- Date: 2026-12-12T10:37:18.866578+00:00; scope exactly FTR-001–FTR-075.
- Inputs: v7 crosswalk, `expert_chunk_candidate_review.csv`, component review, expert-1/expert-2 chunk forms, adjudication file, and 52 canonical chunk files; hashes in manifest.
- Candidate rows: 760; unique candidate chunk IDs: 621; canonical IDs found: 621; exact candidate quote checks: 760/760.
- Exact gold-passage chunks: 27 across 18 questions. Full granular answer-component coverage: 0 questions.
- Proposal labels remain unreviewed: {"ACCEPTABLE": 43, "PARTIAL": 322, "NO_PRIOR_CLASS": 353, "STRICT_GOLD": 40, "REJECTED": 2}; no expert labels or consensus filled.
- Failed exploratory command: an inefficient all-questions-by-all-chunks comparison was stopped before completion; it wrote no files. The optimized check loaded only 621 unique IDs and completed successfully. No impact to data or labels.
- No Kaggle upload, notebook execution, model call, retrieval, generation, memory write, or metric calculation; run ID none.
