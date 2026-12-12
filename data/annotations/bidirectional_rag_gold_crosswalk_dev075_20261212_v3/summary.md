# FTR-001–FTR-075 development pilot crosswalk

Created: 2026-12-12T10:02:49.950472+00:00

This is an automated/assisted crosswalk using expert-supplied answer passages as references. It is not independent expert adjudication. The pilot view contains only FTR-001–FTR-075 (75 development questions). No validation or test question is included in these outputs or eligible for this pilot.

## Candidate classification

| Label | Candidate chunks |
|---|---:|
| STRICT_GOLD | 27 |
| ACCEPTABLE | 0 |
| PARTIAL | 0 |
| REJECTED | 0 |
| UNRESOLVED | 733 |

`STRICT_GOLD` means the normalized reference passage was found verbatim in the canonical chunk by the assisted crosswalk. Every such row still lacks independent expert confirmation. Prior GoldChunks v3 categories remain suggestions and are not silently promoted: {"ACCEPTABLE": 43, "PARTIAL": 322, "none": 353, "STRICT_GOLD": 40, "REJECTED": 2}.

## Pilot eligibility and excluded questions

- Development questions: 75.
- Questions with at least one literal strict candidate: 18.
- Questions excluded from primary retrieval metrics: 75 / 75. No independent expert consensus is completed; unresolved gold is excluded rather than scored.
- Development candidate rows with resolved two-expert adjudication: 0.
- Crosswalk component rows: 167; component statuses: {"unresolved": 164, "matched_literal": 3}.

Gold candidates are not yet ready for a retrieval run. The project gold gate requires expert-confirmed evidence components, two independent blinded chunk reviews, consensus/adjudication, and at least one strict/acceptable match per required component. The existing expert review forms are preserved unchanged. The checked-in local `run_experiment.py` is a guarded placeholder; it does not implement the A–F experiment arms. The model runtime and exact model versions are also not frozen for Kaggle.

## Method and limitations

Candidates come from the previously frozen assisted crosswalk and exact-question v3 suggestions. A chunk is machine-labelled `STRICT_GOLD` only for an exact normalized passage match. Semantic-only proposals remain `UNRESOLVED`; this pass does not independently verify recommendation direction, population, recommendation strength, evidence level, thresholds, exceptions, or component completeness. The 75-question denominator is not an experiment result and supports no retrieval or clinical performance claim.

Kaggle execution is additionally blocked until redistribution permission for the canonical guideline-derived corpus is documented, a matching Dense index/model runtime is prepared, and the experiment runner is implemented and reviewed. No PDF, corpus content, benchmark passage, or question was uploaded to Kaggle.
