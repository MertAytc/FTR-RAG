# FTR-001–FTR-075 crosswalk with linked candidate review pool (v8)

Created: 2026-12-12T10:37:18.864844+00:00

This release supersedes v7 by joining the pre-existing development-only expert review candidate files and verifying their quotes against the canonical chunk corpus. It remains an automated/assisted crosswalk based on expert-supplied workbook references; it is not independent expert adjudication. No validation/test rows are included.

## Component and candidate counts

- Original crosswalk: 396 component rows across 200 questions; first-75 slice: 167 rows, comprising 140 required evidence components and 27 answer-polarity-only entries.
- Granular required component statuses: 140 `UNRESOLVED`; no strict/acceptable/partial/rejected component label is asserted because candidate review forms use one broad C01 whole-answer description per question, not the 167 finer answer components.
- Linked review candidate rows: 760, from 75 development questions; 621 unique chunk IDs. All 760 row-level IDs exist in the selected 13,895-chunk corpus. The 760 evidence quotes were directly verified in their canonical chunks: 760/760.
- Candidate-level rechecked labels: {"UNRESOLVED": 733, "STRICT_GOLD": 27}. `STRICT_GOLD` means the full English gold passage matches the canonical chunk after conservative normalization. This is passage-level only, not complete answer-component coverage.
- Questions with at least one exact-passage candidate: 18 (FTR-005, FTR-006, FTR-007, FTR-008, FTR-009, FTR-010, FTR-011, FTR-018, FTR-021, FTR-025, FTR-026, FTR-050, FTR-051, FTR-052, FTR-053, FTR-054, FTR-056, FTR-058). Questions with all granular evidence components mapped: 0. The prior “31 strict questions” figure is not supported for this scope.

## Earlier review-form proposals (not adjudications)

- Existing candidate proposals: {"ACCEPTABLE": 43, "PARTIAL": 322, "NO_PRIOR_CLASS": 353, "STRICT_GOLD": 40, "REJECTED": 2}.
- Full passage rechecks within those proposals: {"STRICT_GOLD": 9, "ACCEPTABLE": 5, "NO_PRIOR_CLASS": 13}. Prior labels remain separately recorded and are never promoted automatically.
- Candidate review status: {"unreviewed": 760}; expert-1/expert-2 labels populated: 0; resolved consensus rows: 0.
- The detailed v3 crosswalk and candidate review forms use different component granularity: 167 answer-derived components versus 75 broad C01 full-answer descriptions. Candidate quotes/chunk IDs are review leads only until they are assigned to the correct required subcomponent.

## Gold source, metadata and answerability

Excel reconciliation: English question 75/75 exact; English answer 75/75 exact; gold passage 70/75 exact. FTR-044–FTR-048 differ only because the archived workbook has Turkish “no gold passage” notices while the English JSON has translated notices. The 51–75 English workbook fields and guideline metadata match the JSON. The 52-record guideline metadata workbook and canonical corpus document names map 52/52; all 27 exact-passage candidate rows have matching source year, while 14/27 chunk start pages equal the expert page field. All title/section/page disagreements remain displayed for manual check.

Answerability in this slice: 65 answerable by source label, 5 require additional context, and 5 are outside the corpus/abstain. These ten are kept separate from retrieval recall. Even among the 65 nominally answerable questions, no question has complete granular evidence mapping, so the valid gold denominator is currently zero.

## Decision

Do not launch Kaggle yet. The gold gate remains blocked by component-level assignment/review and two-reviewer consensus. Separately, redistribution rights for guideline-derived text are not documented, the exact Dense index for the selected corpus is missing, and the Kaggle model/runtime and A–F runner are not frozen/reviewed. No Kaggle data upload, retrieval, BM25, generation, memory, or metric run occurred.
