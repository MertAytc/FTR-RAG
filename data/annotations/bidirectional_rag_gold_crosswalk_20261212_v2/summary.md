# Assisted gold passage–chunk crosswalk summary

Created: 2026-12-12T09:56:04.081888+00:00

This output is an automated/assisted crosswalk using expert-provided passages and answers as references. It is not independent expert adjudication. Semantic candidates remain UNRESOLVED unless the passage appears verbatim in the canonical chunk.

## Candidate labels

| Label | Count |
|---|---:|
| STRICT_GOLD | 45 |
| ACCEPTABLE | 0 |
| PARTIAL | 0 |
| REJECTED | 0 |
| UNRESOLVED | 1715 |

## Split summary

| Split | Questions | All components literal matched | Unresolved components | Strict | Acceptable | Partial | Rejected | Unresolved candidates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| development | 75 | 0 | 164 | 27 | 0 | 0 | 0 | 733 |
| validation | 75 | 0 | 135 | 16 | 0 | 0 | 0 | 584 |
| test | 50 | 0 | 91 | 2 | 0 | 0 | 0 | 398 |

## Prior v3 comparison

Questions with at least one literal strict gold-passage chunk: 31/200. All 396 answer components still need semantic support review.

Prior v3 suggested labels by candidate: {'ACCEPTABLE': 43, 'PARTIAL': 322, 'none': 1353, 'STRICT_GOLD': 40, 'REJECTED': 2}. Suggestions still unresolved in this crosswalk: {'ACCEPTABLE': 38, 'PARTIAL': 322, 'none': 1322, 'STRICT_GOLD': 31, 'REJECTED': 2}. These are not adjudicated disagreements; every semantic-only case remains unresolved pending review.

Excel–JSON mismatches: 0. All 150 new English records match their supplied workbook in question, reference answer and gold passage after text normalization; the legacy first 50 have no rows in that workbook as expected. The 52 metadata workbook source IDs match all 52 corpus source IDs.

## Kaggle handoff

Use `question_crosswalk.csv`, `chunk_classification.csv`, `manifest.json`, and the 75/75/50 split JSONs. Add the permission-cleared canonical chunk corpus and a Dense index built from the same corpus version; neither PDFs nor an index snapshot is included here. Verify redistribution rights before upload.
