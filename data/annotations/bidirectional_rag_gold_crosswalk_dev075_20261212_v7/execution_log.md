# v7 crosswalk execution log

- Date: 2026-12-12T10:30:54.925230+00:00
- Last successful step: source reconciliation and direct canonical chunk text audit.
- Scope verified: exactly 75 rows, FTR-001–FTR-075; no validation/test rows read for this release.
- Inputs: see `manifest.json`; 53 canonical corpus chunk files hashed, 13895 chunk IDs loaded.
- Reconciliation: English question and answer 75/75 exact; passage 70/75 exact; FTR-044–FTR-048 differ only because the no-gold notices are Turkish vs English.
- Gold status: 140 required evidence components unresolved; 18 questions have exact passage candidates; 0 questions have complete component mapping.
- Failures: an earlier reconciliation attempt compared JSON fields against the Turkish source-form columns and yielded invalid mismatch counts; corrected by mapping the first 50 to the TR–EN English-question/answer sheet and archived benchmark passage/source columns, and the last 25 to the English 150 workbook. A console listing raised a Windows `cp1254` UnicodeEncodeError after output began; no files were changed, and the same read-only query succeeded with UTF-8 stdout. No secrets were accessed or logged.
- Kaggle status: no dataset upload, notebook submission, smoke run, or experiment; Kaggle run ID: none.
- Metadata workbook count check: the worksheet has 53 rows including the header and 52 source records; all 52 document filenames match the 52 canonical corpus chunk files. This corrects the earlier draft wording that called these 53 source records.
- An intermediate read-only summary command raised `NameError` from a malformed count expression after printing the verified row totals; no files changed. The counts were recomputed with a corrected command.
- Affected files: only new v7 output directory and this new builder script. Existing v2/v3 and human review forms were not modified.
