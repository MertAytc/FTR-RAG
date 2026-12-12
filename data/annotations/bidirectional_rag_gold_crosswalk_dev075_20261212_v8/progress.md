# FTR-RAG dev075 pilot — durable progress

Updated: 2026-12-12 (Europe/Istanbul)

## Resume point

- Repository: `MertAytc/FTR-RAG`
- Branch: `last_version_main`
- Last verified commit: `9b5a2d4af5db2e0acb8fb6fbd2e1cfa698fc019d` (`Record Colab access preflight`)
- At the checkpoint, `HEAD` matched `origin/last_version_main`. Fetch confirmed the remote branch still pointed to the same commit.
- The current worktree contains unrelated modified and untracked project files. Preserve them. If committing this task's progress, stage only this `progress.md` and the V8 `manifest.json` log-hash update.

## Completed and pushed

- V8 automated/assisted crosswalk and audit outputs are in this directory. Source references and artifact hashes are in `manifest.json`.
- Crosswalk commit `2cf955a` and Colab access-log commit `9b5a2d4` are on `last_version_main`.
- `colab_access_log.md` records the Colab CLI OAuth failure, browser inspection, and absence of data transfer or runtime allocation.
- The repository Graphify graph was checked and reused; no source files were changed to create it.

## Gold/crosswalk checkpoint

- Scope is exactly `FTR-001`–`FTR-075`, the development split. Validation and test questions are excluded.
- 167 rows fall within the first-75 slice of the source component crosswalk: 140 required evidence components and 27 answer-polarity-only entries. The polarity-only entries are excluded from retrieval recall.
- All 140 required evidence components remain `UNRESOLVED`; 0 questions have complete granular answer-component coverage. Thus the valid primary STRICT_GOLD denominator is 0 at this checkpoint.
- 760 question/chunk candidate rows (621 unique chunk IDs) were checked against the canonical corpus; all candidate IDs exist and all 760 quoted evidence snippets were verified in their canonical chunk text.
- 27 candidates across 18 questions contain an exact full expert passage. These are passage-level matches only and do not establish full answer-component coverage.
- Reviewer forms remain unreviewed: 0 expert-1/expert-2 labels populated and 0 consensus decisions. Prior proposed labels are not adjudications.
- Excel reconciliation found English questions 75/75 and answers 75/75 exact; passages 70/75 exact. FTR-044–048 are translated “no gold passage” notices and stay out-of-corpus/abstain cases.
- Do not treat previous “31 strict questions” as verified for this scope. See `summary.md` and the detailed crosswalk files.

## Colab checkpoint

- Chrome was navigated to the Colab homepage. It showed the personal Google account `mertaytac26@gmail.com`; earlier browser state had an education account. No intended dev075 notebook was selected, and no runtime was connected.
- Existing notebooks seen in Drive were not the dev075 pilot notebook. Do not run the unrelated first-50 notebook.
- `colab --version` is unsupported; `colab sessions`/`colab whoami` opened an OAuth authorization flow. The flow was aborted without consent or code entry. CLI credentials are not configured.
- No VM, Kaggle/Colab run ID, data upload, retrieval, generation, memory operation, or metric calculation exists.

## Blocking conditions before any cloud pilot

1. Two experts must review the granular components and candidate chunks, and consensus decisions must be saved. Keep unresolved and abstain cases explicit; do not manufacture gold.
2. Document written permission / rights clearance for transferring the guideline-derived corpus text to the selected cloud runtime. Changing Kaggle to Colab does not clear this gate.
3. Prepare and verify a matching Dense index, freeze model/runtime versions, review the A–F experiment runner, and freeze the memory-build/evaluation split and the ethics approval needed for the isolated unverified-memory arm.
4. Only after the gates are met, prepare/select the dev075 Colab notebook and assert `metadata_mode=all` at runtime. Save every run to a new run directory with config, code/data hashes, seed, and run ID. Validate all expected outputs before reporting.

## Restart instructions

1. Read this file and `summary.md`; inspect the current GitHub commit/branch and worktree before changing anything.
2. Confirm the crosswalk files and any newly supplied expert adjudication, rights documentation, runtime, and Dense-index files actually exist. Do not repeat the already-completed V8 quote verification unless its inputs/hashes changed.
3. Recompute pilot eligibility from the first-75 crosswalk only. If required components remain unresolved, keep them excluded from recall; state the effective denominator. Do not expand beyond FTR-001–FTR-075.
4. Do not allocate a Colab runtime or transfer corpus data until the rights and gold gates are cleared. Then continue with the existing protocol and frozen conditions; preserve the preflight log and create a new run folder.
5. At every interruption, append the last successful step, error/root cause, affected files, and next action here. Never describe a prepared notebook or partial run as a completed experiment.

## Not yet complete

The expert component adjudication, rights clearance, cloud experiment execution, output/metric validation, failure analysis, Turkish final report, and push of experiment/report artifacts remain outstanding. No experiment result is available.
