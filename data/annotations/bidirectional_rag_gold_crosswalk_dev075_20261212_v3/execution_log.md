# FTR-001–FTR-075 pilot execution and error log

Updated: 2026-12-12 (Europe/Istanbul)

No Kaggle pilot notebook execution has been started. Therefore there is no Kaggle run ID, no smoke-run result, no full-pilot result, and no experiment output to download. Do not interpret the local preflight checks as experiment results.

## Access check issue

| Item | Record |
|---|---|
| Failed command | `python .../kaggle_skill.py credentials --verify` |
| Error | The skill reported `[FAIL] Kaggle did not accept what is configured` and `doctor` reported the Kaggle CLI executable was not found. No credential value was printed or logged. |
| Root cause | `kaggle.exe` existed in the current user's Python 3.14 `Scripts` directory, but the running Codex process did not have that directory on its inherited PATH. |
| Correction | Added the Scripts directory to the user's persistent PATH and invoked the CLI by full path in the existing process. |
| Retry result | `kaggle.exe --version` returned `Kaggle CLI 2.2.5`; `kaggle.exe datasets list --mine --page-size 1` successfully read the signed-in account's dataset list. Account read access is confirmed. Notebook push/run access has not been exercised. |
| Last successful step | Kaggle account dataset list read via the full executable path. |
| Kaggle run ID | None; no notebook was submitted or run. |
| Affected project files | None from the failed access check. The user PATH setting changed; no Kaggle secrets or token values were read or logged. |
| Possible impact | Account read access is verified; the skill's `doctor` in the already-running Codex environment may continue to show CLI missing until that process receives the refreshed PATH. Use the full executable path or restart the host process. |

## Pilot execution gate

The Kaggle notebook is intentionally preflight-only and fail-closed. Execution remains blocked by the gates in `configs/bidirectional_rag_dev075_kaggle.json`: guideline-derived corpus redistribution permission, two-expert gold adjudication, matching Dense index, frozen model/runtime, implemented/reviewed A–F runner, memory-build/evaluation separation, and isolated-sandbox approval for naive-memory arm F. No experimental condition, metric, or answer has been generated.
