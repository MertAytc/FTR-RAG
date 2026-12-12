# FTR-RAG dev075 pilot — durable progress (v9)

Updated: 2026-12-12 (Europe/Istanbul)

## Resume point
- Repository `MertAytc/FTR-RAG`; branch `last_version_main`; HEAD and origin verified at `8470fd0e39838faf65cb218ca4a3bc002e8e3a7e` before v9 files.
- Preserve all pre-existing modified/untracked files. v9 is a new versioned directory; v8 and human-review forms are unchanged.
- Graphify graph exists and was reused. `graphify explain src/retrieval/bm25_retriever.py::BM25Retriever` succeeded. Package 0.9.120 is older than skill 0.9.129; graph may omit newer untracked files.

## Completed
- v9 artifacts committed and pushed to `origin/last_version_main`: `9af9bfe2e9039717aa10f3e437f8ff9a9034c7a7`; remote verification matched this commit.
- User authorized assistant-assisted crosswalk completion; independent expert adjudication is not claimed or required for this assistant-generated artifact.
- Inspected FTR-001–075 component rows and directly mapped only components supported by inspected canonical chunks. Required evidence counts: 6 STRICT_GOLD, 1 ACCEPTABLE, 0 PARTIAL, 0 REJECTED, 133 UNRESOLVED.
- FTR-009 is fully mapped and answerable; two strict components, one chunk, p.4 Motor skills. It is the sole recall-eligible question (n=1).
- FTR-042 is fully mapped (4 strict, 1 acceptable), but source answerability expects Clarify/additional context; report outside recall.
- Source-level CC BY 4.0 checked for these two articles only. See `rights_audit.md`.

## Not completed / blockers
- No Colab runtime, notebook run, transfer, retrieval, BM25, generation, memory, metric calculation, or run ID.
- The 13,895-chunk fixed corpus has mixed/unverified source rights; two open articles do not clear full corpus transfer. A two-document corpus would change the frozen experiment corpus.
- No matching Dense index artifact is present. `metadata_mode=all` was not runtime-asserted. Condition D remains blocked without ethics/institutional approval.
- At n=1, future pilot statistics are descriptive only; no inferential or generalizable claim.

## Restart
1. Recheck this progress file, v9 artifacts/manifest, Git branch, HEAD, worktree, and actual Colab runtime state.
2. Do not transfer data until full fixed-corpus rights and matching Dense-index permission/hash parity are documented.
3. Once cleared, create a unique run directory; assert live BM25 `metadata_mode=all`; smoke-test then run only FTR-001–075. Keep Clarify/abstain cases out of recall.
4. Log run ID, code/config/data hashes, outputs, failures and restart point. Never report a partial run as complete.
