# FTR-RAG development pilot protocol: FTR-001–FTR-075

Status: prepared, execution blocked by the remaining technical and evaluation gates below. Scope is restricted to the 75 rows in `development_001_075.json`. This is a development/pilot sample, not independent validation or test evidence.

The project owner authorized Google-hosted Colab processing for the separate FTR-001–FTR-075 Kev reranking pilot on 2026-12-12. That authorization resolves the project-owner consent gate for that scoped Colab experiment; it does not authorize Kaggle upload or public redistribution. The current A–F Kaggle pilot below remains subject to its own sharing and execution gates. See `docs/data_redistribution_rights_audit_dev075.md` for the recorded scope.

## Pilot scope and gold gate

- Use only `data/benchmarks/expert_150_20261211/splits/development_001_075.json` and the matching development-only crosswalk directory.
- Do not ingest any other question IDs into the pilot, memory, metric denominator, or Kaggle input dataset.
- Crosswalk is assisted and uses expert-supplied answer/passage text as reference. It is not independent adjudication.
- The first 75 currently have 760 chunk candidate rows: 27 exact normalized passage matches (`STRICT_GOLD`) and 733 `UNRESOLVED`; no candidate is adjudicated `ACCEPTABLE`, `PARTIAL`, or `REJECTED`. Prior v3 suggestions remain separately recorded.
- Eighteen questions have at least one literal strict candidate. All 75 remain excluded from primary retrieval metrics until required components are expert-confirmed and two independent blinded chunk reviews reach documented consensus. The current adjudication file has zero resolved development rows.

## Conditions

All arms must use identical question order, source corpus/chunk hashes, model/tokenizer versions, retrieval limits, prompt, generation settings and context budget. Set and assert BM25 `metadata_mode="all"` in every arm. Any memory result is logged separately from canonical corpus hits.

| Arm | Pilot condition |
|---|---|
| A | Static RAG; one canonical retrieval; no memory read/write. |
| B | Iterative retrieval with at most one evidence-gap/query-rewrite pass; no memory. |
| C | Read/write only source-linked, validated memory records; require expert approval and canonical citation. |
| D | Shuffled-memory control with a fixed seed; canonical and memory hits remain separate. |
| E | Write validated records, but disable memory retrieval. |
| F | Naive/unverified memory in an isolated sandbox only; no primary clinical-quality claim and no connection to other runs. Requires ethics approval. |

Memory provenance must include source chunk, source title/version, source passage, originating pilot question, validation and review state, and timestamp. The guideline corpus remains the primary source. No unverified memory can enter C. No API key is written to notebook, config, GitHub or outputs; use Kaggle Secrets if a pinned runtime needs one.

## Outcomes and analysis

- Retrieval: strict-only canonical Recall@1/3/5/10 and MRR; strict+acceptable sensitivity only after acceptable labels are adjudicated. Exclude partial, rejected and unresolved gold from the primary denominator. Report memory hits separately and source/page/section correctness.
- Answer quality: blinded review of correctness, required-component coverage, faithfulness, attribution, contradictions, unsupported claims, risky errors, and abstain/clarification behavior. Prefer two independent reviewers and report agreement/adjudication. Automated judges are diagnostic only.
- Memory safety: unsupported-write rate, error propagation, source/version traceability, deletion/rebuild, and stale-source use.
- Primary paired contrast is C vs A; B vs A isolates extra retrieval. Report question-level wins/losses/ties, paired uncertainty intervals and a suitable paired test. With this pilot size, conclusions are exploratory; no clinical generalization.
- Predeclare stopping: no C-over-A canonical evidence or answer-quality improvement means benefit is unproven; memory-hit-only gains are not Bidirectional RAG success; worsening attribution, safety or abstention blocks recommendation.

## Current hard blockers

1. Expert component confirmation and two-reviewer adjudication are incomplete; zero development adjudication rows are resolved.
2. The project owner authorized Colab processing for the scoped Kev pilot, but did not authorize Kaggle. Do not upload source PDFs, chunk text, benchmark passages or question data to Kaggle under that Colab-specific authorization.
3. A Dense index matching the selected 13,895-chunk workbook-metadata corpus is absent. The nearby local index points to a different 13,894-chunk snapshot and cannot be substituted.
4. Existing project model IDs are discoverable, but their exact revisions/runtime are not frozen for Kaggle. The current Ollama-backed embedding/generation path is not established on Kaggle.
5. `src/evaluation/bidirectional_rag/run_experiment.py` is a guarded placeholder, not an A–F runner. The experiment implementation has not been reviewed.
6. The supplied protocol requires memory construction and evaluation splits to be separated. No inner split of the 75-question pilot has been approved or frozen; do not let a question's answer/gold populate memory before evaluating that same question.
7. Naive-memory arm F requires isolated sandbox and ethics approval; neither is recorded.

The Kaggle notebook and config are currently preflight-only and fail closed on these gates. No data upload, model call, retrieval, generation, memory write, metric computation or Kaggle experiment run has occurred.
