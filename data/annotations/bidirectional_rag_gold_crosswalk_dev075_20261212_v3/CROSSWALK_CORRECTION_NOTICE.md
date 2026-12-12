# Correction notice — component linkage is incomplete

Date: 2026-12-12. This notice qualifies the development-only crosswalk in this directory. Do not treat it as a completed, component-adjudicated gold set or as authorization to run retrieval metrics.

## Audit finding

- `chunk_classification.csv` contains 760 development candidate rows, but all 760 have an empty `gold_component_id`. Its STRICT_GOLD label denotes an exact question-level gold-passage text match only; it does not show which answer component that chunk supports.
- The component table contains 167 answer-derived rows. Three literal matches are the standalone response word `No.` (FTR-026, FTR-050, FTR-051), which is response polarity, not clinical evidence. These must not count as evidence-component coverage.
- Consequently, the earlier component coverage figure is not valid as evidence coverage. After removing standalone Yes/No response tokens, no answer component has a verified component-to-chunk link in this release. The 27 exact passage/chunk rows across 18 questions remain useful candidate findings, but their component linkage and expert review are unresolved.
- All 75 questions remain excluded from primary component-level retrieval metrics. No retrieval, generation, memory, or metric run has been performed.

## Root cause and correction path

The source candidate export was question-level; the freeze step filtered and copied those rows without asserting that each candidate had a nonempty component link. Answer segmentation also retained standalone Yes/No polarity tokens as if they were evidence components. A corrected, separately versioned mapping must construct question × required passage/answer component × candidate chunk rows, remove response-polarity-only components, map exact support to each component, and leave semantic-only/uncertain cases UNRESOLVED. Do not overwrite this release or promote prior v3 suggestions automatically.

The previously created Kaggle notebook fails closed; no invalid component mapping was uploaded. Data-sharing rights remain unverified, so no guideline-derived text or benchmark data may be uploaded pending documented permission.
