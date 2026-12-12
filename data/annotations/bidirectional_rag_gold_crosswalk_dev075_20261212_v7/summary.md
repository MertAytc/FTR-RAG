# FTR-001–FTR-075 assisted crosswalk correction (v7)

Created: 2026-12-12T10:30:54.663478+00:00

Scope is only the 75 development questions FTR-001–FTR-075. This is an automated/assisted crosswalk using expert-supplied workbook answers and passages as references; it is not independent expert adjudication. Earlier crosswalk and adjudication files are unchanged.

## Verified counts

- Crosswalk v2 has 396 answer-derived component rows across 200 questions; 167 rows belong to the first 75.
- Those 167 rows contain 140 evidence-bearing components and 27 yes/no polarity-only entries. Polarity entries are excluded from evidence recall.
- Required component status: {"UNRESOLVED": 140, "excluded_polarity_only": 27}. All required evidence components remain unresolved because the previous export had no component-to-chunk IDs; no clinical claims were combined to manufacture coverage.
- Candidate chunk rows: 760. Candidate labels after rechecking canonical chunk text: {"UNRESOLVED": 733, "STRICT_GOLD": 27}. STRICT_GOLD here is strictly an exact gold-passage-in-chunk candidate label; it does not claim all answer components are covered.
- Questions with at least one exact passage candidate: 18 (FTR-005, FTR-006, FTR-007, FTR-008, FTR-009, FTR-010, FTR-011, FTR-018, FTR-021, FTR-025, FTR-026, FTR-050, FTR-051, FTR-052, FTR-053, FTR-054, FTR-056, FTR-058). Questions with every required component mapped: 0.
- The earlier count of 31 strict questions is not supported for this 75-question slice. The scoped source contains exact passage matches for 18 questions and none has confirmed complete component coverage.
- Answerability reference groups: {"answerable_reference": 65, "needs_additional_context": 5, "abstain_out_of_corpus": 5}. Out-of-corpus abstain cases and context-dependent questions are separate and excluded from retrieval recall.

## Workbook reconciliation

- English question: 75/75 exact matches.
- English expert answer: 75/75 exact matches.
- Gold passage text: 70/75 exact matches. The five differences are FTR-044–FTR-048: both files say there is no gold passage, but the archived workbook uses Turkish notices and the JSON uses English notices; these are all marked out of corpus.
- For FTR-051–FTR-075, English workbook question, answer, passage, guideline and page/section metadata match the JSON; JSON guideline/page metadata comparison: {"exact": 25}.
- For FTR-001–FTR-050, the English question/answer are cross-checked against the legacy TR–EN workbook; source title/version/page/section and answerability are sourced from the archived 100-question workbook because those metadata fields are absent from the legacy JSON metadata. They are copied into this crosswalk with provenance, not presented as a JSON metadata match.
- The guideline metadata workbook contains 52 source records (53 worksheet rows including the header) and is joined to candidate chunks by exact canonical document filename. 760/760 candidate rows and 27/27 exact-passage candidate rows resolve to a metadata workbook source record. All exact-passage candidate source years agree (27/27); the expert PDF page matches the canonical chunk start page in 14/27 candidate rows. Expert source, metadata workbook title/version, and chunk page/section are shown side by side; title/section and page discrepancies remain flagged for manual review.

## Interpretation and gate

No question is eligible for the pilot's primary retrieval recall yet. The 27 exact passage candidates across 18 questions do not substitute for component mapping or the required independent blinded review/consensus. Five questions require added context and five are out of corpus; they need separate abstention/context handling. Do not run retrieval, generation, BM25, memory, or metrics from this release.

Kaggle remains blocked by (1) component-level expert confirmation and two-reviewer adjudication, (2) unverified redistribution rights for guideline-derived corpus/reference text, (3) no exact Dense index for the selected 13,895-chunk snapshot, and (4) no frozen Kaggle model/runtime and reviewed A–F experiment runner. No data was uploaded and no Kaggle run exists.
