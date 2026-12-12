# Data redistribution rights audit for the development pilot

Checked: 2026-12-12. This is a source-by-source evidence log, not a legal opinion or third-party permission grant. No guideline PDF or chunk text was uploaded as part of this audit.

## Project-owner authorization update

On 2026-12-12, the project owner explicitly authorized use of the repository's FTR-001–FTR-075 benchmark and guideline-derived passages in a Google-hosted Colab runtime for the Kev reranking pilot. Record this as project-owner authorization for this scoped experiment. The Colab owner-consent gate is therefore resolved; the pilot does not need to stop solely because this audit did not verify third-party licenses.

This authorization is not represented as a third-party license, a legal opinion, or permission to publicly redistribute the source material. It is scoped to processing the repository materials in Google Colab for the FTR-001–FTR-075 Kev pilot. It does not authorize uploading the data to Kaggle or another service, publishing the passages, or reusing them for a different purpose. Existing data-quality, gold-adjudication, model/runtime, and implementation gates remain separate.

## Sources represented among literal strict candidates

| Source family in the development crosswalk | Public rights evidence found | Source-level finding before project-owner authorization |
|---|---|---|
| APTA / APTA-Geriatrics CPGs | APTA states its published content is copyright protected and requires prior written approval unless otherwise noted. | Do not upload the affected chunks or reference passages without a written grant covering this use. |
| IWGDF 2023 | The organization says the guidelines can be freely downloaded and separately states copyright applies when using them. No redistribution license was found on the cited page. | Free download is not treated as permission to upload or redistribute extracted chunks. Hold. |
| European Stroke Organisation motor rehabilitation (Sage-published 2025 article) | The article states © European Stroke Organisation 2025 and points to Sage article-reuse permissions. No open redistribution grant was verified. | Hold the chunks and reference passages pending permission. |
| SCI physiotherapy guideline / related article | The CPG's full-text site and the research article are distinct materials. A secondary scholarly repository reports CC BY-NC-ND for the article, but the exact guideline's redistribution status was not established from the official guideline site in this check. | Do not assume the guideline chunks may be redistributed; hold pending explicit rights evidence. |
| VA/DoD stroke rehabilitation and lower-limb amputation CPGs | VA says government-produced materials on its websites are generally not copyright protected, but the government may hold transferred copyrights. The DoD cautions that government-hosted works can contain privately copyrighted material and that a public release does not itself transfer reuse rights. The CPGs identify VA/DoD work groups and U.S. Government Printing Office, but the review did not establish rights for every embedded item or each extracted chunk. | Potential government-work status is promising but not conclusive for this derived corpus. Do not upload until the corpus owner/rightsholder confirms the specific files/passages are cleared. |

The 18 questions with at least one exact-passage chunk match span the source families above. Most are APTA-related. Even the two VA/DoD-only candidates do not justify uploading the entire 13,895-chunk corpus, which contains many other guideline sources.

## Primary sources checked

- APTA copyright and reprint permissions: https://www.apta.org/web/copyright-permissions
- IWGDF 2023 guideline page: https://iwgdfguidelines.org/guidelines-2023/
- VA copyright policy: https://department.va.gov/copyright-policy/
- U.S. Copyright Act, 17 U.S.C. §105: https://www.govinfo.gov/content/pkg/USCODE-2024-title17/html/USCODE-2024-title17-chap1-sec105.htm
- DoD facility website copyright notice: https://facilities.health.mil/Content/website_notices_policies_disclaimers
- VA/DoD stroke guideline (official PDF): https://www.healthquality.va.gov/HEALTHQUALITY/guidelines/Rehab/stroke/VADoD-2024-Stroke-Rehab-CPG-Full-CPG_final_508.pdf
- VA/DoD lower-limb amputation guideline (official PDF): https://www.healthquality.va.gov/guidelines/Rehab/amp/LLA-CPG_2024-Guideline_final_20250110.pdf
- SCI physiotherapy guideline site: https://sciptguide.com/
- Springer article describing the SCI guideline: https://www.nature.com/articles/s41393-025-01088-8
- European Stroke Organisation motor-rehabilitation guideline, © ESO 2025: https://journals.sagepub.com/doi/10.1177/23969873251338142

## Current handling decision

- For the FTR-001–FTR-075 Kev pilot in Google-hosted Colab, project-owner authorization is recorded above and the owner-consent upload gate is removed.
- The source-by-source findings above remain an audit trail; they are not third-party license verification.
- Kaggle remains outside the authorization scope. Do not upload the corpus, chunk text, annotations, or benchmark references to Kaggle under this Colab-specific authorization.
- Public redistribution and use outside the scoped pilot are not authorized by this record.
- The current 13,895-chunk corpus snapshot must remain intact for this experiment. Do not substitute a smaller source subset and describe it as the same corpus.
