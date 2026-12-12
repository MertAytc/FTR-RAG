"""Attach the existing component-review candidate pool to the dev075 audit.

Only source quotes and exact passage matching are verified here. The existing
review forms are unreviewed proposals, not expert adjudication.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "data/annotations/bidirectional_rag_gold_crosswalk_dev075_20261212_v7"
EXPERT = ROOT / "data/annotations/bidirectional_rag_gold_20261212"
CORPUS = ROOT / "data/processed/chunks_context_tables_v1_workbook_metadata"
OUT = ROOT / "data/annotations/bidirectional_rag_gold_crosswalk_dev075_20261212_v8"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("\u00ad", "").replace("\u00a0", " ")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    questions = read_jsonl(BASE / "question_crosswalk.jsonl")
    components = read_jsonl(BASE / "question_component_crosswalk.jsonl")
    candidates = read_jsonl(BASE / "chunk_classification.jsonl")
    eligibility = read_jsonl(BASE / "pilot_question_eligibility.jsonl")
    reconciliation = read_jsonl(BASE / "excel_json_reconciliation.jsonl")
    metadata_crosscheck = read_jsonl(BASE / "guideline_metadata_crosscheck.jsonl")
    if len(questions) != 75 or len(components) != 167 or len(candidates) != 760:
        raise RuntimeError("Scope/count guard failed for the frozen dev075 inputs.")
    qids = {q["question_id"] for q in questions}
    expected = {f"FTR-{i:03d}" for i in range(1, 76)}
    if qids != expected or any(r.get("split") != "development" for r in candidates):
        raise RuntimeError("Only FTR-001–FTR-075 development rows are allowed.")

    proposal = [r for r in read_csv(EXPERT / "expert_chunk_candidate_review.csv") if r["split"] == "development"]
    review_components = [r for r in read_csv(EXPERT / "expert_component_review.csv") if r["split"] == "development"]
    review_1 = [r for r in read_csv(EXPERT / "expert_1_chunk_review.csv") if r["split"] == "development"]
    review_2 = [r for r in read_csv(EXPERT / "expert_2_chunk_review.csv") if r["split"] == "development"]
    adjudication = [r for r in read_csv(EXPERT / "adjudication.csv") if r["split"] == "development"]
    if len(proposal) != 760 or len(review_components) != 75:
        raise RuntimeError("Unexpected candidate or component review row count.")
    proposal_by_pair = {(r["question_id"], r["chunk_id"]): r for r in proposal}
    if len(proposal_by_pair) != len(proposal):
        raise RuntimeError("Duplicate question/chunk keys in review candidate file.")

    # Fetch only the 621 unique candidate chunk IDs. This avoids scanning every
    # corpus chunk for every question and makes the source check deterministic.
    needed_ids = {r["chunk_id"] for r in proposal}
    chunk_text: dict[str, str] = {}
    corpus_hashes: dict[str, str] = {}
    corpus_files = sorted(CORPUS.glob("*.chunks.json"))
    for path in corpus_files:
        corpus_hashes[path.name] = sha256(path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for chunk in data.get("chunks", []):
            cid = str(chunk.get("chunk_id") or chunk.get("id") or "")
            if cid in needed_ids:
                chunk_text[cid] = str(chunk.get("text") or "")
    if needed_ids != set(chunk_text):
        missing = sorted(needed_ids - set(chunk_text))
        raise RuntimeError(f"Candidate IDs absent from selected canonical corpus: {len(missing)}")

    qref = {r["question_id"]: r for r in questions}
    enriched = []
    proposal_counts = Counter()
    exact_by_proposal = Counter()
    for row in candidates:
        key = (row["question_id"], row["chunk_id"])
        source = proposal_by_pair.get(key)
        if not source:
            raise RuntimeError(f"Review candidate missing for {key}")
        raw_proposal = source.get("class_proposal") or "NO_PRIOR_CLASS"
        proposal_counts[raw_proposal] += 1
        quote_core = norm((source.get("evidence_quote") or "").replace("…", " ").replace("...", " "))
        quote_verified = bool(quote_core and quote_core in norm(chunk_text[source["chunk_id"]]))
        q = qref[row["question_id"]]
        gold_passage_exact = bool(norm(q["gold_passage_reference"]) and norm(q["gold_passage_reference"]) in norm(chunk_text[source["chunk_id"]]))
        if gold_passage_exact != (row["class"] == "STRICT_GOLD"):
            raise RuntimeError(f"Passage class and canonical recheck differ for {key}")
        if gold_passage_exact:
            exact_by_proposal[raw_proposal] += 1
        row.update({
            "candidate_review_form_component_id": source["gold_component_id"],
            "candidate_review_form_component_text": source["component_description"],
            "candidate_review_component_scope": "whole_answer_composite_C01; not linked to the 167 granular answer components",
            "candidate_proposal_label_unreviewed": source.get("class_proposal") or "",
            "candidate_proposal_source": source.get("proposal_source") or "",
            "candidate_proposal_rationale_unreviewed": source.get("rationale") or "",
            "candidate_evidence_quote": source.get("evidence_quote") or "",
            "candidate_evidence_quote_verified_in_canonical_chunk": quote_verified,
            "candidate_expert_1_label": source.get("expert_1_label") or "",
            "candidate_expert_2_label": source.get("expert_2_label") or "",
            "candidate_consensus_label": source.get("consensus_label") or "",
            "candidate_review_status": source.get("review_status") or "",
            "granular_answer_component_link_status": "UNRESOLVED; broad C01 is not interchangeable with answer subcomponents",
        })
        row["primary_metric_eligible"] = False
        if not quote_verified:
            row["rationale"] += " Candidate evidence quote did not verify as a contiguous normalized excerpt."
            row["class"] = "UNRESOLVED"
        enriched.append(row)

    # The detailed crosswalk has 167 answer-derived rows; preserve all as
    # unresolved until each quote is explicitly assigned to a granular claim.
    for row in components:
        row["candidate_review_schema_note"] = "Review forms use one broad C01 whole-answer description per question; their chunk candidates have not been adjudicated against this finer component split."
        row["granular_component_status"] = "UNRESOLVED" if row["evidence_required_for_recall"] else "excluded_polarity_only"
        row["primary_metric_eligible"] = False

    # Verify the review forms really remain blank; never present a proposal as
    # a reviewer decision.
    resolved_forms = sum(bool(r.get("review_status") == "resolved") for r in adjudication)
    nonblank_expert_labels = sum(bool(r.get("expert_1_label") or r.get("expert_2_label")) for r in proposal)
    if resolved_forms or nonblank_expert_labels:
        raise RuntimeError("Unexpected populated expert review fields; require manual reconciliation before release.")

    OUT.mkdir(parents=True, exist_ok=False)
    for name, rows in (("question_crosswalk", questions),
                       ("question_component_crosswalk", components),
                       ("chunk_classification", enriched),
                       ("excel_json_reconciliation", reconciliation),
                       ("guideline_metadata_crosscheck", metadata_crosscheck),
                       ("pilot_question_eligibility", eligibility)):
        write_jsonl(OUT / f"{name}.jsonl", rows)
        write_csv(OUT / f"{name}.csv", rows)
    (OUT / "summary.md").write_text("", encoding="utf-8")
    strict_rows = [r for r in enriched if r["class"] == "STRICT_GOLD"]
    strict_q = sorted({r["question_id"] for r in strict_rows})
    labels = Counter(r["class"] for r in enriched)
    components_unresolved = sum(r["evidence_required_for_recall"] and r["component_status"] == "UNRESOLVED" for r in components)
    polarity_count = sum(not r["evidence_required_for_recall"] for r in components)
    proposal_review_status = Counter(r.get("review_status", "") for r in proposal)
    summary = f"""# FTR-001–FTR-075 crosswalk with linked candidate review pool (v8)

Created: {datetime.now(timezone.utc).isoformat()}

This release supersedes v7 by joining the pre-existing development-only expert review candidate files and verifying their quotes against the canonical chunk corpus. It remains an automated/assisted crosswalk based on expert-supplied workbook references; it is not independent expert adjudication. No validation/test rows are included.

## Component and candidate counts

- Original crosswalk: 396 component rows across 200 questions; first-75 slice: 167 rows, comprising {components_unresolved} required evidence components and {polarity_count} answer-polarity-only entries.
- Granular required component statuses: {components_unresolved} `UNRESOLVED`; no strict/acceptable/partial/rejected component label is asserted because candidate review forms use one broad C01 whole-answer description per question, not the 167 finer answer components.
- Linked review candidate rows: {len(enriched)}, from 75 development questions; {len(needed_ids)} unique chunk IDs. All {len(enriched)} row-level IDs exist in the selected 13,895-chunk corpus. The 760 evidence quotes were directly verified in their canonical chunks: {sum(bool(r['candidate_evidence_quote_verified_in_canonical_chunk']) for r in enriched)}/{len(enriched)}.
- Candidate-level rechecked labels: {json.dumps(dict(labels), ensure_ascii=False)}. `STRICT_GOLD` means the full English gold passage matches the canonical chunk after conservative normalization. This is passage-level only, not complete answer-component coverage.
- Questions with at least one exact-passage candidate: {len(strict_q)} ({', '.join(strict_q)}). Questions with all granular evidence components mapped: 0. The prior “31 strict questions” figure is not supported for this scope.

## Earlier review-form proposals (not adjudications)

- Existing candidate proposals: {json.dumps(dict(proposal_counts), ensure_ascii=False)}.
- Full passage rechecks within those proposals: {json.dumps(dict(exact_by_proposal), ensure_ascii=False)}. Prior labels remain separately recorded and are never promoted automatically.
- Candidate review status: {json.dumps(dict(proposal_review_status), ensure_ascii=False)}; expert-1/expert-2 labels populated: {nonblank_expert_labels}; resolved consensus rows: {resolved_forms}.
- The detailed v3 crosswalk and candidate review forms use different component granularity: 167 answer-derived components versus 75 broad C01 full-answer descriptions. Candidate quotes/chunk IDs are review leads only until they are assigned to the correct required subcomponent.

## Gold source, metadata and answerability

Excel reconciliation: English question {sum(r['english_question_match'] for r in questions)}/75 exact; English answer 75/75 exact; gold passage 70/75 exact. FTR-044–FTR-048 differ only because the archived workbook has Turkish “no gold passage” notices while the English JSON has translated notices. The 51–75 English workbook fields and guideline metadata match the JSON. The 52-record guideline metadata workbook and canonical corpus document names map 52/52; all 27 exact-passage candidate rows have matching source year, while 14/27 chunk start pages equal the expert page field. All title/section/page disagreements remain displayed for manual check.

Answerability in this slice: 65 answerable by source label, 5 require additional context, and 5 are outside the corpus/abstain. These ten are kept separate from retrieval recall. Even among the 65 nominally answerable questions, no question has complete granular evidence mapping, so the valid gold denominator is currently zero.

## Decision

Do not launch Kaggle yet. The gold gate remains blocked by component-level assignment/review and two-reviewer consensus. Separately, redistribution rights for guideline-derived text are not documented, the exact Dense index for the selected corpus is missing, and the Kaggle model/runtime and A–F runner are not frozen/reviewed. No Kaggle data upload, retrieval, BM25, generation, memory, or metric run occurred.
"""
    (OUT / "summary.md").write_text(summary, encoding="utf-8")

    correction = """# Correction note: v8 candidate review linkage

Commit `4737227` published v7, a scoped correction based on the frozen crosswalk tables. During the subsequent source audit, the existing `expert_chunk_candidate_review.csv` was found to contain 760 development candidate rows with broad per-question C01 references and evidence quotes. V7 did not join that separate review pool. V8 adds those rows, preserves their proposal labels as unreviewed, directly verifies every quote and canonical chunk ID, and documents the component-granularity mismatch. No v7 output or human review form was overwritten.

The exact-passage candidate count remains 27 chunk rows across 18 questions. These rows are not complete answer-component gold. All 140 granular evidence components remain unresolved; 27 yes/no polarity-only rows remain outside evidence recall. No pilot was run.
"""
    (OUT / "CORRECTION_NOTE.md").write_text(correction, encoding="utf-8")
    log = f"""# v8 crosswalk execution log

- Date: {datetime.now(timezone.utc).isoformat()}; scope exactly FTR-001–FTR-075.
- Inputs: v7 crosswalk, `expert_chunk_candidate_review.csv`, component review, expert-1/expert-2 chunk forms, adjudication file, and 52 canonical chunk files; hashes in manifest.
- Candidate rows: 760; unique candidate chunk IDs: {len(needed_ids)}; canonical IDs found: {len(chunk_text)}; exact candidate quote checks: {sum(bool(r['candidate_evidence_quote_verified_in_canonical_chunk']) for r in enriched)}/760.
- Exact gold-passage chunks: {len(strict_rows)} across {len(strict_q)} questions. Full granular answer-component coverage: 0 questions.
- Proposal labels remain unreviewed: {json.dumps(dict(proposal_counts), ensure_ascii=False)}; no expert labels or consensus filled.
- Failed exploratory command: an inefficient all-questions-by-all-chunks comparison was stopped before completion; it wrote no files. The optimized check loaded only {len(needed_ids)} unique IDs and completed successfully. No impact to data or labels.
- No Kaggle upload, notebook execution, model call, retrieval, generation, memory write, or metric calculation; run ID none.
"""
    (OUT / "execution_log.md").write_text(log, encoding="utf-8")

    inputs = [BASE / "manifest.json", EXPERT / "expert_chunk_candidate_review.csv",
              EXPERT / "expert_component_review.csv", EXPERT / "expert_1_chunk_review.csv",
              EXPERT / "expert_2_chunk_review.csv", EXPERT / "adjudication.csv"]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {"split": "development", "ids": sorted(expected), "question_count": 75},
        "crosswalk_type": "automated/assisted; not independent expert adjudication",
        "method": "Join development-only review candidates by question/chunk; verify each quote in the canonical chunk; promote only a complete exact expert gold passage to passage-level STRICT_GOLD; retain every previous proposed label as unreviewed; do not map broad C01 to granular answer components.",
        "input_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs},
        "canonical_corpus_file_count": len(corpus_files),
        "canonical_corpus_chunk_count": 13895,
        "canonical_corpus_sha256": corpus_hashes,
        "candidate_review_row_count": len(enriched),
        "candidate_review_unique_chunk_ids": len(needed_ids),
        "candidate_chunk_ids_missing_from_canonical": sorted(needed_ids - set(chunk_text)),
        "candidate_quote_verification_count": sum(bool(r["candidate_evidence_quote_verified_in_canonical_chunk"]) for r in enriched),
        "candidate_label_counts_after_recheck": dict(labels),
        "prior_candidate_proposal_counts_unreviewed": dict(proposal_counts),
        "exact_passage_matches_within_prior_proposals": dict(exact_by_proposal),
        "exact_passage_candidate_question_ids": strict_q,
        "granular_required_components_unresolved": components_unresolved,
        "polarity_only_components_excluded": polarity_count,
        "questions_with_complete_granular_component_mapping": 0,
        "expert1_expert2_populated_rows": nonblank_expert_labels,
        "resolved_adjudication_rows": resolved_forms,
        "kaggle_upload": False,
        "kaggle_run_id": None,
        "kaggle_blockers": ["granular component review and two-reviewer consensus incomplete", "guideline-derived text redistribution rights undocumented", "matching Dense index missing", "Kaggle runtime and experiment runner not frozen/reviewed"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest["builder_script"] = Path(__file__).relative_to(ROOT).as_posix()
    manifest["builder_sha256"] = sha256(Path(__file__))
    manifest["output_sha256_excluding_manifest"] = {p.name: sha256(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"}
    manifest["validation"] = {
        "only_ftr_001_075": qids == expected,
        "candidate_rows_760": len(enriched) == 760,
        "all_candidate_chunk_ids_present": needed_ids == set(chunk_text),
        "all_evidence_quotes_verified": all(r["candidate_evidence_quote_verified_in_canonical_chunk"] for r in enriched),
        "no_retrieval_or_generation_run": True,
        "complete_questions": 0,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
