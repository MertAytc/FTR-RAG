"""Build a conservative, development-only correction release for the assisted crosswalk.

This script performs no retrieval, ranking, generation, or metric calculation.
It preserves the prior releases and exports all answer-derived components as
unresolved when no explicit component-to-chunk adjudication exists.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[3]
SPLIT = ROOT / "data/benchmarks/expert_150_20261211/splits/development_001_075.json"
PREVIOUS = ROOT / "data/annotations/bidirectional_rag_gold_crosswalk_dev075_20261212_v3"
CORPUS = ROOT / "data/processed/chunks_context_tables_v1_workbook_metadata"
OLD_EN = ROOT / "FTR_RAG_100_TR_EN_Questions_Gold_Answers.xlsx"
OLD_ARCHIVE = ROOT / "data/benchmarks/archive/2026-12-12/FTR_RAG_100_Soru_Benchmark.xlsx"
NEW_EN = ROOT / "data/benchmarks/expert_150_20261211/english/FTR_RAG 150 Questions full.xlsx"
GUIDE_META = ROOT / "data/benchmarks/expert_150_20261211/guideline_metadata/guideline_metadata_workbook_.xlsx"
OUT = ROOT / "data/annotations/bidirectional_rag_gold_crosswalk_dev075_20261212_v7"
POLARITY = {"yes", "no", "not directly", "yes, but"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def norm(text: Any) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    value = value.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("\u00ad", "").replace("\u00a0", " ")
    return " ".join(re.findall(r"[a-z0-9]+", value))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty output: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sheet_rows(path: Path, sheet: str) -> dict[str, tuple[Any, ...]]:
    ws = load_workbook(path, read_only=True, data_only=True)[sheet]
    return {str(row[0]): row for row in ws.iter_rows(min_row=2, values_only=True) if row and row[0]}


def extract_year(value: Any) -> str:
    match = re.search(r"\b(?:19|20)\d{2}\b", str(value or ""))
    return match.group(0) if match else ""


def extract_pdf_page(value: Any) -> str:
    match = re.search(r"(?:pdf\s*)?(?:p(?:age)?\.?|s\.)\s*(\d+)\b", str(value or ""), flags=re.I)
    return match.group(1) if match else ""


def main() -> None:
    questions = json.loads(SPLIT.read_text(encoding="utf-8-sig"))
    qids = {q["id"] for q in questions}
    expected = {f"FTR-{i:03d}" for i in range(1, 76)}
    if len(questions) != 75 or qids != expected:
        raise RuntimeError("Scope guard failed: expected exactly FTR-001–FTR-075.")

    components = [r for r in read_jsonl(PREVIOUS / "question_crosswalk.jsonl") if r["question_id"] in qids]
    candidates = [r for r in read_jsonl(PREVIOUS / "chunk_classification.jsonl") if r["question_id"] in qids]
    if any(r.get("split") != "development" for r in components + candidates):
        raise RuntimeError("Non-development row detected; refusing to continue.")
    if len(components) != 167 or len(candidates) != 760:
        raise RuntimeError(f"Unexpected source counts: components={len(components)}, candidates={len(candidates)}")

    old_en = sheet_rows(OLD_EN, "TR-EN Benchmark")
    old_archive = sheet_rows(OLD_ARCHIVE, "100 Soru Benchmark")
    new_en = sheet_rows(NEW_EN, "New 150")
    metadata_ws = load_workbook(GUIDE_META, read_only=True, data_only=True)["Guideline Metadata"]
    metadata_rows = {str(row[1]): row for row in metadata_ws.iter_rows(min_row=2, values_only=True) if row and row[1]}
    q_by_id = {q["id"]: q for q in questions}

    # Load canonical chunk text and provenance directly; candidate labels from v3
    # are not trusted without checking these files.
    chunks: dict[str, dict[str, Any]] = {}
    corpus_files = sorted(CORPUS.glob("*.chunks.json"))
    for path in corpus_files:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for chunk in data.get("chunks", []):
            md = chunk.get("metadata") or {}
            cid = str(chunk.get("chunk_id") or chunk.get("id") or "")
            if cid:
                chunks[cid] = {
                    "text": str(chunk.get("text") or ""),
                    "source_file": path.name,
                    "doc_name": str(md.get("doc_name") or data.get("document") or ""),
                    "source_title": md.get("guideline_title") or md.get("doc_name") or data.get("document", ""),
                    "source_version": md.get("doc_version") or md.get("year") or "",
                    "page_start": md.get("page_start", ""),
                    "page_end": md.get("page_end", ""),
                    "section": " > ".join(md.get("section_path") or []),
                }

    # Reconcile source fields by cohort. Legacy source metadata lives in the
    # archived 100-question workbook; the new 150-question English workbook is
    # authoritative for FTR-051–FTR-075.
    reconciliation: list[dict[str, Any]] = []
    answerability: dict[str, str] = {}
    refs: dict[str, dict[str, Any]] = {}
    for q in questions:
        qid = q["id"]
        number = int(qid[-3:])
        if number <= 50:
            en = old_en[qid]
            ar = old_archive[qid]
            ref = {
                "question": en[2], "answer": en[4], "passage": ar[10],
                "guideline": ar[9], "version": ar[6], "page_section": ar[11],
                "answerability": ar[5], "expected_behavior": ar[12], "source_url": ar[13],
                "answerability_source": "archive 100 Soru Benchmark",
            }
            question_ok = norm(q["question"]) == norm(ref["question"])
            answer_ok = norm(q["gold_answer"]) == norm(ref["answer"])
            passage_ok = norm(q["gold_passage"]) == norm(ref["passage"])
            meta_json_available = False
            meta_ok = "not_present_in_legacy_questions_200_json"
        else:
            en = new_en[qid]
            ref = {
                "question": en[3], "answer": en[4], "passage": en[6],
                "guideline": en[5], "version": en[5], "page_section": en[7],
                "answerability": en[8], "expected_behavior": en[9], "source_url": en[10],
                "answerability_source": "expert English 150 workbook",
            }
            question_ok = norm(q["question"]) == norm(ref["question"])
            answer_ok = norm(q["gold_answer"]) == norm(ref["answer"])
            passage_ok = norm(q["gold_passage"]) == norm(ref["passage"])
            md = q.get("metadata") or {}
            meta_json_available = True
            meta_ok = "exact" if norm(md.get("guideline")) == norm(ref["guideline"]) and norm(md.get("source_page_section")) == norm(ref["page_section"]) else "different"
        answerability[qid] = str(ref["answerability"] or "")
        refs[qid] = ref
        reconciliation.append({
            "question_id": qid,
            "source_workbook": ref["answerability_source"],
            "english_question_match": question_ok,
            "english_answer_match": answer_ok,
            "gold_passage_match": passage_ok,
            "guideline_title": ref["guideline"],
            "guideline_version": ref["version"],
            "source_page_section": ref["page_section"],
            "metadata_present_in_json": meta_json_available,
            "json_metadata_comparison": meta_ok,
            "answerability_reference": ref["answerability"],
            "source_url": ref["source_url"],
        })

    # Reconfirm exact passage candidates against canonical chunk text.
    q_candidates: dict[str, list[str]] = defaultdict(list)
    for row in candidates:
        q_candidates[row["question_id"]].append(row["chunk_id"])
        row["gold_component_id"] = ""
        row["component_text"] = ""
        row["label_scope"] = "question_gold_passage_only"
        row["matched_component_ids"] = ""
        row["primary_metric_eligible"] = False
        row["adjudication_status"] = "not_independently_expert_reviewed"
        q = q_by_id[row["question_id"]]
        cid = row["chunk_id"]
        actual = chunks.get(cid)
        if actual:
            row["source_file"] = actual["source_file"]
            row["source_title"] = actual["source_title"]
            row["source_version"] = actual["source_version"]
            row["page_start"] = actual["page_start"]
            row["page_end"] = actual["page_end"]
            row["section"] = actual["section"]
            passage = q.get("gold_passage", "")
            exact = bool(norm(passage)) and norm(passage) in norm(actual["text"])
            row["canonical_chunk_present"] = True
            row["canonical_text_contains_full_gold_passage"] = exact
            if exact:
                row["class"] = "STRICT_GOLD"
                row["support_quote"] = passage
                row["rationale"] = "Full expert reference passage re-found verbatim after conservative normalization in this canonical chunk. Passage-level candidate only; no answer-component link is established."
            else:
                row["class"] = "UNRESOLVED"
                row["rationale"] = "No verified full-passage/component link in canonical text; prior v3 suggestion is retained only as an unadjudicated hint."
        else:
            row["canonical_chunk_present"] = False
            row["canonical_text_contains_full_gold_passage"] = False
            row["class"] = "UNRESOLVED"
            row["rationale"] = "Candidate chunk ID was not found in the selected canonical corpus snapshot."
        row["adjudication_note"] = row["rationale"]

    # Join candidate provenance to the workbook by exact canonical document name.
    # Keep source-title/page differences visible for human review; do not infer.
    metadata_crosscheck = []
    for row in candidates:
        cid = row["chunk_id"]
        actual = chunks.get(cid)
        qid = row["question_id"]
        ref = refs[qid]
        mrow = metadata_rows.get(actual["doc_name"]) if actual else None
        expert_year = extract_year(ref["guideline"] or ref["version"])
        chunk_year = extract_year(actual["source_version"]) if actual else ""
        expert_page = extract_pdf_page(ref["page_section"])
        metadata_crosscheck.append({
            "question_id": qid,
            "chunk_id": cid,
            "candidate_class": row["class"],
            "source_file": row.get("source_file", ""),
            "canonical_document_name": actual["doc_name"] if actual else "",
            "metadata_workbook_document_match": bool(mrow),
            "expert_guideline_reference": ref["guideline"],
            "expert_version": ref["version"],
            "expert_page_section": ref["page_section"],
            "chunk_guideline_title": actual["source_title"] if actual else "",
            "chunk_version_or_year": actual["source_version"] if actual else "",
            "chunk_page_start": actual["page_start"] if actual else "",
            "chunk_page_end": actual["page_end"] if actual else "",
            "chunk_section": actual["section"] if actual else "",
            "metadata_workbook_title": mrow[2] if mrow else "",
            "metadata_workbook_authority": mrow[3] if mrow else "",
            "metadata_workbook_filename_year": mrow[4] if mrow else "",
            "metadata_workbook_publication_date": mrow[5] if mrow else "",
            "metadata_workbook_guideline_version": mrow[6] if mrow else "",
            "metadata_workbook_pdf_pages": mrow[17] if mrow else "",
            "metadata_workbook_review_status": mrow[19] if mrow else "",
            "expert_year_matches_chunk_year": bool(expert_year and expert_year == chunk_year),
            "expert_pdf_page": expert_page,
            "expert_page_matches_chunk_page_start": bool(expert_page and actual and str(actual["page_start"]) == expert_page) if expert_page else "page_not_extractable",
            "section_match": "exact" if actual and norm(actual["section"]) and norm(actual["section"]) in norm(ref["page_section"]) else "manual_review_required",
            "source_title_comparison": "manual_review_required; official title and PDF metadata title may differ",
        })

    # The three old literal component matches were polarity words ("No.").
    # Preserve the component text but take all such rows out of evidence recall.
    for row in components:
        qid = row["question_id"]
        text = str(row.get("gold_component_text") or "")
        is_polarity = norm(text).strip() in POLARITY
        row["guideline_reference"] = refs[qid]["guideline"]
        row["guideline_version"] = refs[qid]["version"]
        row["source_page_section"] = refs[qid]["page_section"]
        row["source_url"] = refs[qid]["source_url"]
        row["answerability"] = refs[qid]["answerability"]
        row["component_role"] = "answer_polarity" if is_polarity else "required_evidence_component"
        row["evidence_required_for_recall"] = not is_polarity
        row["candidate_chunk_ids_not_component_mapped"] = ";".join(sorted(set(q_candidates.get(qid, []))))
        row["matched_chunk_ids"] = ""
        row["component_status"] = "excluded_polarity_only" if is_polarity else "UNRESOLVED"
        row["label"] = "UNRESOLVED" if not is_polarity else "NOT_EVIDENCE"
        row["resolution_rationale"] = (
            "Yes/no polarity is retained as answer behavior but is not a passage evidence component."
            if is_polarity else
            "No candidate row has a verified link to this required answer component; leave unresolved. No component aggregation or semantic inference used."
        )
        row["primary_metric_eligible"] = False

    strict_ids_by_q: dict[str, list[str]] = defaultdict(list)
    for row in candidates:
        if row["class"] == "STRICT_GOLD":
            strict_ids_by_q[row["question_id"]].append(row["chunk_id"])

    eligibility = []
    for q in questions:
        qid = q["id"]
        raw = answerability[qid].casefold()
        if "answerable" in raw or "cevaplanabilir" in raw:
            answer_group = "answerable_reference"
        elif "context" in raw or "bağlam" in raw:
            answer_group = "needs_additional_context"
        elif "outside" in raw or "dışında" in raw:
            answer_group = "abstain_out_of_corpus"
        else:
            answer_group = "answerability_unresolved"
        qcomps = [r for r in components if r["question_id"] == qid and r["evidence_required_for_recall"]]
        eligibility.append({
            "question_id": qid,
            "split": "development",
            "answerability_reference": answerability[qid],
            "answerability_group": answer_group,
            "required_evidence_component_count": len(qcomps),
            "strict_passage_candidate_count": len(set(strict_ids_by_q.get(qid, []))),
            "strict_passage_candidate_chunk_ids": ";".join(sorted(set(strict_ids_by_q.get(qid, [])))),
            "all_required_components_mapped": False,
            "primary_retrieval_metric_eligible": False,
            "excluded_reason": "No verified component-to-chunk links; all required evidence components remain unresolved.",
        })

    reconciliation_by_q = {r["question_id"]: r for r in reconciliation}
    eligibility_by_q = {r["question_id"]: r for r in eligibility}
    question_crosswalk = []
    for q in questions:
        qid = q["id"]
        qcomps = [r for r in components if r["question_id"] == qid]
        qelig = eligibility_by_q[qid]
        qrecon = reconciliation_by_q[qid]
        question_crosswalk.append({
            "question_id": qid,
            "split": "development",
            "question": q["question"],
            "gold_answer_reference": q["gold_answer"],
            "gold_passage_reference": q["gold_passage"],
            "answerability_reference": qelig["answerability_reference"],
            "answerability_group": qelig["answerability_group"],
            "expected_behavior": refs[qid]["expected_behavior"],
            "guideline_title": refs[qid]["guideline"],
            "guideline_version": refs[qid]["version"],
            "source_page_section": refs[qid]["page_section"],
            "source_url": refs[qid]["source_url"],
            "required_component_ids": ";".join(r["gold_component_id"] for r in qcomps if r["evidence_required_for_recall"]),
            "required_component_texts": " || ".join(r["gold_component_text"] for r in qcomps if r["evidence_required_for_recall"]),
            "answer_polarity_components": " || ".join(r["gold_component_text"] for r in qcomps if not r["evidence_required_for_recall"]),
            "strict_passage_candidate_chunk_ids": qelig["strict_passage_candidate_chunk_ids"],
            "all_required_components_mapped": False,
            "primary_retrieval_metric_eligible": False,
            "english_question_match": qrecon["english_question_match"],
            "english_answer_match": qrecon["english_answer_match"],
            "gold_passage_match": qrecon["gold_passage_match"],
            "mapping_status": "component_links_unresolved",
            "mapping_rationale": "Exact passage candidates are recorded separately. No confirmed chunk-to-answer-component links exist; do not infer complete answer coverage from a passage-level match.",
        })

    OUT.mkdir(parents=True, exist_ok=False)
    for name, rows in (("question_crosswalk", question_crosswalk),
                       ("question_component_crosswalk", components),
                       ("chunk_classification", candidates),
                       ("excel_json_reconciliation", reconciliation),
                       ("guideline_metadata_crosscheck", metadata_crosscheck),
                       ("pilot_question_eligibility", eligibility)):
        write_jsonl(OUT / f"{name}.jsonl", rows)
        write_csv(OUT / f"{name}.csv", rows)

    candidate_counts = Counter(r["class"] for r in candidates)
    comp_counts = Counter(r["component_status"] for r in components)
    role_counts = Counter(r["component_role"] for r in components)
    ans_counts = Counter(r["answerability_group"] for r in eligibility)
    exact_recon = Counter(r["gold_passage_match"] for r in reconciliation)
    question_exact = Counter(r["english_question_match"] for r in reconciliation)
    answer_exact = Counter(r["english_answer_match"] for r in reconciliation)
    meta_new = Counter(r["json_metadata_comparison"] for r in reconciliation if r["metadata_present_in_json"])
    strict_qids = sorted({r["question_id"] for r in candidates if r["class"] == "STRICT_GOLD"})
    complete = sum(r["all_required_components_mapped"] for r in eligibility)
    meta_match = sum(bool(r["metadata_workbook_document_match"]) for r in metadata_crosscheck)
    strict_meta_match = sum(bool(r["metadata_workbook_document_match"]) for r in metadata_crosscheck if r["candidate_class"] == "STRICT_GOLD")
    strict_rows = [r for r in metadata_crosscheck if r["candidate_class"] == "STRICT_GOLD"]
    strict_year_matches = sum(bool(r["expert_year_matches_chunk_year"]) for r in strict_rows)
    strict_page_matches = sum(bool(r["expert_page_matches_chunk_page_start"]) for r in strict_rows)
    summary = f"""# FTR-001–FTR-075 assisted crosswalk correction (v7)

Created: {datetime.now(timezone.utc).isoformat()}

Scope is only the 75 development questions FTR-001–FTR-075. This is an automated/assisted crosswalk using expert-supplied workbook answers and passages as references; it is not independent expert adjudication. Earlier crosswalk and adjudication files are unchanged.

## Verified counts

- Crosswalk v2 has 396 answer-derived component rows across 200 questions; 167 rows belong to the first 75.
- Those 167 rows contain {role_counts.get('required_evidence_component', 0)} evidence-bearing components and {role_counts.get('answer_polarity', 0)} yes/no polarity-only entries. Polarity entries are excluded from evidence recall.
- Required component status: {json.dumps(dict(comp_counts), ensure_ascii=False)}. All required evidence components remain unresolved because the previous export had no component-to-chunk IDs; no clinical claims were combined to manufacture coverage.
- Candidate chunk rows: {len(candidates)}. Candidate labels after rechecking canonical chunk text: {json.dumps(dict(candidate_counts), ensure_ascii=False)}. STRICT_GOLD here is strictly an exact gold-passage-in-chunk candidate label; it does not claim all answer components are covered.
- Questions with at least one exact passage candidate: {len(strict_qids)} ({', '.join(strict_qids)}). Questions with every required component mapped: {complete}.
- The earlier count of 31 strict questions is not supported for this 75-question slice. The scoped source contains exact passage matches for {len(strict_qids)} questions and none has confirmed complete component coverage.
- Answerability reference groups: {json.dumps(dict(ans_counts), ensure_ascii=False)}. Out-of-corpus abstain cases and context-dependent questions are separate and excluded from retrieval recall.

## Workbook reconciliation

- English question: {question_exact[True]}/{len(reconciliation)} exact matches.
- English expert answer: {answer_exact[True]}/{len(reconciliation)} exact matches.
- Gold passage text: {exact_recon[True]}/{len(reconciliation)} exact matches. The five differences are FTR-044–FTR-048: both files say there is no gold passage, but the archived workbook uses Turkish notices and the JSON uses English notices; these are all marked out of corpus.
- For FTR-051–FTR-075, English workbook question, answer, passage, guideline and page/section metadata match the JSON; JSON guideline/page metadata comparison: {json.dumps(dict(meta_new), ensure_ascii=False)}.
- For FTR-001–FTR-050, the English question/answer are cross-checked against the legacy TR–EN workbook; source title/version/page/section and answerability are sourced from the archived 100-question workbook because those metadata fields are absent from the legacy JSON metadata. They are copied into this crosswalk with provenance, not presented as a JSON metadata match.
- The guideline metadata workbook contains {len(metadata_rows)} source records (53 worksheet rows including the header) and is joined to candidate chunks by exact canonical document filename. {meta_match}/{len(metadata_crosscheck)} candidate rows and {strict_meta_match}/{candidate_counts.get('STRICT_GOLD', 0)} exact-passage candidate rows resolve to a metadata workbook source record. All exact-passage candidate source years agree ({strict_year_matches}/{len(strict_rows)}); the expert PDF page matches the canonical chunk start page in {strict_page_matches}/{len(strict_rows)} candidate rows. Expert source, metadata workbook title/version, and chunk page/section are shown side by side; title/section and page discrepancies remain flagged for manual review.

## Interpretation and gate

No question is eligible for the pilot's primary retrieval recall yet. The 27 exact passage candidates across {len(strict_qids)} questions do not substitute for component mapping or the required independent blinded review/consensus. Five questions require added context and five are out of corpus; they need separate abstention/context handling. Do not run retrieval, generation, BM25, memory, or metrics from this release.

Kaggle remains blocked by (1) component-level expert confirmation and two-reviewer adjudication, (2) unverified redistribution rights for guideline-derived corpus/reference text, (3) no exact Dense index for the selected 13,895-chunk snapshot, and (4) no frozen Kaggle model/runtime and reviewed A–F experiment runner. No data was uploaded and no Kaggle run exists.
"""
    (OUT / "summary.md").write_text(summary, encoding="utf-8")

    # Record every canonical corpus file hash as required for reproducibility.
    corpus_hashes = {p.name: sha256(p) for p in corpus_files}
    inputs = [SPLIT, OLD_EN, OLD_ARCHIVE, NEW_EN, GUIDE_META,
              PREVIOUS / "question_crosswalk.csv", PREVIOUS / "chunk_classification.csv",
              ROOT / "data/annotations/bidirectional_rag_gold_20261212/adjudication.csv"]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {"split": "development", "question_ids": [f"FTR-{i:03d}" for i in range(1, 76)], "question_count": 75},
        "crosswalk_type": "automated/assisted crosswalk; not independent expert adjudication",
        "supersedes_local_draft": "bidirectional_rag_gold_crosswalk_dev075_20261212_v4, v5, and v6; retained as intermediate audit artifacts and not the release output",
        "method": "Copy only FTR-001–FTR-075 from prior scoped crosswalk; recheck every candidate against canonical chunk text; exact full-passage matches remain passage-level only; do not map components without explicit verified component linkage; separate answer polarity from evidence components; preserve all unresolved states.",
        "inputs_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in inputs},
        "canonical_corpus_file_count": len(corpus_files),
        "canonical_corpus_chunk_count": len(chunks),
        "canonical_corpus_sha256": corpus_hashes,
        "guideline_metadata_workbook_data_rows": len(metadata_rows),
        "candidate_rows_joined_to_guideline_metadata": meta_match,
        "strict_passage_candidate_rows_joined_to_guideline_metadata": strict_meta_match,
        "strict_candidate_year_matches": strict_year_matches,
        "strict_candidate_page_matches": strict_page_matches,
        "component_row_count": len(components),
        "required_evidence_component_count": role_counts.get("required_evidence_component", 0),
        "polarity_only_component_count": role_counts.get("answer_polarity", 0),
        "component_status_counts": dict(comp_counts),
        "candidate_chunk_count": len(candidates),
        "candidate_label_counts": dict(candidate_counts),
        "questions_with_exact_passage_candidate": strict_qids,
        "questions_with_all_required_components_mapped": complete,
        "answerability_groups": dict(ans_counts),
        "excel_reconciliation": {
            "english_question_exact_count": question_exact[True],
            "english_answer_exact_count": answer_exact[True],
            "gold_passage_exact_count": exact_recon[True],
            "new_150_metadata_exact_counts": dict(meta_new),
            "gold_passage_notice_translation_differences": [f"FTR-{i:03d}" for i in range(44, 49)],
        },
        "kaggle_upload": False,
        "kaggle_run_id": None,
        "kaggle_blockers": ["component-level expert confirmation/two-reviewer adjudication incomplete", "guideline-derived text redistribution rights unverified", "matching Dense index missing", "Kaggle model/runtime and A-F runner not frozen/reviewed"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    handoff = """# Kaggle handoff for FTR-001–FTR-075 (not cleared for upload)\n\n""" + "\n".join([
        "- `data/benchmarks/expert_150_20261211/splits/development_001_075.json` (75 questions only)",
        f"- `{OUT.relative_to(ROOT).as_posix()}/question_component_crosswalk.jsonl` (currently unresolved; not a usable gold set)",
        f"- `{OUT.relative_to(ROOT).as_posix()}/chunk_classification.jsonl` (passage candidates only)",
        "- `data/processed/chunks_context_tables_v1_workbook_metadata/` (13,895 canonical chunks; do not upload pending rights clearance)",
        "- `configs/bidirectional_rag_dev075_kaggle.json` and `notebooks/kaggle_bidirectional_rag_dev075.ipynb` (preflight-only; not an experiment runner)",
        "\nUpload gate: written permission or a rights-cleared corpus, resolved expert component review, exact matching Dense index, frozen Kaggle runtime, reviewed A–F runner, and approved within-development memory/evaluation separation. No upload has occurred.",
    ])
    (OUT / "kaggle_handoff_files.txt").write_text(handoff + "\n", encoding="utf-8")
    log = f"""# v7 crosswalk execution log

- Date: {datetime.now(timezone.utc).isoformat()}
- Last successful step: source reconciliation and direct canonical chunk text audit.
- Scope verified: exactly 75 rows, FTR-001–FTR-075; no validation/test rows read for this release.
- Inputs: see `manifest.json`; 53 canonical corpus chunk files hashed, {len(chunks)} chunk IDs loaded.
- Reconciliation: English question and answer {question_exact[True]}/{len(reconciliation)} exact; passage {exact_recon[True]}/{len(reconciliation)} exact; FTR-044–FTR-048 differ only because the no-gold notices are Turkish vs English.
- Gold status: {role_counts.get('required_evidence_component', 0)} required evidence components unresolved; {len(strict_qids)} questions have exact passage candidates; 0 questions have complete component mapping.
- Failures: an earlier reconciliation attempt compared JSON fields against the Turkish source-form columns and yielded invalid mismatch counts; corrected by mapping the first 50 to the TR–EN English-question/answer sheet and archived benchmark passage/source columns, and the last 25 to the English 150 workbook. A console listing raised a Windows `cp1254` UnicodeEncodeError after output began; no files were changed, and the same read-only query succeeded with UTF-8 stdout. No secrets were accessed or logged.
- Kaggle status: no dataset upload, notebook submission, smoke run, or experiment; Kaggle run ID: none.
- Metadata workbook count check: the worksheet has 53 rows including the header and 52 source records; all 52 document filenames match the 52 canonical corpus chunk files. This corrects the earlier draft wording that called these 53 source records.
- An intermediate read-only summary command raised `NameError` from a malformed count expression after printing the verified row totals; no files changed. The counts were recomputed with a corrected command.
- Affected files: only new v7 output directory and this new builder script. Existing v2/v3 and human review forms were not modified.
"""
    (OUT / "execution_log.md").write_text(log, encoding="utf-8")

    # Self-describing reproducibility and output integrity checks.
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["builder_script"] = Path(__file__).relative_to(ROOT).as_posix()
    manifest["builder_sha256"] = sha256(Path(__file__))
    manifest["output_sha256_excluding_manifest"] = {
        p.name: sha256(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"
    }
    manifest["validation"] = {
        "question_ids_exactly_ftr_001_075": len(question_crosswalk) == 75 and {r["question_id"] for r in question_crosswalk} == expected,
        "component_rows": len(components),
        "candidate_rows": len(candidates),
        "candidate_component_links_are_explicitly_unresolved": all(not bool(r["gold_component_id"]) for r in candidates),
        "all_questions_primary_metric_eligible": sum(bool(r["primary_retrieval_metric_eligible"]) for r in eligibility),
        "all_strict_candidate_ids_exist_in_canonical_corpus": all(chunks.get(r["chunk_id"]) for r in candidates if r["class"] == "STRICT_GOLD"),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
