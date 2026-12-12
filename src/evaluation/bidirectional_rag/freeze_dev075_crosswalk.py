"""Freeze a development-only view of the assisted crosswalk for the Kaggle pilot."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SPLIT = ROOT / "data/benchmarks/expert_150_20261211/splits/development_001_075.json"
SOURCE = ROOT / "data/annotations/bidirectional_rag_gold_crosswalk_20261212_v2"
EXPERT = ROOT / "data/annotations/bidirectional_rag_gold_20261212"
OUT = ROOT / "data/annotations/bidirectional_rag_gold_crosswalk_dev075_20261212_v3"
CORPUS = ROOT / "data/processed/chunks_context_tables_v1_workbook_metadata"
LABELS = {"STRICT_GOLD", "ACCEPTABLE", "PARTIAL", "REJECTED", "UNRESOLVED"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write an empty table: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    questions = json.loads(SPLIT.read_text(encoding="utf-8-sig"))
    qids = {str(q["id"]) for q in questions}
    expected = {f"FTR-{i:03d}" for i in range(1, 76)}
    if len(questions) != 75 or qids != expected:
        raise RuntimeError("Development pilot must contain exactly FTR-001 through FTR-075.")

    qrows = [r for r in read_csv(SOURCE / "question_crosswalk.csv") if r["question_id"] in qids]
    crows = [r for r in read_csv(SOURCE / "chunk_classification.csv") if r["question_id"] in qids]
    if {r["split"] for r in qrows + crows} - {"development"}:
        raise RuntimeError("Non-development row entered the pilot crosswalk.")

    for row in crows:
        label = row["class"]
        if label not in LABELS:
            raise RuntimeError(f"Unexpected machine crosswalk label: {label}")
        row["adjudication_status"] = "not_independently_expert_reviewed"
        row["primary_metric_eligible"] = "false"
        if label == "UNRESOLVED":
            row["adjudication_note"] = (
                "Prior v3/lexical proposal is not accepted as gold; semantic support and direction, "
                "population, strength, evidence level, thresholds and exceptions need expert review."
            )
        else:
            row["adjudication_note"] = (
                "Exact normalized gold-passage text found in canonical chunk by assisted crosswalk; "
                "still requires independent expert review before primary metrics."
            )

    strict_by_q: dict[str, list[str]] = defaultdict(list)
    for row in crows:
        if row["class"] == "STRICT_GOLD":
            strict_by_q[row["question_id"]].append(row["chunk_id"])

    eligibility = []
    answer_by_q: dict[str, str] = {}
    for row in qrows:
        answer_by_q[row["question_id"]] = row.get("answerability", "") or ""
    for q in questions:
        qid = str(q["id"])
        strict_ids = sorted(set(strict_by_q.get(qid, [])))
        eligibility.append({
            "question_id": qid,
            "split": "development",
            "answerability_reference": answer_by_q.get(qid, ""),
            "literal_strict_candidate_count": len(strict_ids),
            "literal_strict_candidate_chunk_ids": ";".join(strict_ids),
            "expert_component_confirmed": "false",
            "two_expert_adjudication_resolved": "false",
            "primary_retrieval_metric_eligible": "false",
            "excluded_reason": "No completed independent expert component review and consensus adjudication.",
        })

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "question_crosswalk.csv", qrows)
    write_csv(OUT / "chunk_classification.csv", crows)
    write_csv(OUT / "pilot_question_eligibility.csv", eligibility)
    for name, rows in (("question_crosswalk.jsonl", qrows),
                       ("chunk_classification.jsonl", crows),
                       ("pilot_question_eligibility.jsonl", eligibility)):
        with (OUT / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    labels = Counter(row["class"] for row in crows)
    v3_suggestions = Counter(row.get("previous_v3_suggested_label") or "none" for row in crows)
    strict_questions = sum(bool(strict_by_q.get(str(q["id"]))) for q in questions)
    components = Counter(row["component_status"] for row in qrows)
    expert_rows = read_csv(EXPERT / "adjudication.csv")
    expert_rows_dev = [r for r in expert_rows if r.get("question_id") in qids]
    expert_reviewed = sum(r.get("review_status") == "resolved" for r in expert_rows_dev)

    summary = f"""# FTR-001–FTR-075 development pilot crosswalk

Created: {datetime.now(timezone.utc).isoformat()}

This is an automated/assisted crosswalk using expert-supplied answer passages as references. It is not independent expert adjudication. The pilot view contains only FTR-001–FTR-075 (75 development questions). No validation or test question is included in these outputs or eligible for this pilot.

## Candidate classification

| Label | Candidate chunks |
|---|---:|
""" + "\n".join(f"| {label} | {labels.get(label, 0)} |" for label in
                ("STRICT_GOLD", "ACCEPTABLE", "PARTIAL", "REJECTED", "UNRESOLVED")) + f"""

`STRICT_GOLD` means the normalized reference passage was found verbatim in the canonical chunk by the assisted crosswalk. Every such row still lacks independent expert confirmation. Prior GoldChunks v3 categories remain suggestions and are not silently promoted: {json.dumps(dict(v3_suggestions), ensure_ascii=False)}.

## Pilot eligibility and excluded questions

- Development questions: {len(questions)}.
- Questions with at least one literal strict candidate: {strict_questions}.
- Questions excluded from primary retrieval metrics: {len(questions)} / {len(questions)}. No independent expert consensus is completed; unresolved gold is excluded rather than scored.
- Development candidate rows with resolved two-expert adjudication: {expert_reviewed}.
- Crosswalk component rows: {len(qrows)}; component statuses: {json.dumps(dict(components), ensure_ascii=False)}.

Gold candidates are not yet ready for a retrieval run. The project gold gate requires expert-confirmed evidence components, two independent blinded chunk reviews, consensus/adjudication, and at least one strict/acceptable match per required component. The existing expert review forms are preserved unchanged. The checked-in local `run_experiment.py` is a guarded placeholder; it does not implement the A–F experiment arms. The model runtime and exact model versions are also not frozen for Kaggle.

## Method and limitations

Candidates come from the previously frozen assisted crosswalk and exact-question v3 suggestions. A chunk is machine-labelled `STRICT_GOLD` only for an exact normalized passage match. Semantic-only proposals remain `UNRESOLVED`; this pass does not independently verify recommendation direction, population, recommendation strength, evidence level, thresholds, exceptions, or component completeness. The 75-question denominator is not an experiment result and supports no retrieval or clinical performance claim.

Kaggle execution is additionally blocked until redistribution permission for the canonical guideline-derived corpus is documented, a matching Dense index/model runtime is prepared, and the experiment runner is implemented and reviewed. No PDF, corpus content, benchmark passage, or question was uploaded to Kaggle.
"""
    (OUT / "summary.md").write_text(summary, encoding="utf-8")

    corp_hashes = {p.name: sha256(p) for p in sorted(CORPUS.glob("*.chunks.json"))}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {"split": "development", "question_ids": [f"FTR-{i:03d}" for i in range(1, 76)], "question_count": 75},
        "crosswalk_type": "assisted crosswalk; not independent expert adjudication",
        "input_files": {
            str(SPLIT.relative_to(ROOT)).replace("\\", "/"): sha256(SPLIT),
            "data/annotations/bidirectional_rag_gold_crosswalk_20261212_v2/question_crosswalk.csv": sha256(SOURCE / "question_crosswalk.csv"),
            "data/annotations/bidirectional_rag_gold_crosswalk_20261212_v2/chunk_classification.csv": sha256(SOURCE / "chunk_classification.csv"),
            "data/annotations/bidirectional_rag_gold_20261212/adjudication.csv": sha256(EXPERT / "adjudication.csv"),
        },
        "canonical_corpus_chunk_count": 13895,
        "canonical_corpus_file_sha256": corp_hashes,
        "candidate_count": len(crows),
        "candidate_class_counts": dict(labels),
        "prior_v3_suggestion_counts_not_adjudicated": dict(v3_suggestions),
        "questions_with_literal_strict_candidate": strict_questions,
        "questions_excluded_from_primary_retrieval_metrics": len(questions),
        "expert_adjudication_resolved_rows": expert_reviewed,
        "excel_json_mismatches_for_new_150": 0,
        "kaggle_upload_or_run": False,
        "kaggle_blockers": ["two-expert gold adjudication incomplete", "guideline corpus redistribution permission undocumented", "matching dense index artifact not available"],
        "method": "Filter exact development IDs from v2 crosswalk; retain machine STRICT_GOLD only on exact normalized gold-passage-in-chunk match; keep all semantic or prior-v3-only proposals UNRESOLVED pending expert review.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scope": manifest["scope"], "candidate_count": len(crows),
                      "candidate_class_counts": dict(labels), "questions_with_literal_strict_candidate": strict_questions,
                      "questions_excluded_from_primary_retrieval_metrics": len(questions),
                      "expert_adjudication_resolved_rows": expert_reviewed}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
