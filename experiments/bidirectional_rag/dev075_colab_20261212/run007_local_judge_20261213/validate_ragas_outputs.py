from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any


CONDITIONS = (
    "A_static",
    "B_iterative_one_evidence_only_rewrite",
    "C_validated_memory",
    "E_write_only_ablation",
)
METRICS = ("faithfulness", "answer_relevancy", "answer_correctness")
QUESTION_IDS = {f"FTR-{i:03d}" for i in range(1, 76)}
SEED = 20261212


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and summarize local-judge dev075 RAGAS outputs.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Downloaded run output directory")
    parser.add_argument("--generation-input", type=Path, required=True, help="Original 300-row generation JSONL")
    parser.add_argument("--crosswalk", type=Path, required=True, help="Dev075 component crosswalk JSONL")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generation = read_jsonl(args.generation_input)
    scores = read_jsonl(args.run_dir / "ragas_scores_dev075.jsonl")
    repeats = read_jsonl(args.run_dir / "ragas_repeatability_subset.jsonl")
    completion = json.loads((args.run_dir / "ragas_completion_summary.json").read_text(encoding="utf-8"))

    failures: list[str] = []
    generation_keys = [(r.get("question_id"), r.get("condition")) for r in generation]
    if len(generation) != 300 or len(set(generation_keys)) != 300:
        failures.append(f"generation coverage mismatch: rows={len(generation)} unique_pairs={len(set(generation_keys))}")
    if any(r.get("runtime_metadata_mode") != "all" for r in generation):
        failures.append("one or more generation rows lack runtime_metadata_mode=all")
    for condition in CONDITIONS:
        selected = [r for r in generation if r.get("condition") == condition]
        if len(selected) != 75 or {r.get("question_id") for r in selected} != QUESTION_IDS:
            failures.append(f"generation condition coverage mismatch: {condition} rows={len(selected)}")

    score_keys = [(r.get("question_id"), r.get("condition")) for r in scores]
    if len(scores) != 300 or len(set(score_keys)) != 300:
        failures.append(f"score coverage mismatch: rows={len(scores)} unique_pairs={len(set(score_keys))}")
    if set(score_keys) != set(generation_keys):
        failures.append("score question-condition pairs do not exactly match generation pairs")
    for condition in CONDITIONS:
        selected = [r for r in scores if r.get("condition") == condition]
        if len(selected) != 75 or {r.get("question_id") for r in selected} != QUESTION_IDS:
            failures.append(f"score condition coverage mismatch: {condition} rows={len(selected)}")
    if len(repeats) != 40:
        failures.append(f"repeatability record count mismatch: expected=40 actual={len(repeats)}")
    if completion.get("rows_expected") != 300 or completion.get("rows_scored") != 300:
        failures.append("completion summary does not report 300 expected/scored rows")

    crosswalk = read_jsonl(args.crosswalk)
    required: dict[str, list[dict[str, Any]]] = {}
    for row in crosswalk:
        if row.get("split") == "development" and row.get("evidence_required_for_recall"):
            required.setdefault(str(row.get("question_id")), []).append(row)
    strict_qids: set[str] = set()
    strict_acceptable_qids: set[str] = set()
    for qid, components in required.items():
        if any(c.get("answerability") != "Cevaplanabilir" for c in components):
            continue
        labels = [str(c.get("label") or "UNRESOLVED") for c in components]
        if labels and all(label == "STRICT_GOLD" for label in labels):
            strict_qids.add(qid)
        if labels and all(label in {"STRICT_GOLD", "ACCEPTABLE"} for label in labels):
            strict_acceptable_qids.add(qid)

    score_by_key = {(r["question_id"], r["condition"]): r for r in scores}
    scopes: dict[str, set[str]] = {
        "all_dev075": set(QUESTION_IDS),
        "strict_only_complete": strict_qids,
        "strict_plus_acceptable_complete": strict_acceptable_qids,
    }
    report: dict[str, Any] = {
        "run_id": completion.get("run_id"),
        "validation_passed": not failures,
        "validation_failures": failures,
        "generation_rows": len(generation),
        "score_rows": len(scores),
        "repeatability_rows": len(repeats),
        "conditions": {},
        "gold_scope_question_ids": {
            "strict_only_complete": sorted(strict_qids),
            "strict_plus_acceptable_complete": sorted(strict_acceptable_qids),
        },
        "paired_vs_A": {},
        "metric_errors": {},
        "repeatability": {},
        "limitations": [
            "Automated local-model RAGAS scores are not human or expert adjudication.",
            "Gold-complete strict and strict-plus-acceptable scopes must be reported separately; small n is descriptive only.",
            "Citation accuracy, clinical safety, and abstain behavior are not measured by these metrics.",
            "This dev075 pilot is exploratory and is not independent validation or test evidence.",
        ],
    }

    for scope_name, qids in scopes.items():
        report["conditions"][scope_name] = {"question_count": len(qids), "scores": {}}
        for condition in CONDITIONS:
            selected = [score_by_key.get((qid, condition)) for qid in qids]
            selected = [r for r in selected if r is not None]
            report["conditions"][scope_name]["scores"][condition] = {}
            for metric in METRICS:
                values = [float(r["scores"][metric]) for r in selected if r.get("metric_status", {}).get(metric) == "success" and isinstance(r.get("scores", {}).get(metric), (int, float))]
                errors = sum(r.get("metric_status", {}).get(metric) == "error" for r in selected)
                missing = len(selected) - len(values) - errors
                report["conditions"][scope_name]["scores"][condition][metric] = {
                    "n": len(values), "mean": mean(values), "errors": errors, "missing": missing,
                }

        baseline = "A_static"
        report["paired_vs_A"][scope_name] = {}
        for condition in CONDITIONS[1:]:
            report["paired_vs_A"][scope_name][condition] = {}
            for metric in METRICS:
                wins = losses = ties = 0
                deltas: list[float] = []
                for qid in qids:
                    a = score_by_key.get((qid, baseline))
                    b = score_by_key.get((qid, condition))
                    if not a or not b or a.get("metric_status", {}).get(metric) != "success" or b.get("metric_status", {}).get(metric) != "success":
                        continue
                    delta = float(b["scores"][metric]) - float(a["scores"][metric])
                    deltas.append(delta)
                    if abs(delta) <= 1e-12:
                        ties += 1
                    elif delta > 0:
                        wins += 1
                    else:
                        losses += 1
                report["paired_vs_A"][scope_name][condition][metric] = {
                    "paired_n": len(deltas), "mean_delta": mean(deltas), "wins": wins, "losses": losses, "ties": ties,
                }

    for metric in METRICS:
        report["metric_errors"][metric] = sum(r.get("metric_status", {}).get(metric) == "error" for r in scores)
        differences: list[float] = []
        exact = 0
        repeat_map = {(r.get("blind_sample_id"), r.get("repeat_index")): r for r in repeats}
        first_map = {r.get("blind_sample_id"): r for r in scores}
        for (blind_id, repeat_index), second in repeat_map.items():
            first = first_map.get(blind_id)
            if repeat_index != 2 or not first or first.get("metric_status", {}).get(metric) != "success" or second.get("metric_status", {}).get(metric) != "success":
                continue
            a, b = first.get("scores", {}).get(metric), second.get("scores", {}).get(metric)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                differences.append(abs(float(a) - float(b)))
                exact += abs(float(a) - float(b)) <= 1e-12
        report["repeatability"][metric] = {"successful_pairs": len(differences), "mean_absolute_difference": mean(differences), "exact_matches": exact}

    report_path = args.output_dir / "ragas_validation_and_aggregate.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(f"Validation failed; inspect {report_path}")
    print(json.dumps({"validation_passed": True, "score_rows": len(scores), "repeatability_rows": len(repeats), "gold_scope_n": {k: len(v) for k, v in scopes.items() if k != "all_dev075"}, "report": str(report_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
