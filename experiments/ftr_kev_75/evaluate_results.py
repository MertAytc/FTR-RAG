"""Summarize completed FTR-001–FTR-075 Kev reranking records without text."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.ftr_kev_75.run_experiment import (
    CONFIG_PATH,
    REPO,
    candidate_path,
    crosswalk_gold_ids,
    load_candidate_rows,
    load_config,
    load_questions,
    runtime_paths,
    validate_inputs,
)
from experiments.ftr_kev_75.score_and_rerank import (
    WEIGHTS,
    apply_e3_and_rerank,
    compute_tie_groups,
)


def read_raw_scores(path: Path) -> tuple[dict[tuple[str, str], dict[str, Any]], Counter[str]]:
    successful: dict[tuple[str, str], dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    if not path.exists():
        return successful, counts
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            counts["invalid_json_lines"] += 1
            continue
        counts[f"status_{row.get('status', 'unknown')}"] += 1
        if row.get("status") == "ok":
            successful[(str(row["question_id"]), str(row["chunk_id"]))] = row
    counts["successful_unique_pairs"] = len(successful)
    return successful, counts


def mean_or_none(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def write_rankings_and_metrics(config: dict[str, Any], work_dir: Path, output_dir: Path) -> dict[str, Any]:
    questions = load_questions(config)
    order = {str(q.get("id") or q.get("question_id")): i for i, q in enumerate(questions, start=1)}
    candidates = load_candidate_rows(candidate_path(work_dir))
    raw_path = output_dir / "raw_scores.jsonl"
    successful, record_counts = read_raw_scores(raw_path)
    gold_by_question, crosswalk_manifest = crosswalk_gold_ids(REPO, config["data"]["crosswalk"]["path"])
    expected_qids = [str(q.get("id") or q.get("question_id")) for q in questions]

    rankings: list[dict[str, Any]] = []
    per_question: dict[str, dict[str, Any]] = {}
    missing_candidates: dict[str, list[str]] = {}
    score_values: dict[str, list[float]] = {dim: [] for dim in WEIGHTS}
    tie_groups_total = 0
    completed_questions = 0
    candidate_id_errors = 0

    for qid in expected_qids:
        pool = candidates.get(qid, [])
        if len(pool) != 20 or len({str(x["chunk_id"]) for x in pool}) != 20:
            candidate_id_errors += 1
            missing_candidates[qid] = ["invalid_or_missing_rrf_top20"]
            continue
        baseline_ids = {str(row["chunk_id"]) for row in pool}
        score_map: dict[str, dict[str, Any]] = {}
        absent: list[str] = []
        for row in pool:
            cid = str(row["chunk_id"])
            saved = successful.get((qid, cid))
            if not saved or not all(dim in saved.get("normalized_scores", {}) for dim in WEIGHTS):
                absent.append(cid)
                continue
            score_map[cid] = saved["normalized_scores"]
            for dim in WEIGHTS:
                score_values[dim].append(float(saved["normalized_scores"][dim]["normalized_score"]))
        if absent:
            missing_candidates[qid] = absent
            continue
        if set(score_map) != baseline_ids:
            candidate_id_errors += 1
            missing_candidates[qid] = sorted(baseline_ids - set(score_map))
            continue

        ranked = apply_e3_and_rerank(pool, score_map)
        if {str(x["chunk_id"]) for x in ranked} != baseline_ids:
            candidate_id_errors += 1
            raise AssertionError(f"Reranking changed candidate IDs for {qid}.")
        completed_questions += 1
        tie_groups = compute_tie_groups(ranked)
        tie_groups_total += tie_groups
        baseline_order = {str(row["chunk_id"]): int(row["baseline_rank"]) for row in pool}
        kev_order = {str(row["chunk_id"]): int(row["kev_rank"]) for row in ranked}
        q_raw = [successful[(qid, cid)] for cid in baseline_order]
        retrieval_latency_ms = pool[0].get("retrieval_latency_ms")
        top_changes: dict[str, bool] = {}
        for k in (1, 3, 5, 10):
            top_changes[str(k)] = (
                {cid for cid, rank in baseline_order.items() if rank <= k}
                != {cid for cid, rank in kev_order.items() if rank <= k}
            )
        qrow = {
            "question_id": qid,
            "question_order": order[qid],
            "candidate_count": 20,
            "tie_groups": tie_groups,
            "top_k_membership_changed": top_changes,
            "mean_absolute_rank_shift": statistics.mean(
                abs(baseline_order[cid] - kev_order[cid]) for cid in baseline_order
            ),
            "top1_chunk_changed": min(baseline_order, key=baseline_order.get)
            != min(kev_order, key=kev_order.get),
            "retrieval_latency_ms": retrieval_latency_ms,
            "kev_client_latency_ms": statistics.mean(float(x.get("client_latency_ms", 0)) for x in q_raw),
            "kev_api_latency_ms": statistics.mean(float(x.get("latency_ms", 0)) for x in q_raw),
            "usage_input_tokens": sum(int((x.get("usage") or {}).get("input_tokens", 0)) for x in q_raw),
            "usage_output_tokens": sum(int((x.get("usage") or {}).get("output_tokens", 0)) for x in q_raw),
        }
        per_question[qid] = qrow
        for row in ranked:
            cid = str(row["chunk_id"])
            scores = row["normalized_scores"]
            rankings.append({
                "question_id": qid,
                "question_order": order[qid],
                "chunk_id": cid,
                "candidate_count": 20,
                "baseline_rank": int(row["baseline_rank"]),
                "kev_rank": int(row["kev_rank"]),
                "rank_improvement": int(row["baseline_rank"]) - int(row["kev_rank"]),
                "rrf_score": row.get("rrf_score"),
                "e3_score": row["e3_score"],
                "R": scores["R"], "E": scores["E"], "S": scores["S"], "U": scores["U"],
                "retrieval_latency_ms": retrieval_latency_ms,
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    rankings_path = output_dir / "question_rankings.csv"
    ranking_fields = [
        "question_id", "question_order", "chunk_id", "candidate_count", "baseline_rank", "kev_rank",
        "rank_improvement", "rrf_score", "e3_score", "R", "E", "S", "U", "retrieval_latency_ms",
    ]
    with rankings_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ranking_fields)
        writer.writeheader()
        writer.writerows(rankings)

    # Eligible retrieval metrics are computed only for the frozen v9 eligible
    # question set; unresolved and partial candidates are never treated as gold.
    primary: dict[str, Any] = {"eligible_n": len(gold_by_question), "questions": {}}
    for qid, gold_ids in gold_by_question.items():
        if qid not in per_question or not gold_ids:
            primary["questions"][qid] = {"status": "not_computable", "gold_chunk_count": len(gold_ids)}
            continue
        qrank = {row["chunk_id"]: row["kev_rank"] for row in rankings if row["question_id"] == qid}
        metrics: dict[str, Any] = {"status": "descriptive_only", "gold_chunk_count": len(gold_ids)}
        for k in (1, 3, 5, 10):
            hits = {cid for cid in gold_ids if cid in qrank and qrank[cid] <= k}
            metrics[f"recall@{k}"] = len(hits) / len(gold_ids)
            metrics[f"hit@{k}"] = int(bool(hits))
        first = min((qrank[cid] for cid in gold_ids if cid in qrank and qrank[cid] <= 10), default=None)
        metrics["mrr@10"] = (1.0 / first) if first else 0.0
        primary["questions"][qid] = metrics
    primary["scope_note"] = "n=1 descriptive only; no 75-question or clinical success claim."

    all_scores = [x for records in score_values.values() for x in records]
    latencies = [float(row.get("client_latency_ms", 0)) for row in successful.values() if row.get("client_latency_ms") is not None]
    usage_input = sum(int((row.get("usage") or {}).get("input_tokens", 0)) for row in successful.values())
    usage_output = sum(int((row.get("usage") or {}).get("output_tokens", 0)) for row in successful.values())
    metrics = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_questions": 75,
        "questions_with_candidate_pool": sum(len(candidates.get(qid, [])) == 20 for qid in expected_qids),
        "questions_fully_scored": completed_questions,
        "successful_unique_candidate_records": len(successful),
        "raw_record_counts": dict(record_counts),
        "failed_candidate_records": record_counts.get("status_error", 0),
        "candidate_id_errors": candidate_id_errors,
        "incomplete_questions": missing_candidates,
        "expected_kev_requests": 75 * 20,
        "four_dimensions_per_request": 4,
        "score_distributions_normalized_0_1": {
            dim: {
                "n": len(values), "mean": mean_or_none(values),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
            for dim, values in score_values.items()
        },
        "tie_groups_total": tie_groups_total,
        "mean_absolute_rank_shift": mean_or_none([x["mean_absolute_rank_shift"] for x in per_question.values()]),
        "top1_chunk_changed_questions": sum(bool(x["top1_chunk_changed"]) for x in per_question.values()),
        "top_k_membership_changed_questions": {
            str(k): sum(bool(x["top_k_membership_changed"][str(k)]) for x in per_question.values())
            for k in (1, 3, 5, 10)
        },
        "kev_client_latency_ms": {
            "n": len(latencies), "mean": mean_or_none(latencies),
            "median": statistics.median(latencies) if latencies else None,
            "p95": sorted(latencies)[max(0, int(0.95 * (len(latencies) - 1)))] if latencies else None,
        },
        "usage_input_tokens": usage_input,
        "usage_output_tokens": usage_output,
        "primary_retrieval_metrics": primary,
        "gold_quality_limit": (
            f"v9 assistant-assisted crosswalk; counts={crosswalk_manifest['counts']}; "
            "not independent expert adjudication"
        ),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    run_config = {
        "experiment_config_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "repository_branch": __import__("subprocess").check_output(["git", "branch", "--show-current"], cwd=REPO, text=True).strip(),
        "repository_commit": __import__("subprocess").check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "runtime_python": __import__("sys").version,
        "platform": __import__("platform").platform(),
        "config": config,
        "metric_note": primary["scope_note"],
    }
    runtime_meta = Path("/content/ftr_kev_75/runtime_metadata.json")
    if runtime_meta.exists():
        run_config["runtime_metadata"] = json.loads(runtime_meta.read_text(encoding="utf-8"))
    (output_dir / "run_config.json").write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Blind IDs are stable within this output but contain neither question nor
    # passage text. A reviewer can join local IDs against the corpus as needed.
    blind_path = output_dir / "human_review_blinded.csv"
    run_salt = hashlib.sha256((str(output_dir) + config["repository"]["base_commit"]).encode()).hexdigest()
    with blind_path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["blinded_question_id", "chunk_id", "baseline_rank", "kev_rank", "e3_score", "R", "E", "S", "U"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rankings:
            blind_id = hashlib.sha256(f"{run_salt}:{row['question_id']}".encode()).hexdigest()[:12]
            writer.writerow({
                "blinded_question_id": blind_id, "chunk_id": row["chunk_id"],
                "baseline_rank": row["baseline_rank"], "kev_rank": row["kev_rank"],
                "e3_score": row["e3_score"], "R": row["R"], "E": row["E"], "S": row["S"], "U": row["U"],
            })

    report = make_report(metrics, per_question, config)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return metrics


def make_report(metrics: dict[str, Any], per_question: dict[str, Any], config: dict[str, Any]) -> str:
    primary = metrics["primary_retrieval_metrics"]
    lines = [
        "# FTR-001–FTR-075 Kev E3 reranking pilot",
        "",
        f"- Retrieval baseline: Dense + BM25 weighted RRF Top-20, Dense/BM25 Top-40, k={config['retrieval']['rrf']['rrf_k']}, weights 1.00/0.85.",
        f"- Kev checkpoint: `{config['kev']['model']}` via local `{config['kev']['api_path']}`.",
        f"- Scoring: R/E/S/U expected score index divided by 4, then E3 weights {config['rubric']['weighting']}; tie-break is original RRF rank.",
        f"- Candidate pools: {metrics['questions_with_candidate_pool']}/75; complete Kev rankings: {metrics['questions_fully_scored']}/75.",
        f"- Unique successful candidate records: {metrics['successful_unique_candidate_records']}; candidate-ID errors: {metrics['candidate_id_errors']}.",
        "",
        "## Gold-gated retrieval metrics",
        "",
        f"Eligible n={primary['eligible_n']}. This is descriptive only; unresolved questions are not counted as failures.",
        "",
    ]
    if primary["questions"]:
        for qid, values in primary["questions"].items():
            if values.get("status") == "not_computable":
                lines.append(f"- {qid}: not computable; the eligible candidate pool is incomplete.")
            else:
                lines.append(
                    f"- {qid} (n=1): Recall@1/3/5/10 = "
                    f"{values['recall@1']:.3f}/{values['recall@3']:.3f}/{values['recall@5']:.3f}/{values['recall@10']:.3f}; "
                    f"Hit@1/3/5/10 = {values['hit@1']}/{values['hit@3']}/{values['hit@5']}/{values['hit@10']}; "
                    f"MRR@10 = {values['mrr@10']:.3f}."
                )
    lines.extend([
        "",
        "## Gold-free rank description",
        "",
        f"Top-1 changed in {metrics['top1_chunk_changed_questions']} completed questions; top-k membership changed in "
        + ", ".join(f"Top-{k}: {v}" for k, v in metrics["top_k_membership_changed_questions"].items()) + ".",
        f"Total tied E3 score groups: {metrics['tie_groups_total']}; mean absolute rank shift: {metrics['mean_absolute_rank_shift']}.",
        "",
        "## Limits",
        "",
        "This is a development pilot and a new Kev application of the Jev reranking role, not a one-to-one replication. Kev is an automatic decision-score model, not a clinical judge or expert label. The v9 crosswalk is assistant-assisted and not independent expert adjudication. No clinical generalization follows from n=1.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config.resolve())
    validate_inputs(REPO, config)
    work_dir, output_dir, _ = runtime_paths(config, args.work_dir, args.run_dir)
    result = write_rankings_and_metrics(config, work_dir, output_dir)
    print(json.dumps({
        "output_dir": str(output_dir),
        "questions_fully_scored": result["questions_fully_scored"],
        "eligible_metric_n": result["primary_retrieval_metrics"]["eligible_n"],
        "report_written": True,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
