"""Local-runtime runner for the FTR-001–FTR-075 Kev E3 reranking pilot.

The script emits identifiers, scores, counts and timings only. It never writes
question or guideline passage text to checkpoints or notebook output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.ftr_kev_75.score_and_rerank import (
    WEIGHTS,
    apply_e3_and_rerank,
    normalize_score_answer,
)


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONFIG_PATH = HERE / "config.json"
DIMENSIONS = ("R", "E", "S", "U")
DEFAULT_WORK_DIR = Path("/content/ftr_kev_75")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return load_json(path)


def sha256_file(path: Path) -> str:
    # Git may check out JSON/CSV/JSONL with CRLF on Windows and LF on Linux.
    # Hash canonical LF bytes so the frozen input hashes remain portable.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def corpus_inventory(repo_root: Path, rel_path: str) -> tuple[list[dict[str, Any]], str, set[str], int, int]:
    directory = repo_root / rel_path
    files = sorted(
        (p for p in directory.glob("*.json") if p.name != "_quality_report.json"),
        key=lambda p: (p.name.casefold(), p.name),
    )
    combined = hashlib.sha256()
    inventory: list[dict[str, Any]] = []
    ids: set[str] = set()
    record_count = 0
    byte_count = 0
    for path in files:
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(data).hexdigest()
        rel = path.relative_to(repo_root).as_posix()
        combined.update(rel.encode("utf-8"))
        combined.update(b"\0")
        combined.update(bytes.fromhex(digest))
        parsed = json.loads(data.decode("utf-8-sig"))
        chunks = parsed.get("chunks", []) if isinstance(parsed, dict) else parsed
        for chunk in chunks:
            if not isinstance(chunk, dict) or not chunk.get("chunk_id") or not chunk.get("text"):
                continue
            record_count += 1
            ids.add(str(chunk["chunk_id"]))
        byte_count += len(data)
        inventory.append({"path": rel, "bytes": len(data), "sha256": digest})
    return inventory, combined.hexdigest(), ids, record_count, byte_count


def corpus_text_map(repo_root: Path, rel_path: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted((repo_root / rel_path).glob("*.json")):
        if path.name == "_quality_report.json":
            continue
        parsed = load_json(path)
        chunks = parsed.get("chunks", []) if isinstance(parsed, dict) else parsed
        for chunk in chunks:
            if isinstance(chunk, dict) and chunk.get("chunk_id") and chunk.get("text"):
                result.setdefault(str(chunk["chunk_id"]), str(chunk["text"]))
    return result


def git_value(repo_root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo_root, text=True).strip()


def crosswalk_gold_ids(repo_root: Path, crosswalk_path: str) -> tuple[dict[str, set[str]], dict[str, Any]]:
    crosswalk_dir = repo_root / Path(crosswalk_path).parent
    manifest = load_json(repo_root / crosswalk_path)
    eligible_path = crosswalk_dir / "pilot_question_eligibility.csv"
    with eligible_path.open(encoding="utf-8-sig", newline="") as stream:
        eligible_rows = list(csv.DictReader(stream))
    eligible = {
        row["question_id"]
        for row in eligible_rows
        if row.get("primary_retrieval_metric_eligible", "").strip().lower() == "true"
    }

    gold_by_question: dict[str, set[str]] = {}
    component_path = crosswalk_dir / "question_component_crosswalk.jsonl"
    for line in component_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        label = row.get("component_status") or row.get("label")
        if label != "STRICT_GOLD" or not row.get("evidence_required_for_recall"):
            continue
        raw_ids = row.get("matched_chunk_ids") or row.get("gold_passage_literal_match_chunk_ids") or ""
        ids = {value.strip() for value in str(raw_ids).split(";") if value.strip()}
        if ids:
            gold_by_question.setdefault(str(row["question_id"]), set()).update(ids)
    return {qid: gold_by_question.get(qid, set()) for qid in eligible}, manifest


def validate_inputs(repo_root: Path, config: dict[str, Any], check_branch: bool = True) -> dict[str, Any]:
    split_cfg = config["data"]["split"]
    split_path = repo_root / split_cfg["path"]
    split_hash = sha256_file(split_path)
    questions_obj = load_json(split_path)
    questions = questions_obj.get("questions", questions_obj) if isinstance(questions_obj, dict) else questions_obj
    ids = [str(row.get("id") or row.get("question_id") or "") for row in questions]
    expected_ids = [f"FTR-{index:03d}" for index in range(1, 76)]
    if ids != expected_ids or len(set(ids)) != 75:
        raise RuntimeError("The development split is not the ordered FTR-001–FTR-075 set.")
    if split_hash != split_cfg["sha256"]:
        raise RuntimeError("Development split SHA-256 differs from the frozen config.")

    files, corpus_hash, corpus_ids, record_count, byte_count = corpus_inventory(
        repo_root, config["data"]["corpus"]["path"]
    )
    corpus_cfg = config["data"]["corpus"]
    if (len(files), len(corpus_ids), record_count, byte_count, corpus_hash) != (
        corpus_cfg["file_count"], corpus_cfg["chunk_count"], corpus_cfg["chunk_count"],
        corpus_cfg["bytes"], corpus_cfg["combined_sha256"],
    ):
        raise RuntimeError("Current chunk inventory differs from the frozen experiment config.")

    gold, manifest = crosswalk_gold_ids(repo_root, config["data"]["crosswalk"]["path"])
    crosswalk_cfg = config["data"]["crosswalk"]
    crosswalk_dir = (repo_root / crosswalk_cfg["path"]).parent
    expected_hashes = {
        "manifest.json": crosswalk_cfg["manifest_sha256"],
        "question_component_crosswalk.jsonl": crosswalk_cfg["component_crosswalk_sha256"],
        "pilot_question_eligibility.csv": crosswalk_cfg["eligibility_sha256"],
    }
    for name, expected_hash in expected_hashes.items():
        if sha256_file(crosswalk_dir / name) != expected_hash:
            raise RuntimeError(f"Crosswalk input hash mismatch: {name}.")
    if manifest.get("counts") != {
        "required_evidence_components": 140,
        "STRICT_GOLD": 6,
        "ACCEPTABLE": 1,
        "PARTIAL": 0,
        "REJECTED": 0,
        "UNRESOLVED": 133,
        "fully_mapped_questions": 2,
        "retrieval_eligible_questions": 1,
    }:
        raise RuntimeError("Crosswalk v9 counts differ from the frozen experiment scope.")
    missing_gold = sorted({cid for values in gold.values() for cid in values} - corpus_ids)
    if missing_gold:
        raise RuntimeError("Eligible strict-gold chunk IDs are absent from the frozen corpus.")
    ftr009 = sorted(gold.get("FTR-009", set()))
    if ftr009 != config["data"]["crosswalk"]["ftr_009_unique_strict_gold_chunk_ids"]:
        raise RuntimeError("FTR-009 strict-gold chunk IDs differ from the frozen config.")

    branch = git_value(repo_root, "branch", "--show-current")
    commit = git_value(repo_root, "rev-parse", "HEAD")
    if check_branch and branch != config["repository"]["branch"]:
        raise RuntimeError(f"Expected branch {config['repository']['branch']}, got {branch}.")
    expected_commit = config["repository"].get("base_commit")
    if check_branch and expected_commit:
        is_ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", expected_commit, "HEAD"],
            cwd=repo_root,
            check=False,
        ).returncode == 0
        if not is_ancestor:
            raise RuntimeError(f"Experiment branch is not based on the authorized commit {expected_commit}.")

    return {
        "branch": branch,
        "commit": commit,
        "split": {"count": len(ids), "first": ids[0], "last": ids[-1], "sha256": split_hash},
        "corpus": {
            "path": corpus_cfg["path"], "files": len(files), "chunks": len(corpus_ids),
            "bytes": byte_count, "combined_sha256": corpus_hash,
            "individual_file_hashes": files,
        },
        "crosswalk": {
            "counts": manifest["counts"],
            "eligible_questions": sorted(gold),
            "ftr_009_gold_ids": ftr009,
            "missing_eligible_gold_ids": missing_gold,
        },
        "expected_kev_requests": 75 * 20,
        "score_dimensions_per_request": 4,
        "can_run_full": False,
    }


def runtime_paths(config: dict[str, Any], work_dir: Path | None, run_dir: Path | None) -> tuple[Path, Path, str]:
    work = (work_dir or Path(os.environ.get("FTR_KEV_WORK_DIR", DEFAULT_WORK_DIR))).resolve()
    date_tag = datetime.now().astimezone().strftime("%Y%m%d")
    output = (run_dir or (REPO / "outputs" / f"ftr_kev_75_{date_tag}")).resolve()
    index_dir = (work / "dense_index").resolve()
    collection = config["retrieval"]["collection_name"]
    return work, output, collection


def configure_retrieval(config: dict[str, Any], work_dir: Path) -> None:
    os.environ["FTR_CHUNKS_DIR"] = str((REPO / config["data"]["corpus"]["path"]).resolve())
    os.environ["FTR_VECTOR_DB_DIR"] = str((work_dir / "dense_index").resolve())
    os.environ["FTR_VECTOR_COLLECTION"] = config["retrieval"]["collection_name"]
    os.environ["FTR_EMBEDDING_MODEL"] = config["retrieval"]["dense_model"]
    # Keep the upstream verifier from reading a non-frozen benchmark default;
    # experiment preflight performs the explicit split and gold checks above.
    os.environ["FTR_BENCHMARK_PATH"] = str(work_dir / "not_used_as_indexer_gold.json")


def build_or_check_index(config: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    configure_retrieval(config, work_dir)
    from src.retrieval.indexer import index_chunks, load_chunks
    from src.retrieval.vector_store import count, get_indexed_ids, open_collection

    expected = {str(row["id"]) for row in load_chunks()}
    try:
        existing_count = count()
    except RuntimeError as exc:
        # A fresh experiment directory has no collection yet. Do not mask any
        # other index error or overwrite a collection that cannot be inspected.
        if "was not found at" not in str(exc) and "exists but is empty at" not in str(exc):
            raise
        existing_count = 0
    if existing_count:
        actual = set(get_indexed_ids())
        if actual != expected:
            raise RuntimeError(
                "Experiment index path already contains a different ID set. "
                "Choose a new experiment-only work directory; no index was reset."
            )
        metadata = open_collection().metadata or {}
        return {
            "created": False,
            "count": len(actual),
            "embedding_model": metadata.get("embedding_model"),
            "index_path": os.environ["FTR_VECTOR_DB_DIR"],
            "collection": config["retrieval"]["collection_name"],
        }

    # The configured path and collection are new and experiment-specific. The
    # indexer resets only this collection; it cannot touch historical indexes.
    index_chunks()
    actual = set(get_indexed_ids())
    if actual != expected:
        raise RuntimeError("New experiment Dense index IDs do not match the source corpus.")
    metadata = open_collection().metadata or {}
    return {
        "created": True,
        "count": len(actual),
        "embedding_model": metadata.get("embedding_model"),
        "index_path": os.environ["FTR_VECTOR_DB_DIR"],
        "collection": config["retrieval"]["collection_name"],
    }


def create_retriever(config: dict[str, Any], work_dir: Path):
    configure_retrieval(config, work_dir)
    from src.retrieval.hybrid_retriever import HybridRetriever

    cfg = config["retrieval"]["rrf"]
    retriever = HybridRetriever(
        dense_top_n=cfg["dense_top_n"],
        bm25_top_n=cfg["bm25_top_n"],
        rrf_k=cfg["rrf_k"],
        dense_weight=cfg["dense_weight"],
        bm25_weight=cfg["bm25_weight"],
        bm25_apply_reference_penalty=cfg["bm25_apply_reference_penalty"],
        rrf_quality_penalty=cfg["rrf_quality_penalty"],
    )
    bm25_cfg = config["retrieval"]["bm25"]
    observed = {
        "k1": retriever.bm25.k1,
        "b": retriever.bm25.b,
        "use_stemming": retriever.bm25.use_stemming,
        "title_repeat": retriever.bm25.title_repeat,
        "reference_penalty": retriever.bm25.reference_penalty,
    }
    expected = {k: bm25_cfg[k] for k in observed if k != "reference_penalty"}
    expected["reference_penalty"] = cfg["reference_penalty"]
    if observed != expected:
        raise RuntimeError(f"BM25 settings differ from the frozen experiment config: {observed}")
    if getattr(retriever.bm25, "metadata_mode", None) is not None:
        raise RuntimeError("The current BM25 metadata mode changed; inspect before proceeding.")
    return retriever


def load_questions(config: dict[str, Any]) -> list[dict[str, Any]]:
    path = REPO / config["data"]["split"]["path"]
    data = load_json(path)
    return data.get("questions", data) if isinstance(data, dict) else data


def candidate_path(work_dir: Path) -> Path:
    return work_dir / "candidate_ids.jsonl"


def load_candidate_rows(path: Path) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        result[str(row["question_id"])] = row["candidates"]
    return result


def retrieve_candidates(
    config: dict[str, Any], work_dir: Path, output_dir: Path, limit_questions: int | None = None
) -> dict[str, list[dict[str, Any]]]:
    questions = load_questions(config)
    if limit_questions is not None:
        questions = questions[:limit_questions]
    retriever = create_retriever(config, work_dir)
    texts = corpus_text_map(REPO, config["data"]["corpus"]["path"])
    path = candidate_path(work_dir)
    saved = load_candidate_rows(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for question in questions:
            qid = str(question.get("id") or question.get("question_id"))
            if qid in saved:
                continue
            question_text = str(question.get("question") or question.get("question_text") or "")
            if not question_text:
                raise RuntimeError(f"Question text is absent for {qid}.")
            retrieval_started = time.perf_counter()
            result = retriever.search(question_text, n_results=20)
            retrieval_latency_ms = (time.perf_counter() - retrieval_started) * 1000.0
            candidates: list[dict[str, Any]] = []
            for rank, item in enumerate(result.get("results", []), start=1):
                cid = str(item["id"])
                if cid not in texts:
                    raise RuntimeError(f"RRF returned a chunk ID absent from the frozen corpus ({qid}).")
                candidates.append({
                    "chunk_id": cid,
                    "baseline_rank": rank,
                    "rrf_score": float(item["rrf_score"]),
                    "dense_rank": item.get("dense_rank"),
                    "bm25_rank": item.get("bm25_rank"),
                    "dense_score": item.get("dense_score"),
                    "bm25_score": item.get("bm25_score"),
                    "chunk_role": item.get("chunk_role"),
                    "retrieval_latency_ms": retrieval_latency_ms,
                })
            if len(candidates) != 20 or len({r["chunk_id"] for r in candidates}) != 20:
                raise RuntimeError(f"Expected 20 unique RRF candidates for {qid}; got {len(candidates)}.")
            row = {"question_id": qid, "candidate_count": 20, "candidates": candidates}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            saved[qid] = candidates
            print(f"RRF candidates saved: {qid} (20 IDs; text omitted)")
    return {qid: rows for qid, rows in saved.items() if qid in {str(q.get("id") or q.get("question_id")) for q in questions}}


def score_request_payload(config: dict[str, Any], question_text: str, passage: str) -> dict[str, Any]:
    rubric = config["rubric"]["dimensions"]
    questions: dict[str, Any] = {}
    for dimension in DIMENSIONS:
        spec = rubric[dimension]
        questions[dimension] = {
            "type": "score",
            "instructions": spec["instructions"],
            "criteria": spec["levels"],
        }
    return {
        "model": "kev-latest",
        "state": {"question": question_text, "candidate_passage": passage},
        "questions": questions,
    }


def kev_health(base_url: str) -> dict[str, Any]:
    import requests

    response = requests.get(base_url.rstrip("/") + "/v1/models", timeout=15)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("Kev /v1/models returned an unexpected response shape.")
    # Preserve only identifying/runtime fields; never dump request or passage text.
    return payload


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()


def load_successful_keys(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("status") == "ok" and all(d in row.get("normalized_scores", {}) for d in DIMENSIONS):
            done.add((str(row.get("question_id")), str(row.get("chunk_id"))))
    return done


def request_with_retry(
    config: dict[str, Any], payload: dict[str, Any], base_url: str
) -> tuple[dict[str, Any], int, float, int]:
    import requests

    timeout = int(config["kev"]["timeout_seconds"])
    retries = int(config["kev"]["retries"])
    url = base_url.rstrip("/") + config["kev"]["api_path"]
    last_status: int | None = None
    last_error_class = "unknown"
    for attempt in range(1, retries + 1):
        start = time.perf_counter()
        try:
            response = requests.post(url, json=payload, timeout=timeout)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            last_status = response.status_code
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict) or not isinstance(body.get("answers"), dict):
                raise ValueError("Unexpected System One response shape.")
            return body, attempt, elapsed_ms, response.status_code
        except Exception as exc:  # errors are stored by class only; never echo body or request
            last_error_class = type(exc).__name__
            if attempt < retries:
                time.sleep(min(2 ** (attempt - 1), 8))
    raise RuntimeError(f"Kev request failed after {retries} attempts ({last_status}, {last_error_class}).")


def score_candidates(
    config: dict[str, Any], work_dir: Path, output_dir: Path,
    base_url: str = "http://127.0.0.1:8008", smoke: bool = False,
    limit_questions: int | None = None,
) -> dict[str, Any]:
    candidate_file = candidate_path(work_dir)
    candidates_by_q = load_candidate_rows(candidate_file)
    questions = load_questions(config)
    if limit_questions is not None:
        questions = questions[:limit_questions]
    questions = [q for q in questions if str(q.get("id") or q.get("question_id")) in candidates_by_q]
    if smoke:
        questions = questions[:1]
    if not questions:
        raise RuntimeError("No RRF candidate pools found; run the retrieval preview first.")

    texts = corpus_text_map(REPO, config["data"]["corpus"]["path"])
    score_file = output_dir / "raw_scores.jsonl"
    done = load_successful_keys(score_file)
    health = kev_health(base_url)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_started = time.perf_counter()
    requests_made = 0
    failures = 0
    successful = 0
    rubric = config["rubric"]["dimensions"]

    for order, q in enumerate(questions, start=1):
        qid = str(q.get("id") or q.get("question_id"))
        question_text = str(q.get("question") or q.get("question_text") or "")
        pool = candidates_by_q[qid]
        if len(pool) != 20 or len({x["chunk_id"] for x in pool}) != 20:
            raise RuntimeError(f"RRF pool for {qid} does not contain 20 unique IDs.")
        if smoke:
            pool = pool[:1]
        for candidate in pool:
            cid = str(candidate["chunk_id"])
            if (qid, cid) in done:
                continue
            passage = texts.get(cid)
            if passage is None:
                raise RuntimeError(f"Candidate chunk {cid} is absent from the frozen corpus.")
            payload = score_request_payload(config, question_text, passage)
            key = (qid, cid)
            try:
                body, attempts, elapsed_ms, status_code = request_with_retry(config, payload, base_url)
                answers = body["answers"]
                if set(answers) != set(DIMENSIONS):
                    raise ValueError("Kev did not return the four expected score dimensions.")
                normalized = {
                    dim: normalize_score_answer(answers[dim], rubric[dim]["levels"])
                    for dim in DIMENSIONS
                }
                row = {
                    "schema_version": "ftr-kev-score-v1",
                    "status": "ok",
                    "question_id": qid,
                    "question_order": order,
                    "chunk_id": cid,
                    "baseline_rank": int(candidate["baseline_rank"]),
                    "candidate_count": 20,
                    "model": body.get("model"),
                    "model_checkpoint": config["kev"]["model"],
                    "kev_repository_commit": config["kev"]["repository_release_commit"],
                    "api": config["kev"]["api_path"],
                    "raw_scores": {dim: answers[dim] for dim in DIMENSIONS},
                    "normalized_scores": normalized,
                    "usage": body.get("usage"),
                    "latency_ms": body.get("latency_ms", elapsed_ms),
                    "client_latency_ms": elapsed_ms,
                    "http_status": status_code,
                    "attempts": attempts,
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                }
                append_jsonl(score_file, row)
                done.add(key)
                successful += 1
            except Exception as exc:
                failures += 1
                append_jsonl(score_file, {
                    "schema_version": "ftr-kev-score-v1",
                    "status": "error",
                    "question_id": qid,
                    "question_order": order,
                    "chunk_id": cid,
                    "baseline_rank": int(candidate["baseline_rank"]),
                    "candidate_count": 20,
                    "model_checkpoint": config["kev"]["model"],
                    "api": config["kev"]["api_path"],
                    "error_class": type(exc).__name__,
                    "error_code": str(exc)[:100],
                    "attempts": config["kev"]["retries"],
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                })
                if smoke:
                    raise
            requests_made += 1
            if smoke:
                break
        print(f"Kev scoring checkpoint: {qid}; successful={successful}; failures={failures}")
        if smoke:
            break

    elapsed = time.perf_counter() - run_started
    result = {
        "successful_new_requests": successful,
        "failed_new_requests": failures,
        "requests_attempted": requests_made,
        "elapsed_seconds": round(elapsed, 3),
        "smoke_test": smoke,
        "health_model_fields": {k: health.get(k) for k in ("data", "models") if k in health},
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "build-index", "retrieve", "smoke", "score"))
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8008")
    parser.add_argument("--limit-questions", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config.resolve())
    work_dir, output_dir, _ = runtime_paths(config, args.work_dir, args.run_dir)
    if args.command == "preflight":
        summary = validate_inputs(REPO, config)
        summary["index_path_if_built"] = str(work_dir / "dense_index")
        summary["run_output_path"] = str(output_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "build-index":
        validate_inputs(REPO, config)
        result = build_or_check_index(config, work_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "retrieve":
        validate_inputs(REPO, config)
        if not (work_dir / "dense_index").exists():
            raise RuntimeError("Dense index directory is absent; run build-index first.")
        rows = retrieve_candidates(config, work_dir, output_dir, args.limit_questions)
        summary = {
            "questions_with_candidate_pools": len(rows),
            "candidate_counts": sorted({len(value) for value in rows.values()}),
            "candidate_ids_file": str(candidate_path(work_dir)),
            "passage_text_written": False,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.command == "smoke":
        validate_inputs(REPO, config)
        if not candidate_path(work_dir).exists():
            retrieve_candidates(config, work_dir, output_dir, limit_questions=1)
        result = score_candidates(config, work_dir, output_dir, args.base_url, smoke=True)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.command == "score":
        validate_inputs(REPO, config)
        result = score_candidates(
            config, work_dir, output_dir, args.base_url,
            smoke=False, limit_questions=args.limit_questions,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return


if __name__ == "__main__":
    main()
