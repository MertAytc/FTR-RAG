from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any


ROOT = Path("/content/ftr-rag") if Path("/content/ftr-rag").exists() else Path(__file__).resolve().parents[4]
RUN_ID = os.environ.get("FTR_RAGAS_RUN_ID", "20261213T1435_colab_dev075_ragas_gpt6_luna_001")
RUN_DIR = Path(os.environ.get("FTR_RUN_DIR", f"/content/ftr-rag/runs/{RUN_ID}"))
OUTPUT_DIR = Path(os.environ.get("FTR_RAGAS_DIR", str(RUN_DIR / "ragas")))
REFERENCE_PATH = ROOT / "data/benchmarks/expert_150_20261211/evaluation_only/expert_references_dev075.jsonl"
CROSSWALK_PATH = ROOT / "data/annotations/bidirectional_rag_gold_crosswalk_dev075_20261212_v9/question_component_crosswalk.jsonl"
JUDGE_BACKEND = os.environ.get("FTR_RAGAS_JUDGE_BACKEND", "openai").lower()
JUDGE_MODEL = os.environ.get("FTR_RAGAS_JUDGE_MODEL", "gpt-6-luna")
JUDGE_REASONING_EFFORT = "none"
EMBEDDING_MODEL = os.environ.get("FTR_RAGAS_EMBEDDING_MODEL", "text-embedding-3-small")
LOCAL_JUDGE_BASE_URL = os.environ.get("FTR_RAGAS_LOCAL_BASE_URL", "http://127.0.0.1:11434/v1")
RAGAS_VERSION = "0.4.4"
SEED = 20261212
TEMPERATURE = 0.0
CONDITIONS = (
    "A_static",
    "B_iterative_one_evidence_only_rewrite",
    "C_validated_memory",
    "E_write_only_ablation",
)
METRIC_NAMES = ("faithfulness", "answer_relevancy", "answer_correctness")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_generation(rows: list[dict[str, Any]]) -> None:
    keys = [(r.get("question_id"), r.get("condition")) for r in rows]
    if len(rows) != 300 or len(set(keys)) != 300:
        raise RuntimeError(f"Generation completeness gate failed: rows={len(rows)} unique_pairs={len(set(keys))}; expected 300")
    for condition in CONDITIONS:
        selected = [r for r in rows if r.get("condition") == condition]
        ids = {r.get("question_id") for r in selected}
        if len(selected) != 75 or ids != {f"FTR-{i:03d}" for i in range(1, 76)}:
            raise RuntimeError(f"Condition coverage gate failed for {condition}: {len(selected)} rows, {len(ids)} question IDs")
        if any(r.get("runtime_metadata_mode") != "all" for r in selected):
            raise RuntimeError(f"metadata_mode=all assertion failed in condition {condition}")


def full_gold_sets() -> tuple[set[str], set[str], dict[str, Any]]:
    components = read_jsonl(CROSSWALK_PATH)
    by_question: dict[str, list[dict[str, Any]]] = {}
    for row in components:
        if row.get("split") == "development" and row.get("evidence_required_for_recall"):
            by_question.setdefault(str(row["question_id"]), []).append(row)
    strict, strict_acceptable = set(), set()
    for qid, items in by_question.items():
        # Exclude clarification/extra-context questions from complete retrieval-gold scopes.
        if any(x.get("answerability") != "Cevaplanabilir" for x in items):
            continue
        labels = [str(x.get("label") or "UNRESOLVED") for x in items]
        strict_ok = bool(labels) and all(x == "STRICT_GOLD" for x in labels)
        both_ok = bool(labels) and all(x in {"STRICT_GOLD", "ACCEPTABLE"} for x in labels)
        if strict_ok:
            strict.add(qid)
        if both_ok:
            strict_acceptable.add(qid)
    return strict, strict_acceptable, {qid: len(rows) for qid, rows in by_question.items()}


def build_inputs() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_path = RUN_DIR / "generation_outputs.jsonl"
    rows = read_jsonl(source_path)
    validate_generation(rows)
    refs = {str(r["question_id"]): r for r in read_jsonl(REFERENCE_PATH)}
    strict_qids, strict_acc_qids, comp_counts = full_gold_sets()
    prepared: list[dict[str, Any]] = []
    for row in rows:
        qid = str(row["question_id"])
        ref = refs.get(qid, {})
        canonical = [str(x.get("text") or "") for x in row.get("canonical_contexts", []) if str(x.get("text") or "").strip()]
        memories = [str(x.get("text") or "") for x in row.get("derived_memory_contexts", []) if str(x.get("text") or "").strip()]
        # Keep provenance legible to the judge by using separate context items
        # with explicit source type headers; never concatenate memory into a
        # canonical guideline context.
        judge_contexts = ["[SOURCE_TYPE: canonical_source]\n" + x for x in canonical]
        judge_contexts += ["[SOURCE_TYPE: derived_memory]\n" + x for x in memories]
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        reference = str(ref.get("reference_answer") or "").strip()
        missing = []
        if not question: missing.append("missing_question")
        if not answer: missing.append("missing_answer")
        if not judge_contexts: missing.append("missing_contexts")
        if not reference: missing.append("missing_expert_reference")
        prepared.append({
            "blind_sample_id": hashlib.sha256(f"{SEED}|{qid}|{row['condition']}".encode()).hexdigest()[:16],
            "question_id": qid,
            "condition": row["condition"],  # join metadata only; never passed to a metric
            "question": question,
            "answer": answer,
            "canonical_contexts": canonical,
            "derived_memory_contexts": memories,
            "judge_contexts": judge_contexts,
            "reference_answer": reference,
            "source_type_counts": {"canonical_source": len(canonical), "derived_memory": len(memories)},
            "gold_scope": {
                "strict_only_complete": qid in strict_qids,
                "strict_plus_acceptable_complete": qid in strict_acc_qids,
                "required_component_count": comp_counts.get(qid, 0),
                "crosswalk_is_independent_expert_adjudication": False,
            },
            "input_status": "ready" if not missing else "incomplete",
            "missing_reasons": missing,
        })
    summary = {
        "run_id": RUN_ID,
        "input_generation_path": str(source_path),
        "input_generation_sha256": sha256(source_path),
        "reference_path": str(REFERENCE_PATH),
        "reference_sha256": sha256(REFERENCE_PATH),
        "rows": len(prepared),
        "ready_rows": sum(x["input_status"] == "ready" for x in prepared),
        "incomplete_rows": sum(x["input_status"] != "ready" for x in prepared),
        "missing_reason_counts": {reason: sum(reason in x["missing_reasons"] for x in prepared) for reason in sorted({reason for x in prepared for reason in x["missing_reasons"]})},
        "strict_only_complete_question_ids": sorted(strict_qids),
        "strict_plus_acceptable_complete_question_ids": sorted(strict_acc_qids),
        "strict_only_n": len(strict_qids),
        "strict_plus_acceptable_n": len(strict_acc_qids),
    }
    return prepared, summary


def serializable_prompts(metrics: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for name, metric in metrics.items():
        # RAGAS 0.4 collection metrics expose BasePrompt objects as attributes
        # (for example, Faithfulness.statement_generator_prompt), not through
        # get_prompts(). Keep compatibility with versions that do provide it.
        getter = getattr(metric, "get_prompts", None)
        if callable(getter):
            prompts = getter()
        else:
            prompts = {
                attribute_name: value
                for attribute_name, value in vars(metric).items()
                if callable(getattr(value, "to_string", None))
            }
        if not prompts:
            prompt_attributes = sorted(
                attribute_name
                for attribute_name in dir(metric)
                if "prompt" in attribute_name.lower()
            )
            raise RuntimeError(
                f"RAGAS metric {name} exposes no serializable prompt objects; "
                f"prompt-like attributes={prompt_attributes}"
            )
        result[name] = {}
        for prompt_name, prompt in prompts.items():
            if hasattr(prompt, "model_dump"):
                payload = prompt.model_dump(mode="json")
            elif hasattr(prompt, "dict"):
                payload = prompt.dict()
            elif hasattr(prompt, "__dataclass_fields__"):
                from dataclasses import asdict

                payload = asdict(prompt)
            else:
                payload = str(prompt)
            result[name][prompt_name] = payload
    return result


def redact_error(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"
    key = os.environ.get("OPENAI_API_KEY", "")
    if key:
        message = message.replace(key, "[REDACTED_API_KEY]")
    message = re.sub(r"sk-[A-Za-z0-9_-]{12,}", "[REDACTED_API_KEY]", message)
    return message[:1200]


async def score_one(metric: Any, kwargs: dict[str, Any]) -> float:
    result = await metric.ascore(**kwargs)
    return float(result.value)


def summarize_scores(scored: dict[str, dict[str, Any]], prepared: list[dict[str, Any]], repeat_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key = {(row["question_id"], row["condition"]): row for row in scored.values()}
    question_scope = {x["question_id"]: x["gold_scope"] for x in prepared}
    conditions = list(CONDITIONS)
    scopes = {
        "all_dev075_expert_reference": None,
        "strict_only_complete": {qid for qid, meta in question_scope.items() if meta["strict_only_complete"]},
        "strict_plus_acceptable_complete": {qid for qid, meta in question_scope.items() if meta["strict_plus_acceptable_complete"]},
    }
    out: dict[str, Any] = {"by_scope": {}, "paired_vs_A": {}, "repeatability": {}}
    baseline = conditions[0]
    for scope_name, qids in scopes.items():
        selected_qids = set(question_scope) if qids is None else set(qids)
        out["by_scope"][scope_name] = {"question_count": len(selected_qids), "conditions": {}}
        for condition in conditions:
            rows = [by_key.get((qid, condition)) for qid in selected_qids]
            rows = [r for r in rows if r is not None]
            metric_summary = {}
            for metric in METRIC_NAMES:
                vals = [float(r["scores"][metric]) for r in rows if r.get("metric_status", {}).get(metric) == "success" and isinstance(r.get("scores", {}).get(metric), (int, float))]
                metric_summary[metric] = {"n": len(vals), "mean": sum(vals) / len(vals) if vals else None, "missing_or_error": len(rows) - len(vals)}
            out["by_scope"][scope_name]["conditions"][condition] = metric_summary
        out["paired_vs_A"][scope_name] = {}
        for condition in conditions[1:]:
            comparison = {}
            for metric in METRIC_NAMES:
                deltas = []
                wins = losses = ties = 0
                for qid in selected_qids:
                    a = by_key.get((qid, baseline)); b = by_key.get((qid, condition))
                    if not a or not b or a.get("metric_status", {}).get(metric) != "success" or b.get("metric_status", {}).get(metric) != "success":
                        continue
                    av, bv = a.get("scores", {}).get(metric), b.get("scores", {}).get(metric)
                    if not isinstance(av, (int, float)) or not isinstance(bv, (int, float)):
                        continue
                    delta = float(bv) - float(av); deltas.append(delta)
                    if abs(delta) <= 1e-12: ties += 1
                    elif delta > 0: wins += 1
                    else: losses += 1
                comparison[metric] = {"paired_n": len(deltas), "mean_B_minus_A": sum(deltas) / len(deltas) if deltas else None, "wins": wins, "losses": losses, "ties": ties}
            out["paired_vs_A"][scope_name][condition] = comparison
    repeat_by_id = {(r["blind_sample_id"], r.get("repeat_index")): r for r in repeat_rows}
    first_by_id = {r["blind_sample_id"]: r for r in scored.values()}
    for metric in METRIC_NAMES:
        differences = []
        exact = 0
        for (blind_id, repeat_index), second in repeat_by_id.items():
            if repeat_index != 2 or second.get("metric_status", {}).get(metric) != "success":
                continue
            first = first_by_id.get(blind_id, {})
            if first.get("metric_status", {}).get(metric) != "success":
                continue
            a, b = first.get("scores", {}).get(metric), second.get("scores", {}).get(metric)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                differences.append(abs(float(a) - float(b)))
                exact += abs(float(a) - float(b)) <= 1e-12
        out["repeatability"][metric] = {"n_repeated_successful_pairs": len(differences), "mean_absolute_score_difference": sum(differences) / len(differences) if differences else None, "exact_score_matches": exact}
    return out


async def main_async() -> None:
    from openai import AsyncOpenAI
    from ragas import __version__ as actual_ragas_version
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy, Faithfulness

    if actual_ragas_version != RAGAS_VERSION:
        raise RuntimeError(f"Pinned RAGAS version mismatch: expected {RAGAS_VERSION}, found {actual_ragas_version}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prepared, input_summary = build_inputs()
    inputs_path = OUTPUT_DIR / "ragas_inputs_dev075.jsonl"
    inputs_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in prepared), encoding="utf-8")
    if JUDGE_BACKEND == "ollama":
        from ragas.embeddings import HuggingFaceEmbeddings

        client = AsyncOpenAI(api_key="local-no-key", base_url=LOCAL_JUDGE_BASE_URL, max_retries=0, timeout=600.0)
        llm = llm_factory(JUDGE_MODEL, client=client, temperature=TEMPERATURE, seed=SEED, max_tokens=2048)
        embeddings = HuggingFaceEmbeddings(model=EMBEDDING_MODEL, device="cpu")
        api_key_source = "not used; local Ollama endpoint on Colab loopback"
        judge_api = f"Ollama OpenAI-compatible API at {LOCAL_JUDGE_BASE_URL}"
    elif JUDGE_BACKEND == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            try:
                from google.colab import userdata
                api_key = userdata.get("OPENAI_API_KEY")
            except Exception as exc:
                raise RuntimeError("OPENAI_API_KEY must be available from Colab Secrets or the active Colab kernel environment; no local credential fallback is allowed.") from exc
        if not api_key:
            raise RuntimeError("Colab Secret OPENAI_API_KEY is missing or empty.")
        from ragas.embeddings.base import embedding_factory

        client = AsyncOpenAI(api_key=api_key, max_retries=2, timeout=120.0)
        del api_key
        llm = llm_factory(
            JUDGE_MODEL,
            client=client,
            reasoning_effort=JUDGE_REASONING_EFFORT,
            temperature=TEMPERATURE,
            seed=SEED,
            max_tokens=2048,
        )
        embeddings = embedding_factory("openai", model=EMBEDDING_MODEL, client=client)
        api_key_source = "Google Colab Secrets OPENAI_API_KEY; value not serialized"
        judge_api = "OpenAI Chat Completions through RAGAS Instructor adapter"
    else:
        raise ValueError(f"Unsupported FTR_RAGAS_JUDGE_BACKEND: {JUDGE_BACKEND}")
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=3),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
    }
    prompts = serializable_prompts(metrics)
    prompt_path = OUTPUT_DIR / "ragas_metric_prompts.json"
    prompt_path.write_text(json.dumps(prompts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    prompt_hashes = {name: hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest() for name, value in prompts.items()}
    (OUTPUT_DIR / "ragas_run_config.json").write_text(json.dumps({
        "run_id": RUN_ID,
        "ragas_version": actual_ragas_version,
        "judge_model": JUDGE_MODEL,
        "judge_reasoning_effort": JUDGE_REASONING_EFFORT if JUDGE_BACKEND == "openai" else "not_applicable",
        "judge_model_digest": os.environ.get("FTR_RAGAS_JUDGE_DIGEST"),
        "judge_model_quantization": "Q4_K_M" if JUDGE_BACKEND == "ollama" else None,
        "judge_backend": JUDGE_BACKEND,
        "judge_api": judge_api,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_backend": "local Hugging Face / sentence-transformers" if JUDGE_BACKEND == "ollama" else "OpenAI",
        "temperature": TEMPERATURE,
        "seed": SEED,
        "metrics": list(METRIC_NAMES),
        "metric_prompt_sha256": prompt_hashes,
        "answer_relevancy_strictness": 3,
        "condition_labels_sent_to_judge": False,
        "source_contexts_kept_separate": True,
        "api_key_source": api_key_source,
        "evaluation_scope": "development FTR-001 through FTR-075, A/B/C/E only",
        "human_evaluation_available": False,
        "input_summary": input_summary,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if os.environ.get("FTR_RAGAS_SMOKE") == "1":
        smoke_dir = OUTPUT_DIR / "smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        sample = next((row for row in prepared if row["input_status"] == "ready"), None)
        if sample is None:
            raise RuntimeError("Smoke run found no complete input record.")
        scores: dict[str, float | None] = {}
        metric_status: dict[str, str] = {}
        metric_errors: dict[str, str] = {}
        for metric_name in METRIC_NAMES:
            kwargs = {"user_input": sample["question"], "response": sample["answer"]}
            if metric_name == "faithfulness":
                kwargs["retrieved_contexts"] = sample["judge_contexts"]
            elif metric_name == "answer_correctness":
                kwargs["reference"] = sample["reference_answer"]
            try:
                scores[metric_name] = await score_one(metrics[metric_name], kwargs)
                metric_status[metric_name] = "success"
            except Exception as exc:
                scores[metric_name] = None
                metric_status[metric_name] = "error"
                metric_errors[metric_name] = redact_error(exc)
        smoke_result = {
            "run_id": RUN_ID,
            "kind": "smoke_only_not_experiment_result",
            "judge_backend": JUDGE_BACKEND,
            "judge_model": JUDGE_MODEL,
            "ragas_version": actual_ragas_version,
            "question_id": sample["question_id"],
            "metric_status": metric_status,
            "scores": scores,
            "metric_errors": metric_errors,
            "status": "success" if all(value == "success" for value in metric_status.values()) else "error",
        }
        if smoke_result["status"] != "success":
            (smoke_dir / "smoke_result.json").write_text(json.dumps(smoke_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"smoke_status": "error", "metric_status": metric_status, "metric_errors": metric_errors}, ensure_ascii=False), flush=True)
            raise RuntimeError(f"RAGAS {JUDGE_MODEL} smoke run failed; inspect the redacted smoke result.")
        (smoke_dir / "smoke_result.json").write_text(json.dumps(smoke_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"smoke_status": "success", "metric_status": metric_status, "ragas_version": actual_ragas_version, "judge_model": JUDGE_MODEL, "result_path": str(smoke_dir / "smoke_result.json")}, ensure_ascii=False), flush=True)
        return

    output_path = OUTPUT_DIR / "ragas_scores_dev075.jsonl"
    existing = {}
    if output_path.exists():
        existing = {r["blind_sample_id"]: r for r in read_jsonl(output_path)}
    pending = [x for x in prepared if x["blind_sample_id"] not in existing or not existing[x["blind_sample_id"]].get("_complete")]
    for index, row in enumerate(pending, 1):
        out = {
            "blind_sample_id": row["blind_sample_id"],
            "question_id": row["question_id"],
            "condition": row["condition"],  # joined only after scoring; excluded from metric kwargs
            "input_status": row["input_status"],
            "missing_reasons": row["missing_reasons"],
            "gold_scope": row["gold_scope"],
            "scores": dict(existing.get(row["blind_sample_id"], {}).get("scores") or {}),
            "metric_status": dict(existing.get(row["blind_sample_id"], {}).get("metric_status") or {}),
        }
        for metric_name in METRIC_NAMES:
            if out["metric_status"].get(metric_name) == "success":
                continue
            if row["input_status"] != "ready":
                applicable = not (metric_name == "faithfulness" and "missing_contexts" in row["missing_reasons"]) and not (metric_name == "answer_correctness" and "missing_expert_reference" in row["missing_reasons"])
                if not applicable or "missing_answer" in row["missing_reasons"] or "missing_question" in row["missing_reasons"]:
                    out["scores"][metric_name] = None
                    out["metric_status"][metric_name] = "not_evaluated_missing_input"
                    continue
            kwargs = {"user_input": row["question"], "response": row["answer"]}
            if metric_name == "faithfulness":
                kwargs["retrieved_contexts"] = row["judge_contexts"]
            elif metric_name == "answer_correctness":
                kwargs["reference"] = row["reference_answer"]
            try:
                out["scores"][metric_name] = await score_one(metrics[metric_name], kwargs)
                out["metric_status"][metric_name] = "success"
            except Exception as exc:
                out["scores"][metric_name] = None
                out["metric_status"][metric_name] = "error"
                out.setdefault("metric_errors", {})[metric_name] = redact_error(exc)
        out["_complete"] = all(out["metric_status"].get(name) in {"success", "not_evaluated_missing_input"} for name in METRIC_NAMES)
        append_jsonl(output_path, out)
        existing[row["blind_sample_id"]] = out
        if index % 10 == 0:
            print(json.dumps({"scored": index, "pending": len(pending), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), flush=True)

    # One fixed, seeded subset is scored a second time to inspect judge stability.
    qids = sorted({x["question_id"] for x in prepared})
    repeated_qids = sorted(random.Random(SEED).sample(qids, min(10, len(qids))))
    repeat_path = OUTPUT_DIR / "ragas_repeatability_subset.jsonl"
    repeated_keys = {(r.get("blind_sample_id"), r.get("repeat_index")) for r in read_jsonl(repeat_path)} if repeat_path.exists() else set()
    for row in prepared:
        if row["question_id"] not in repeated_qids:
            continue
        repeat_key = (row["blind_sample_id"], 2)
        if repeat_key in repeated_keys:
            continue
        repeat = {"blind_sample_id": row["blind_sample_id"], "question_id": row["question_id"], "condition": row["condition"], "repeat_index": 2, "scores": {}, "metric_status": {}}
        for metric_name in METRIC_NAMES:
            if row["input_status"] != "ready" or (metric_name == "faithfulness" and not row["judge_contexts"]) or (metric_name == "answer_correctness" and not row["reference_answer"]):
                repeat["scores"][metric_name] = None
                repeat["metric_status"][metric_name] = "not_evaluated_missing_input"
                continue
            kwargs = {"user_input": row["question"], "response": row["answer"]}
            if metric_name == "faithfulness": kwargs["retrieved_contexts"] = row["judge_contexts"]
            elif metric_name == "answer_correctness": kwargs["reference"] = row["reference_answer"]
            try:
                repeat["scores"][metric_name] = await score_one(metrics[metric_name], kwargs)
                repeat["metric_status"][metric_name] = "success"
            except Exception as exc:
                repeat["scores"][metric_name] = None
                repeat["metric_status"][metric_name] = "error"
                repeat.setdefault("metric_errors", {})[metric_name] = redact_error(exc)
        append_jsonl(repeat_path, repeat)
    scored_rows = read_jsonl(output_path) if output_path.exists() else []
    repeat_rows = read_jsonl(repeat_path) if repeat_path.exists() else []
    scored = {r["blind_sample_id"]: r for r in scored_rows}
    summary = {
        "run_id": RUN_ID,
        "rows_expected": 300,
        "rows_scored": len(existing),
        "condition_blinded_at_metric_call": True,
        "metric_success_counts": {m: sum(r.get("metric_status", {}).get(m) == "success" for r in existing.values()) for m in METRIC_NAMES},
        "metric_error_counts": {m: sum(r.get("metric_status", {}).get(m) == "error" for r in existing.values()) for m in METRIC_NAMES},
        "metric_missing_counts": {m: sum(r.get("metric_status", {}).get(m) == "not_evaluated_missing_input" for r in existing.values()) for m in METRIC_NAMES},
        "input_summary": input_summary,
        "repeatability_questions": repeated_qids,
        "repeatability_records_expected": 4 * len(repeated_qids),
        "repeatability_records_completed": len(read_jsonl(repeat_path)) if repeat_path.exists() else 0,
        "human_evaluation": "not performed; automated GPT judge scores are not expert validation",
        "clinical_safety_citation_accuracy_and_abstain_assessments": "not measured by RAGAS; separate human/rule-based assessment required",
        "paired_analysis": summarize_scores(scored, prepared, repeat_rows),
    }
    (OUTPUT_DIR / "ragas_completion_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())



