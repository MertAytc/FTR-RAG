"""CRAG-inspired evidence sufficiency pilot, split into dev then frozen test.

Shadow mode only: consumes saved BGE+Jina fused rankings (r_F); does not rerun
retrieval, use JEV/web, or change the saved ranking/generation pipeline.
No gold/reference/expected-behavior fields are loaded or sent to models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import ollama

ROOT = Path(os.getenv("FTR_PILOT_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SPLIT = ROOT / "data/processed/retrieval_100_goldchunks_v3/frozen/benchmark_dev_test_split.json"
RANKINGS = ROOT / "data/processed/retrieval_first50_bge_jina_equal512_tokenizerfix_20261118/equal512_rankings.jsonl"
RUN_CONFIG = ROOT / "data/processed/retrieval_first50_bge_jina_equal512_tokenizerfix_20261118/experiment_config.json"
OUT_ROOT = Path(os.getenv("FTR_PILOT_OUTPUT_DIR", str(ROOT / "data/processed/crag_evidence_sufficiency_pilot_20261129_colab"))).resolve()

# Retrieval-track cohort was verified from the 39-question run manifest.
COHORT_QIDS = [
    "FTR-001", "FTR-002", "FTR-003", "FTR-004", "FTR-005", "FTR-006", "FTR-007", "FTR-008", "FTR-009", "FTR-010",
    "FTR-011", "FTR-012", "FTR-013", "FTR-014", "FTR-015", "FTR-016", "FTR-017", "FTR-018", "FTR-019", "FTR-021",
    "FTR-022", "FTR-023", "FTR-024", "FTR-025", "FTR-026", "FTR-027", "FTR-028", "FTR-029", "FTR-030", "FTR-031",
    "FTR-032", "FTR-033", "FTR-039", "FTR-040", "FTR-041", "FTR-042", "FTR-043", "FTR-049", "FTR-050",
]
DEV_QIDS = ["FTR-001", "FTR-004", "FTR-010", "FTR-013", "FTR-015", "FTR-019", "FTR-025", "FTR-026", "FTR-028", "FTR-031", "FTR-032", "FTR-033", "FTR-039", "FTR-043"]
TEST_QIDS = [qid for qid in COHORT_QIDS if qid not in set(DEV_QIDS)]

JUDGE_MODEL = "qwen2.5:7b-instruct"
GENERATION_MODEL = "qwen3:8b"
# Frozen before seeing any pilot judgments; raw cross-encoder scores are not probabilities.
PRIMARY_LOW, PRIMARY_HIGH = 0.30, 0.70
THRESHOLD_PAIRS = [(0.20, 0.60), (0.30, 0.70), (0.40, 0.80)]
MAX_COMPONENTS = 4
JUDGE_MAX_PREDICT = 700
TOP20_MAX_PREDICT = 600
GEN_MAX_PREDICT = 300
NUM_CTX = 16384

JUDGE_SCHEMA: Dict[str, Any] = {
    "type": "object", "properties": {
        "components": {"type": "array", "maxItems": MAX_COMPONENTS, "items": {"type": "object", "properties": {
            "component_id": {"type": "string"}, "requirement": {"type": "string", "maxLength": 100}}, "required": ["component_id", "requirement"]}},
        "assessments": {"type": "array", "maxItems": MAX_COMPONENTS, "items": {"type": "object", "properties": {
            "component_index": {"type": "integer", "minimum": 0, "maximum": MAX_COMPONENTS - 1}, "support": {"type": "string", "enum": ["full", "partial", "none", "contradictory"]},
            "evidence": {"type": "array", "maxItems": 1, "items": {"type": "object", "properties": {"chunk_id": {"type": "string"}, "quote": {"type": "string", "maxLength": 180}}, "required": ["chunk_id", "quote"]}}}, "required": ["component_index", "support", "evidence"]}},
        "clarification_needed": {"type": "boolean"}, "clarification_reason": {"type": ["string", "null"], "maxLength": 120},
        "clarification_question": {"type": ["string", "null"], "maxLength": 160}, "overall_reason": {"type": "string", "maxLength": 160}},
    "required": ["components", "assessments", "clarification_needed", "clarification_reason", "clarification_question", "overall_reason"]}
TOP20_SCHEMA: Dict[str, Any] = {"type": "object", "properties": {"component_checks": {"type": "array", "maxItems": MAX_COMPONENTS, "items": {"type": "object", "properties": {
    "component_id": {"type": "string"}, "support": {"type": "string", "enum": ["found", "partial", "not_found", "contradictory"]},
    "evidence": {"type": "array", "maxItems": 1, "items": {"type": "object", "properties": {"chunk_id": {"type": "string"}, "quote": {"type": "string", "maxLength": 180}}, "required": ["chunk_id", "quote"]}}}, "required": ["component_id", "support", "evidence"]}}}, "required": ["component_checks"]}

JUDGE_SYSTEM = """Audit evidence sufficiency using ONLY the question and passages. Identify at most four minimum answer components; assess each component across the passage set as full, partial, none, or contradictory. Multi-passage support is allowed. For full/partial/contradictory, give ONE exact quote of at most 12 words and its chunk ID. For none use empty chunk_id and quote. Keep component requirements under 10 words. In assessments, use component_index as the zero-based position of that component in the components array; return exactly one assessment for each component, in the same order. Do not invent or repeat component IDs. No outside knowledge, gold/reference/expected behavior. Missing evidence alone is not clarification; clarify only missing user-specific facts that could change an answer. Return compact JSON only."""
TOP20_SYSTEM = """Post-hoc diagnostic only. Use only the listed components missing from Top-5 and the already-saved rank 6-20 passages. Do not use outside knowledge, search, or revise the Top-5 decision. Return exact short quotes and chunk IDs when found. Keep reasons brief."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_rankings(qids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    wanted = set(qids)
    found: Dict[str, Dict[str, Any]] = {}
    # Stream rows and deserialize only allowed qids; no gold/reference benchmark is read.
    with RANKINGS.open("r", encoding="utf-8") as f:
        for line in f:
            if '"question_id"' not in line:
                continue
            row = json.loads(line)
            question_id = row.get("question_id")
            if question_id in wanted:
                found[question_id] = row
    if set(found) != wanted:
        raise ValueError(f"Saved ranking qid mismatch; missing={sorted(wanted-set(found))}, extra={sorted(set(found)-wanted)}")
    return found


def fetch_chunks(ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    wanted = set(ids)
    chunks_dir = ROOT / "data/processed/chunks_source_corrected_20261028"
    paths = sorted(p for p in chunks_dir.glob("*.json") if p.name != "_quality_report.json")
    # Exact-ID hydration from the frozen source corpus; deliberately no Chroma search.
    for i, path in enumerate(paths, 1):
        with path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        items = raw.get("chunks", []) if isinstance(raw, dict) else raw if isinstance(raw, list) else []
        for chunk in items:
            if not isinstance(chunk, dict):
                continue
            cid = str(chunk.get("chunk_id") or chunk.get("id") or "").strip()
            if cid in wanted:
                found.setdefault(cid, {"text": chunk.get("text") or chunk.get("document") or "", "metadata": chunk.get("metadata") or {}})
        if i % 10 == 0 or i == len(paths):
            print(f"Hydrating saved candidate IDs: {i}/{len(paths)} source files; resolved {len(found)}/{len(wanted)}", flush=True)
        if wanted <= found.keys():
            break
    return found


def normalized(text: str) -> str:
    return " ".join(str(text).split())


def verify_quote(quote: str, text: str) -> bool:
    if not quote:
        return False
    return quote in text or normalized(quote) in normalized(text)


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    return ordered[max(0, min(len(ordered)-1, math.ceil(p*len(ordered))-1))]


def classify_score(scores: Sequence[float], low: float, high: float) -> str:
    if not scores:
        return "ungradable"
    if max(scores) >= high:
        return "sufficient"
    if all(s < low for s in scores):
        return "insufficient"
    return "partially_sufficient"


def b_status(components: Sequence[Dict[str, Any]], assessments: Sequence[Dict[str, Any]]) -> str:
    if not components:
        return "ungradable"
    by_id = {str(x.get("component_id")): x for x in assessments}
    supports = [by_id.get(str(c["component_id"]), {}).get("support", "none") for c in components]
    if len(by_id) < len(components):
        return "ungradable"
    if all(s == "full" for s in supports):
        return "sufficient"
    if any(s in {"full", "partial", "contradictory"} for s in supports):
        return "partially_sufficient"
    return "insufficient"


def call_json(system: str, prompt: str, schema: Dict[str, Any], max_predict: int) -> Tuple[Dict[str, Any], float, Dict[str, Any]]:
    start = time.perf_counter()
    retries = 0
    while True:
        res = ollama.chat(model=JUDGE_MODEL, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            format=schema, think=False, options={"temperature": 0.0, "num_predict": max_predict + (300 if retries else 0), "num_ctx": NUM_CTX})
        try:
            value = json.loads(res.get("message", {}).get("content", ""))
            break
        except json.JSONDecodeError as exc:
            if retries:
                raise ValueError(f"Judge returned invalid/truncated JSON after one retry: {exc}") from exc
            retries += 1
    elapsed = time.perf_counter() - start
    usage = {k: res.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration")}
    usage["json_retry_count"] = retries
    return value, elapsed, usage


def judge_prompt(question: str, passages: Sequence[Dict[str, Any]]) -> str:
    blocks = [f"[chunk_id={p['chunk_id']}]\n{p['text']}\n[/chunk]" for p in passages]
    return ("Identify only essential answer components (max 4; <=10 words each). Assess support across the passage set. For supported items provide one exact quote <=12 words and the source chunk_id; for none use empty strings. Do not explain at length. Return compact schema only.\n\nQUESTION:\n"
        + question + "\n\nSAVED r_F TOP-5, IN ORDER:\n" + "\n\n".join(blocks))


def top20_prompt(question: str, missing: Sequence[Dict[str, Any]], passages: Sequence[Dict[str, Any]]) -> str:
    parts = [f"[chunk_id={p['chunk_id']}, saved_rank={p['rank']}]\n{p['text']}\n[/chunk]" for p in passages]
    return ("Check whether any listed missing components appear in these saved rank 6-20 passages. Do not revise prior decision. Quote exact support.\nQUESTION:\n"
        + question + "\nMISSING COMPONENTS:\n" + json.dumps(missing, ensure_ascii=False) + "\nSAVED PASSAGES:\n" + "\n\n".join(parts))


def generation_context(passages: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    from src.generation.context_assembly import assemble_context
    prepared = [{"id": p["chunk_id"], "document": p["text"], "metadata": p.get("metadata") or {}} for p in passages]
    # Keep compatibility with older project snapshots; both optional flags default to False.
    result = assemble_context(prepared, max_sources=5, exclude_reference_only=False)
    ids = [str(s.get("chunk_id")) for s in result.get("sources", [])]
    expected = [p["chunk_id"] for p in passages]
    if ids != expected:
        raise ValueError(f"Context assembly changed candidate order: expected={expected}, actual={ids}")
    return result


def generate(question: str, context: Dict[str, Any]) -> Tuple[str, Optional[float], float, Dict[str, Any]]:
    from src.generation.grounded_generation import ENGLISH_SYSTEM_PROMPT, validate_citations
    prompt = f"CLINICAL QUESTION:\n{question}\n\nCONTEXT:\n{context['context_text']}\n\nAnswer only from the supplied context. Do not use outside knowledge."
    start = time.perf_counter(); first = None; pieces: List[str] = []; final: Dict[str, Any] = {}
    stream = ollama.chat(model=GENERATION_MODEL, messages=[{"role": "system", "content": ENGLISH_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        think=False, stream=True, options={"temperature": 0.0, "num_predict": GEN_MAX_PREDICT, "num_ctx": NUM_CTX})
    for item in stream:
        token = (item.get("message") or {}).get("content") or ""
        if token and first is None: first = time.perf_counter()
        if token: pieces.append(token)
        if item.get("done"): final = item
    end = time.perf_counter(); answer = "".join(pieces).strip()
    if not answer: raise RuntimeError("Generation returned an empty answer")
    ttft = (first-start) if first else None
    meta = {"grounded_citation_valid": validate_citations(answer, len(context.get("sources", []))), **{k: final.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count", "eval_count", "eval_duration")}}
    return answer, ttft, end-start, meta


def append(path: Path, obj: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n"); f.flush()


def prompt_hashes() -> Dict[str, str]:
    from src.generation.grounded_generation import ENGLISH_SYSTEM_PROMPT
    return {"judge_system": hashlib.sha256(JUDGE_SYSTEM.encode()).hexdigest(), "top20_system": hashlib.sha256(TOP20_SYSTEM.encode()).hexdigest(), "generation_system": hashlib.sha256(ENGLISH_SYSTEM_PROMPT.encode()).hexdigest(), "judge_schema": json_hash(JUDGE_SCHEMA), "top20_schema": json_hash(TOP20_SCHEMA)}


def run_phase(phase: str) -> None:
    if len(COHORT_QIDS) != 39 or len(DEV_QIDS) != 14 or len(TEST_QIDS) != 25 or set(DEV_QIDS) & set(TEST_QIDS):
        raise RuntimeError("Hard-coded cohort allowlists are inconsistent")
    if set(DEV_QIDS) | set(TEST_QIDS) != set(COHORT_QIDS):
        raise RuntimeError("Dev/test allowlists do not partition the 39-question cohort")
    split = read_json(SPLIT); dev_allowed = set(split["dev_qids"]); test_allowed = set(split["test_qids"])
    if not set(DEV_QIDS) <= dev_allowed or not set(TEST_QIDS) <= test_allowed:
        raise RuntimeError("Current 39-question cohort no longer matches frozen split IDs")

    phase_dir = OUT_ROOT / ("dev14" if phase == "dev" else "test25")
    phase_dir.mkdir(parents=True, exist_ok=True)
    result_path, fail_path = phase_dir / "pilot_results.jsonl", phase_dir / "pilot_failures.jsonl"
    cfg_path, report_path = phase_dir / "pilot_config.json", phase_dir / "pilot_report.md"
    if result_path.exists() and result_path.stat().st_size:
        raise FileExistsError(f"Refusing to overwrite existing phase outputs: {result_path}")

    run_cfg = read_json(RUN_CONFIG)
    if run_cfg.get("question_count") != 50 or run_cfg.get("fixed_candidate_count_per_question") != 20:
        raise RuntimeError("Saved r_F run manifest is not the expected 50-question/Top-20 artifact")
    if run_cfg.get("models", {}).get("BGE", {}).get("max_length") != run_cfg.get("models", {}).get("Jina", {}).get("max_length"):
        raise RuntimeError("Saved BGE/Jina run does not use equal max lengths")
    run_hash = sha256_file(RUN_CONFIG)
    ranks = load_rankings(DEV_QIDS if phase == "dev" else TEST_QIDS)

    if phase == "dev":
        protocol = {"protocol_version": "1.0", "frozen_after": "dev14", "created_utc": datetime.now(timezone.utc).isoformat(),
            "run_config_sha256": run_hash, "rankings_file": str(RANKINGS), "rankings_sha256": sha256_file(RANKINGS),
            "split_sha256": sha256_file(SPLIT), "prompt_and_schema_sha256": prompt_hashes(), "judge_model": JUDGE_MODEL,
            "generation_model": GENERATION_MODEL, "thresholds": {"low": PRIMARY_LOW, "high": PRIMARY_HIGH, "sensitivity_pairs": THRESHOLD_PAIRS},
            "judge_temperature": 0.0, "judge_num_ctx": NUM_CTX, "judge_num_predict": JUDGE_MAX_PREDICT,
            "top20_num_predict": TOP20_MAX_PREDICT, "generation_temperature": 0.0, "generation_num_ctx": NUM_CTX, "generation_num_predict": GEN_MAX_PREDICT,
            "decision_rules": {"A": "saved per-passage BGE raw scores within r_F Top-5; max>=high sufficient; all<low insufficient; otherwise partial; no probability claim",
            "B": "extract <=5 required components; all full=sufficient; any partial/full/contradictory with a gap=partial; all none=insufficient; evidence quotes must match source text",
            "generation": "single local Qwen3:8b generation from exact saved r_F Top-5 order; no neighbors/commentary/metadata cards/expected behavior/gold"},
            "dev_qids": DEV_QIDS, "test_qids": TEST_QIDS, "test_use": "not consulted for threshold/prompt selection; processing starts only after dev protocol freeze"}
    else:
        protocol_path = OUT_ROOT / "dev14" / "frozen_protocol.json"
        if not protocol_path.exists():
            raise RuntimeError("Test phase blocked: complete dev14 phase and freeze frozen_protocol.json first")
        protocol = read_json(protocol_path)
        if protocol.get("run_config_sha256") != run_hash or protocol.get("split_sha256") != sha256_file(SPLIT) or protocol.get("prompt_and_schema_sha256") != prompt_hashes():
            raise RuntimeError("Frozen protocol does not match current inputs/prompts/schema; do not process test until resolved")
        if protocol.get("dev_complete_count") != len(DEV_QIDS):
            raise RuntimeError("Dev phase is not complete; test phase remains blocked")

    candidate_ids: List[str] = []
    for qid, row in ranks.items():
        if len(row.get("fusion_ranked", [])) != 20 or len(row.get("rrf_top20_ids", [])) != 20:
            raise ValueError(f"Saved Top-20 incomplete for {qid}")
        if len({str(x["chunk_id"]) for x in row["fusion_ranked"]}) != 20:
            raise ValueError(f"Duplicate r_F candidate ID for {qid}")
        candidate_ids.extend(str(x["chunk_id"]) for x in row["fusion_ranked"])
    chunk_map = fetch_chunks(sorted(set(candidate_ids)))
    missing = sorted(set(candidate_ids)-set(chunk_map))
    if missing: raise RuntimeError(f"Saved candidates missing from dense index: {len(missing)}; examples={missing[:5]}")
    model_list = {m.model for m in ollama.list().models}
    if JUDGE_MODEL not in model_list or GENERATION_MODEL not in model_list:
        raise RuntimeError(f"Local Ollama models missing. Need {JUDGE_MODEL}, {GENERATION_MODEL}; found={sorted(model_list)}")

    qids = DEV_QIDS if phase == "dev" else TEST_QIDS
    failures: List[Dict[str, Any]] = []; result_rows: List[Dict[str, Any]] = []
    for i, qid in enumerate(qids, 1):
        saved = ranks[qid]; question = str(saved.get("query") or saved.get("question") or "").strip()
        if not question: raise RuntimeError(f"Saved ranking row has no question text: {qid}")
        fusion = saved["fusion_ranked"]
        bge = {str(x["chunk_id"]): float(x["score"]) for x in saved.get("bge_ranked", [])}
        jina = {str(x["chunk_id"]): float(x["score"]) for x in saved.get("jina_ranked", [])}
        top5 = []
        for pos, entry in enumerate(fusion[:5]):
            cid = str(entry["chunk_id"]); stored = chunk_map[cid]
            meta = stored.get("metadata") or {}
            top5.append({"rank": pos+1, "chunk_id": cid, "text": str(stored.get("text") or ""), "metadata": meta,
                "doc_name": meta.get("doc_name") or meta.get("source_file"), "page": meta.get("page_number") or meta.get("page"),
                "bge_score": bge.get(cid), "jina_score": jina.get(cid), "r_f_score": entry.get("rrf_fusion_score")})
        tail = [{"rank": pos+1, "chunk_id": str(fusion[pos]["chunk_id"]), "text": str(chunk_map[str(fusion[pos]["chunk_id"])].get("text") or "")} for pos in range(5,20)]
        scores = [p["bge_score"] for p in top5 if p["bge_score"] is not None]
        a_time_start = time.perf_counter(); a_status = classify_score(scores, PRIMARY_LOW, PRIMARY_HIGH); a_elapsed = time.perf_counter()-a_time_start
        sensitivity = {f"low_{lo:.2f}_high_{hi:.2f}": classify_score(scores, lo, hi) for lo,hi in THRESHOLD_PAIRS}
        row: Dict[str, Any] = {"question_id": qid, "question": question, "split": phase, "r_f_top20_ids": [str(x["chunk_id"]) for x in fusion], "top5": top5,
            "a_status": a_status, "a_best_bge_score": max(scores) if scores else None, "a_threshold_sensitivity": sensitivity,
            "b_status": "ungradable", "components": [], "assessments": [], "missing_components": [], "top20_gap_audit": {"status":"not_run","component_checks":[]},
            "clarification": None, "recommended_behavior": "unavailable", "generation": {"status":"pending"},
            "timing_seconds": {"a_control":a_elapsed,"b_top5_judge":None,"top20_gap_audit":None,"generation_ttft":None,"generation_total":None}}
        try:
            jp = judge_prompt(question, top5); judged, judge_s, ju = call_json(JUDGE_SYSTEM, jp, JUDGE_SCHEMA, JUDGE_MAX_PREDICT)
            components = judged.get("components") or []; assessments = judged.get("assessments") or []
            if not components or len(components)>MAX_COMPONENTS: raise ValueError("Judge returned no components or exceeded max component count")
            if len(assessments) != len(components): raise ValueError("Judge assessment count does not match component count")
            for assessment in assessments:
                component_index = assessment.pop("component_index", None)
                if not isinstance(component_index, int) or component_index < 0 or component_index >= len(components):
                    raise ValueError("Judge returned an invalid component_index")
                assessment["component_id"] = str(components[component_index]["component_id"])
            byid = {str(a.get("component_id")):a for a in assessments}; component_ids={str(c["component_id"]) for c in components}
            if len(byid)!=len(assessments) or set(byid)!=component_ids: raise ValueError("Judge assessment IDs do not exactly match component IDs")
            top5_text={p["chunk_id"]:p["text"] for p in top5}
            for ass in assessments:
                verified=[]
                for ev in ass.get("evidence",[]):
                    cid=str(ev.get("chunk_id") or ""); quote=str(ev.get("quote") or ""); ok=cid in top5_text and verify_quote(quote,top5_text[cid])
                    verified.append({"chunk_id":cid,"quote":quote,"quote_verified":bool(ok)})
                ass["evidence"]=verified
                if ass.get("support") in {"full","partial"} and not any(e["quote_verified"] for e in verified): ass["support"]="none"
            row["components"]=components; row["assessments"]=assessments; row["b_status"]=b_status(components,assessments)
            row["missing_components"]=[c for c in components if byid[str(c["component_id"])].get("support")!="full"]
            row["b_rationale"]=str(judged.get("overall_reason") or "")
            row["clarification"]={"needed":bool(judged.get("clarification_needed")),"reason":judged.get("clarification_reason"),"question":judged.get("clarification_question")}
            row["recommended_behavior"]="ask_clarification" if row["clarification"]["needed"] else ("answer" if row["b_status"]=="sufficient" else "evidence_insufficient")
            row["judge"]={"model":JUDGE_MODEL,"temperature":0,"usage":ju,"prompt_sha256":hashlib.sha256(jp.encode()).hexdigest()}; row["timing_seconds"]["b_top5_judge"]=judge_s
            missing_components=row["missing_components"]
            if missing_components:
                tp=top20_prompt(question,missing_components,tail)
                try:
                    checked,diag_s,tu=call_json(TOP20_SYSTEM,tp,TOP20_SCHEMA,TOP20_MAX_PREDICT)
                    tailtext={p["chunk_id"]:p["text"] for p in tail}; checks=checked.get("component_checks") or []
                    if {str(c.get("component_id")) for c in checks} != {str(c["component_id"]) for c in missing_components}: raise ValueError("Top-20 diagnostic component IDs mismatch")
                    for check in checks:
                        evs=[]
                        for ev in check.get("evidence",[]):
                            cid=str(ev.get("chunk_id") or ""); quote=str(ev.get("quote") or ""); evs.append({"chunk_id":cid,"quote":quote,"quote_verified":bool(cid in tailtext and verify_quote(quote,tailtext[cid]))})
                        check["evidence"]=evs
                        if check.get("support") in {"found","partial"} and not any(e["quote_verified"] for e in evs): check["support"]="not_found"
                    row["top20_gap_audit"]={"status":"completed","component_checks":checks,"usage":tu,"prompt_sha256":hashlib.sha256(tp.encode()).hexdigest()}; row["timing_seconds"]["top20_gap_audit"]=diag_s
                except Exception as diag_exc:
                    row["top20_gap_audit"]={"status":"failed","error":f"{type(diag_exc).__name__}: {diag_exc}","component_checks":[]}; row["timing_seconds"]["top20_gap_audit"]=None
            else: row["top20_gap_audit"]={"status":"not_needed","component_checks":[]}
            context=generation_context(top5); answer,ttft,gen_s,gm=generate(question,context)
            row["generation"]={"status":"completed","model":GENERATION_MODEL,"temperature":0,"response":answer,"context_chunk_ids":[x.get("chunk_id") for x in context.get("sources",[])],"context_text":context.get("context_text"),"context_source_count":context.get("source_count"),"table_neighbor_count":0,"commentary_included":False,"expected_behavior_included":False,"grounded_citation_valid":gm.pop("grounded_citation_valid"),"ttft_seconds":ttft,"total_generation_seconds":gen_s,"usage":gm}
            row["timing_seconds"]["generation_ttft"]=ttft; row["timing_seconds"]["generation_total"]=gen_s; row["status"]="completed"
        except Exception as e:
            row["status"]="failed"; row["error"]=f"{type(e).__name__}: {e}"; failures.append({"question_id":qid,"error":row["error"]}); append(fail_path,failures[-1])
        append(result_path,row); result_rows.append(row)
        print(f"[{i}/{len(qids)}] {phase} {qid}: status={row['status']} A={row['a_status']} B={row['b_status']} judge_s={row['timing_seconds']['b_top5_judge']} gen_s={row['timing_seconds']['generation_total']} error={row.get('error','')}",flush=True)

    if not fail_path.exists(): fail_path.write_text("",encoding="utf-8")
    completed=[r for r in result_rows if r.get("status")=="completed"]
    counts={s:sum(r.get("b_status")==s for r in completed) for s in ("sufficient","partially_sufficient","insufficient","ungradable")}
    a_counts={s:sum(r.get("a_status")==s for r in completed) for s in ("sufficient","partially_sufficient","insufficient","ungradable")}
    agreement=sum(r.get("a_status")==r.get("b_status") for r in completed)
    def timing(label: str, field: str) -> str:
        vals=[float(r["timing_seconds"][field]) for r in result_rows if r.get("timing_seconds",{}).get(field) is not None]
        return f"{label}: n={len(vals)}, p50={percentile(vals,.5)}, p95={percentile(vals,.95)} seconds"
    lines=["# CRAG-inspired evidence sufficiency pilot — shadow mode","",f"Phase: {phase}; completed {len(completed)}/{len(qids)}; failed {len(failures)}.","No retrieval, reranking, JEV, web search, gold/reference, or expected-behavior input was used. A/B decisions did not control generation.","", "## Cohort", "",f"Question IDs ({len(qids)}): {', '.join(qids)}.",f"Source saved run: `{RANKINGS}`; run config `{RUN_CONFIG}` (SHA-256 `{run_hash}`).","Saved equal-512 BGE/Jina rank-fusion r_F Top-20; BGE/Jina max length equal; models and RRF details are retained in phase config.",f"Hydrated saved candidate texts by exact ID from the existing Chroma collection; {len(set(candidate_ids))} unique IDs resolved; missing={len(missing)}.","Questions, gold and answers from the locked 1002A v7 set were not loaded. This ‘test25’ label refers only to the frozen split’s test overlap inside the existing 39-question pilot cohort; it is not the 1002A final test set.","", "## A/B decision counts", "",f"A single-passage score control: {a_counts}.",f"B component-set coverage judge: {counts}.",f"A/B agreement: {agreement}/{len(completed)}; model-to-model agreement only, not accuracy.","No verified expert evidence-sufficiency labels were available; false acceptance and unnecessary abstention rates are not estimable.","", "## Timing", "",timing("A threshold control","a_control"),timing("B Top-5 judge","b_top5_judge"),timing("Top-20 gap audit","top20_gap_audit"),timing("Generation TTFT","generation_ttft"),timing("Generation total","generation_total"),"", "## Per-question", "","| QID | A score/status | B status | Components | Missing in Top-5 | Found in saved ranks 6–20 | Generation |","|---|---|---|---:|---|---|---|"]
    for r in result_rows:
        miss=[c.get("component_id") for c in r.get("missing_components",[])]; rescued=[x.get("component_id") for x in r.get("top20_gap_audit",{}).get("component_checks",[]) if x.get("support") in {"found","partial"}]
        lines.append(f"| {r['question_id']} | {r.get('a_best_bge_score')} / {r.get('a_status')} | {r.get('b_status')} | {len(r.get('components',[]))} | {', '.join(miss) or '—'} | {', '.join(rescued) or 'not found/not checked'} | {r.get('generation',{}).get('status')} |")
    lines += ["","## Limitations","","- Local Qwen evidence judgments and component extraction are model outputs; an expert must review disagreements before treating them as labels.","- A's thresholds are predeclared exploratory cross-encoder score cutoffs, not calibrated confidence probabilities.","- Top-20 diagnostics use only saved ranks 6–20 and cannot change the Top-5 decision; ‘not found’ does not mean absent from the corpus.","- Generation is recorded for reproducibility, not scored for clinical quality. It receives exact r_F Top-5 only, no neighbors/commentary/source cards/expected_behavior.","- Current 39-question retrieval cohort is a subset of the first-50 saved run. This is a development pilot plus a frozen-configuration held-out slice, not an independent clinical validation.","","## Files","",f"- Results: `{result_path}`",f"- Failures: `{fail_path}`",f"- Config: `{cfg_path}`",f"- Report: `{report_path}`"]
    report_path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    cfg={"phase":phase,"created_utc":datetime.now(timezone.utc).isoformat(),"question_count":len(qids),"question_ids":qids,"completed":len(completed),"failed":len(failures),"source_cohort_count":39,"split_path":str(SPLIT),"split_sha256":sha256_file(SPLIT),"rankings_path":str(RANKINGS),"rankings_sha256":sha256_file(RANKINGS),"run_config_path":str(RUN_CONFIG),"run_config_sha256":run_hash,"saved_run":run_cfg,"chunk_index_collection":__import__("src.retrieval.config",fromlist=["COLLECTION_NAME"]).COLLECTION_NAME,"candidate_unique_ids":len(set(candidate_ids)),"candidate_ids_resolved":not missing,"missing_candidate_ids":missing,"judge_model":JUDGE_MODEL,"generation_model":GENERATION_MODEL,"judge_temperature":0,"judge_num_ctx":NUM_CTX,"judge_num_predict":JUDGE_MAX_PREDICT,"top20_num_predict":TOP20_MAX_PREDICT,"generation_num_predict":GEN_MAX_PREDICT,"prompt_hashes":prompt_hashes(),"A_thresholds":{"low":PRIMARY_LOW,"high":PRIMARY_HIGH,"sensitivity_pairs":THRESHOLD_PAIRS,"status":"exploratory, predeclared, uncalibrated"},"a_counts":a_counts,"b_counts":counts,"ab_agreement":agreement,"timings":{"a_control":timing("","a_control"),"b_top5_judge":timing("","b_top5_judge"),"top20_gap_audit":timing("","top20_gap_audit"),"generation_ttft":timing("","generation_ttft"),"generation_total":timing("","generation_total")},"results_path":str(result_path),"failures_path":str(fail_path),"report_path":str(report_path)}
    cfg_path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    if phase=="dev":
        if len(completed)!=len(DEV_QIDS): print("WARNING: dev incomplete; frozen protocol not created; test phase blocked.",flush=True)
        else:
            protocol["dev_complete_count"]=len(completed); protocol["dev_results_sha256"]=sha256_file(result_path); protocol["frozen_dev_config_sha256"]=sha256_file(cfg_path)
            (OUT_ROOT/"dev14"/"frozen_protocol.json").write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"phase":phase,"completed":len(completed),"failed":len(failures),"results":str(result_path),"report":str(report_path),"config":str(cfg_path)},ensure_ascii=False,indent=2),flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--phase",choices=["dev","test"],required=True); args=parser.parse_args(); run_phase(args.phase)


if __name__=="__main__": main()

