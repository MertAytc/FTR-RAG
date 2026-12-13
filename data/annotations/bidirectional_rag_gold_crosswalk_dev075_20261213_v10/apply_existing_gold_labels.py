from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CANDIDATES = ROOT / "data/annotations/bidirectional_rag_gold_crosswalk_dev075_20261212_v8/chunk_classification.csv"
V3 = ROOT / "FTR_RAG_100_Benchmark_Questions_GoldChunks_v3.json"
CHUNKS_DIR = ROOT / "data/processed/chunks_context_tables_v1_workbook_metadata"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def norm(text: str) -> str:
    text = (text or "").replace("\ufffd", " ").replace("\u00ad", "")
    text = text.casefold().replace("&", " and ")
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


def load_chunks() -> dict[str, dict]:
    found = {}
    for path in sorted(CHUNKS_DIR.glob("*.chunks.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for chunk in data.get("chunks", []):
            cid = str(chunk.get("chunk_id") or chunk.get("id") or "")
            if cid:
                found[cid] = {"chunk": chunk, "source_file": path.name}
    return found


def legacy_classes() -> tuple[dict[tuple[str, str], dict], dict[str, dict]]:
    questions = json.loads(V3.read_text(encoding="utf-8-sig"))
    qmap = {}
    labels: dict[tuple[str, str], dict] = {}
    for item in questions:
        qid = str(item.get("id", ""))
        if not qid or int(qid.rsplit("-", 1)[-1]) > 75:
            continue
        qmap[qid] = item
        for cid in item.get("gold_chunk_ids") or []:
            labels[(qid, str(cid))] = {"class": "STRICT_GOLD", "rationale": "GoldChunks v3 strict gold_chunk_ids preserved as prior project label."}
        for cid in item.get("acceptable_chunk_ids") or []:
            labels.setdefault((qid, str(cid)), {"class": "ACCEPTABLE", "rationale": "GoldChunks v3 acceptable_chunk_ids preserved as prior project label."})
        for group in item.get("partial_relevance_groups") or []:
            for cid in group.get("chunk_ids") or []:
                labels.setdefault((qid, str(cid)), {"class": "PARTIAL", "rationale": str(group.get("rationale") or "GoldChunks v3 partial_relevance_groups preserved as prior project label.")})
        for cid in item.get("excluded_gold_chunk_ids") or []:
            labels.setdefault((qid, str(cid)), {"class": "EXCLUDED_PRIOR", "rationale": "GoldChunks v3 explicitly excluded this chunk."})
    return labels, qmap


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    candidates = read_csv(CANDIDATES)
    old, qmap = legacy_classes()
    chunks = load_chunks()
    output = []
    included_pairs = set()
    for row in candidates:
        qid, cid = row["question_id"], row["chunk_id"]
        included_pairs.add((qid, cid))
        legacy = old.get((qid, cid))
        canonical = chunks.get(cid)
        text = str((canonical or {}).get("chunk", {}).get("text", ""))
        gold_passage = str(qmap.get(qid, {}).get("gold_passage", ""))
        exact = (
            str(row.get("canonical_text_contains_full_gold_passage", "")).lower() == "true"
            or bool(norm(gold_passage) and norm(gold_passage) in norm(text))
        )
        if exact:
            label = "STRICT_GOLD"
            provenance = "verified_full_passage_match"
            rationale = "Full expert gold passage found in the canonical chunk after conservative normalization."
        elif legacy:
            label = legacy["class"]
            provenance = "inherited_GoldChunks_v3"
            rationale = legacy["rationale"]
        else:
            # Do not turn missing review into a false positive PARTIAL label.
            label = "EXCLUDED_FROM_GOLD"
            provenance = "no_prior_positive_label_or_full_passage_match"
            rationale = "No prior strict/acceptable/partial label and no full expert-passage match. Excluded from the positive gold set; this is not a claim that the chunk is clinically irrelevant."
        output.append({
            **row,
            "class": label,
            "class_source": provenance,
            "class_rationale": rationale,
            "full_expert_passage_match_in_current_chunk": str(exact),
            "canonical_chunk_present": str(bool(canonical)),
            "prior_v3_class": legacy["class"] if legacy else "",
            "component_adjudication": "not_performed; prior v3 classes are question-level and not a component-by-component expert consensus",
        })

    # The 760-row candidate pool did not contain every chunk already labeled in
    # GoldChunks v3. Restore those question-chunk associations when the ID exists
    # in the current canonical corpus; do not silently drop prior gold labels.
    template_fields = list(candidates[0].keys())
    for (qid, cid), prior in old.items():
        if (qid, cid) in included_pairs:
            continue
        canonical = chunks.get(cid)
        q = qmap.get(qid, {})
        chunk = (canonical or {}).get("chunk", {})
        meta = chunk.get("metadata") or {}
        text = str(chunk.get("text") or "")
        gold_passage = str(q.get("gold_passage") or "")
        exact = bool(canonical and norm(gold_passage) and norm(gold_passage) in norm(text))
        label = ("STRICT_GOLD" if exact else prior["class"]) if canonical else "EXCLUDED_MISSING_CANONICAL_CHUNK"
        base = {field: "" for field in template_fields}
        base.update({
            "question_id": qid, "split": "development", "chunk_id": cid,
            "class": label,
            "previous_v3_suggested_label": prior["class"],
            "previous_v3_suggested_rationale": prior["rationale"],
            "source_file": canonical.get("source_file", "") if canonical else "",
            "source_document_id": meta.get("source_id", "") if meta else "",
            "source_title": meta.get("guideline_title") or meta.get("doc_name", "") if meta else "",
            "source_version": meta.get("guideline_version") or meta.get("doc_version") or meta.get("year", "") if meta else "",
            "page_start": meta.get("page_start", "") if meta else "",
            "page_end": meta.get("page_end", "") if meta else "",
            "section": meta.get("section_path", "") if meta else "",
            "support_quote": text,
            "rationale": "Restored existing GoldChunks v3 question-chunk label omitted from the 760-row candidate list.",
            "proposal_source": "existing_GoldChunks_v3_label_restored",
            "adjudication_status": "inherited_prior_label_not_new_adjudication",
            "primary_metric_eligible": "False",
        })
        output.append({
            **base,
            "class_source": "inherited_GoldChunks_v3_restored" if canonical else "legacy_chunk_id_missing_from_current_corpus",
            "class_rationale": prior["rationale"] if canonical else "Prior GoldChunks v3 chunk ID is absent from the selected current canonical corpus; cannot include as a retrieval target.",
            "full_expert_passage_match_in_current_chunk": str(exact),
            "canonical_chunk_present": str(bool(canonical)),
            "prior_v3_class": prior["class"],
            "component_adjudication": "not_performed; prior v3 classes are question-level and not a component-by-component expert consensus",
        })

    fields = list(output[0].keys())
    write_csv(OUT / "all_candidate_chunk_labels.csv", output, fields)
    gold_rows = [r for r in output if r["class"] in {"STRICT_GOLD", "ACCEPTABLE", "PARTIAL"}]
    write_csv(OUT / "gold_chunk_labels.csv", gold_rows, fields)
    by_q = defaultdict(Counter)
    for row in output:
        by_q[row["question_id"]][row["class"]] += 1
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "FTR-001–FTR-075 development only",
        "candidate_rows": len(output),
        "questions": len(by_q),
        "counts": dict(Counter(r["class"] for r in output)),
        "positive_gold_rows": len(gold_rows),
        "questions_with_any_positive_gold": sum(bool(sum(by_q[q][c] for c in ("STRICT_GOLD", "ACCEPTABLE", "PARTIAL"))) for q in by_q),
        "questions_with_strict_or_acceptable": sum(bool(by_q[q]["STRICT_GOLD"] + by_q[q]["ACCEPTABLE"]) for q in by_q),
        "full_passage_exact_rows": sum(r["full_expert_passage_match_in_current_chunk"] == "True" for r in output),
        "gold_source": str(V3.relative_to(ROOT)),
        "candidate_source": str(CANDIDATES.relative_to(ROOT)),
        "independent_expert_adjudication": False,
        "method": "Preserve existing v3 STRICT/ACCEPTABLE/PARTIAL labels; add STRICT only for current canonical chunks containing the entire expert passage after conservative normalization; exclude all remaining candidates from the positive gold set rather than forcing an unsupported class.",
        "limitations": [
            "This is a question-chunk label set, not a full 140-component gold adjudication.",
            "Prior v3 categories are inherited; this pass does not independently re-review every prior decision.",
            "EXCLUDED_FROM_GOLD means no supported positive label was available in the reviewed artifacts; it does not establish irrelevance.",
            "Do not claim all 75 questions are completely gold-mapped or use excluded candidates as verified negatives.",
        ],
        "counts_by_question": {q: dict(c) for q, c in by_q.items()},
        "sha256": {
            "candidate_csv": hashlib.sha256(CANDIDATES.read_bytes()).hexdigest(),
            "goldchunks_v3": hashlib.sha256(V3.read_bytes()).hexdigest(),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# FTR-001–FTR-075 chunk labels (v10)", "",
        "This output applies existing GoldChunks v3 STRICT/ACCEPTABLE/PARTIAL labels to the development candidate pool and adds STRICT only when the full expert passage is present in the current canonical chunk. It does not claim new expert adjudication.", "",
        f"- Candidate question-chunk rows: {len(output)}", f"- Positive gold rows: {len(gold_rows)}",
        f"- Label counts: `{json.dumps(summary['counts'], ensure_ascii=False)}`",
        f"- Questions with any positive gold chunk: {summary['questions_with_any_positive_gold']}/75",
        f"- Exact full-passage matches in current corpus: {summary['full_passage_exact_rows']}", "",
        "`EXCLUDED_FROM_GOLD` is an administrative exclusion from positive gold because the supplied prior labels and exact-passage check do not support inclusion. It does not mean the chunk is known irrelevant. The full candidate audit is in `all_candidate_chunk_labels.csv`; positive labels only are in `gold_chunk_labels.csv`.", "",
        "This is not component-level consensus: do not infer that every required answer component is covered, and do not compute final recall over all 75 from this file without component-level confirmation.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("candidate_rows", "counts", "positive_gold_rows", "questions_with_any_positive_gold", "questions_with_strict_or_acceptable", "full_passage_exact_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
