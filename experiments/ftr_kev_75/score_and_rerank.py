"""Validate Kev System One score answers and apply deterministic E3 reranking."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence


WEIGHTS = {"R": 0.25, "E": 0.40, "S": 0.20, "U": 0.15}


def normalize_score_answer(answer: Mapping[str, Any], expected_legend: Sequence[str]) -> dict[str, Any]:
    """Return Kev's expected level in [0, 1], retaining the raw scale and distribution.

    Kev's ``score`` is the expected ordered level index, not a probability and not
    a Jev-calibrated value. The caller must supply the five exact criteria used in
    the request so a changed server legend fails closed.
    """
    if answer.get("type") != "score":
        raise ValueError("Kev response was not a score answer.")
    raw = float(answer["score"])
    if not 0.0 <= raw <= 4.0:
        raise ValueError("Kev score is outside the expected five-level index range 0..4.")

    expected = {str(i): str(value) for i, value in enumerate(expected_legend)}
    legend = {str(k): str(v) for k, v in (answer.get("legend") or {}).items()}
    if legend != expected:
        raise ValueError("Kev response legend does not exactly match the frozen five-level rubric.")

    raw_probs = answer.get("probabilities") or {}
    probs = {str(k): float(v) for k, v in raw_probs.items()}
    if set(probs) != set(expected):
        raise ValueError("Kev probability keys do not match the frozen score levels.")
    if any(v < 0.0 or v > 1.0 for v in probs.values()):
        raise ValueError("Kev returned an invalid probability value.")
    if abs(sum(probs.values()) - 1.0) > 0.02:
        raise ValueError("Kev score probabilities do not sum to one within API rounding tolerance.")

    return {
        "raw_score": raw,
        "normalized_score": raw / 4.0,
        "probabilities": probs,
        "legend": legend,
        "confidence": answer.get("confidence"),
    }


def apply_e3_and_rerank(
    candidates: Sequence[Mapping[str, Any]],
    raw_scores_by_chunk: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Score the complete candidate pool; baseline rank is the stable tie-break."""
    if len(candidates) != 20:
        raise ValueError(f"Expected exactly 20 RRF candidates, got {len(candidates)}.")
    baseline_ids = [str(c["chunk_id"]) for c in candidates]
    if len(set(baseline_ids)) != 20:
        raise ValueError("RRF candidate IDs are not unique.")
    if set(raw_scores_by_chunk) != set(baseline_ids):
        raise ValueError("Kev and RRF candidate ID sets differ.")

    ranked: list[dict[str, Any]] = []
    for candidate in candidates:
        chunk_id = str(candidate["chunk_id"])
        dimensions = raw_scores_by_chunk[chunk_id]
        if set(dimensions) != set(WEIGHTS):
            raise ValueError(f"Missing or unexpected Kev score dimensions for {chunk_id}.")
        normalized = {dim: float(dimensions[dim]["normalized_score"]) for dim in WEIGHTS}
        e3 = sum(WEIGHTS[dim] * normalized[dim] for dim in WEIGHTS)
        row = dict(candidate)
        row["normalized_scores"] = normalized
        row["e3_score"] = round(e3, 8)
        ranked.append(row)

    ranked.sort(key=lambda row: (-row["e3_score"], int(row["baseline_rank"])))
    for rank, row in enumerate(ranked, start=1):
        row["kev_rank"] = rank

    if {row["chunk_id"] for row in ranked} != set(baseline_ids):
        raise AssertionError("Reranking changed the RRF candidate ID set.")
    if len(ranked) != 20:
        raise AssertionError("Reranking did not preserve all 20 candidates.")
    return ranked


def compute_tie_groups(rows: Sequence[Mapping[str, Any]]) -> int:
    """Count score levels shared by two or more candidates in one question."""
    values: dict[float, int] = defaultdict(int)
    for row in rows:
        values[round(float(row["e3_score"]), 8)] += 1
    return sum(count > 1 for count in values.values())
