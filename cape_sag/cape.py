#!/usr/bin/env python3
"""CAPE-v5 label-free runtime tail reranker.

The runtime path consumes only frozen document identities and numeric,
observable retrieval/graph features.  It never accepts gold labels, answers,
or arbitrary metadata and never creates a new document.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence


FEATURE_NAMES = (
    "rr_t1",
    "rr_t2",
    "rr_t3",
    "top5_votes",
    "top10_votes",
    "candidate_rr",
    "question_title_overlap",
    "question_doc_overlap",
    "query_entity_overlap",
    "top5_frontier_overlap",
    "entity_count",
    "max_degree_specificity",
    "mean_degree_specificity",
)
RUNTIME_CANDIDATE_FIELDS = {"document_id", "features"}


class ProbabilityModel(Protocol):
    def predict_proba(self, values: Sequence[Sequence[float]]) -> Any:
        """Return sklearn-style two-column probabilities."""


def _validate_ids(values: Sequence[object], *, minimum: int) -> tuple[str, ...]:
    result = tuple(str(value) for value in values)
    if len(result) < minimum or any(not value for value in result) or len(set(result)) != len(result):
        raise ValueError("document identities must be nonempty and unique")
    return result


def _validate_candidates(values: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    result: list[dict[str, Any]] = []
    for value in values:
        if set(value) != RUNTIME_CANDIDATE_FIELDS:
            raise ValueError("candidate fields must exactly match the CAPE-v5 runtime allowlist")
        document_id = str(value["document_id"])
        features = tuple(float(number) for number in value["features"])
        if not document_id or len(features) != len(FEATURE_NAMES):
            raise ValueError("candidate identity or feature width is invalid")
        if any(number != number or abs(number) == float("inf") for number in features):
            raise ValueError("candidate features must be finite")
        result.append({"document_id": document_id, "features": features})
    ids = [row["document_id"] for row in result]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate identities must be unique")
    return tuple(result)


def materialize_tail_reranking(
    *,
    original_top10: Sequence[object],
    runtime_candidates: Sequence[Mapping[str, Any]],
    model: ProbabilityModel,
    protect_top_n: int,
    minimum_promotion_probability: float,
    minimum_promotion_margin: float,
) -> dict[str, Any]:
    """Protect the prefix and selectively rerank only existing pool documents."""

    original = _validate_ids(original_top10, minimum=10)
    if len(original) != 10:
        raise ValueError("original_top10 must contain exactly ten documents")
    # ``0`` and ``1`` are supported for frozen, post-hoc head-protection
    # ablations.  The production CAPE-v5 selector remains configured with 2.
    # Keeping this switch in the materializer ensures that every ablation uses
    # precisely the same scoring, tie-breaking, and calibrated promotion gate.
    if protect_top_n not in {0, 1, 2, 3, 4}:
        raise ValueError("protect_top_n must be an integer from 0 through 4")
    if not 0.0 <= minimum_promotion_probability <= 1.0:
        raise ValueError("minimum_promotion_probability must be in [0, 1]")
    if not -1.0 <= minimum_promotion_margin <= 1.0:
        raise ValueError("minimum_promotion_margin must be in [-1, 1]")
    candidates = _validate_candidates(runtime_candidates)
    by_id = {row["document_id"]: row for row in candidates}
    if not set(original) <= set(by_id):
        raise ValueError("candidate pool must contain every Original Top10 document")
    raw = model.predict_proba([row["features"] for row in candidates])
    if len(raw) != len(candidates):
        raise ValueError("model prediction count mismatch")
    scores: dict[str, float] = {}
    for row, probabilities in zip(candidates, raw):
        if len(probabilities) != 2:
            raise ValueError("model must emit binary probabilities")
        score = float(probabilities[1])
        if not 0.0 <= score <= 1.0:
            raise ValueError("model probability outside [0, 1]")
        scores[row["document_id"]] = score

    protected = original[:protect_top_n]
    tail = sorted(
        (document_id for document_id in by_id if document_id not in protected),
        key=lambda document_id: (-scores[document_id], document_id),
    )
    proposed = protected + tuple(tail[: 10 - protect_top_n])
    if proposed == original:
        return {
            "action": "KEEP_ORIGINAL",
            "reason": "MODEL_ORDER_MATCHES_ORIGINAL",
            "ranking": list(original),
            "provider_calls_added": 0,
        }

    promoted = [
        document_id
        for rank, document_id in enumerate(proposed)
        if document_id not in original[: rank + 1]
    ]
    displaced = [document_id for document_id in original if document_id not in proposed]
    promoted_score = max((scores[document_id] for document_id in promoted), default=0.0)
    displaced_score = max((scores[document_id] for document_id in displaced), default=0.0)
    margin = promoted_score - displaced_score
    if promoted_score < minimum_promotion_probability or margin < minimum_promotion_margin:
        return {
            "action": "KEEP_ORIGINAL",
            "reason": "CALIBRATED_PROMOTION_GATE_KEEP",
            "ranking": list(original),
            "best_promotion_probability": promoted_score,
            "promotion_margin": margin,
            "provider_calls_added": 0,
        }
    if proposed[:protect_top_n] != protected or len(set(proposed)) != 10:
        raise AssertionError("CAPE-v5 prefix or uniqueness invariant failed")
    return {
        "action": "RERANK_EXISTING_CANDIDATE_TAIL",
        "reason": "CALIBRATED_RELEVANCE_PROMOTION",
        "ranking": list(proposed),
        "protected_top_n": protect_top_n,
        "best_promotion_probability": promoted_score,
        "promotion_margin": margin,
        "promoted_document_ids": promoted,
        "displaced_document_ids": displaced,
        "provider_calls_added": 0,
    }


__all__ = ["FEATURE_NAMES", "materialize_tail_reranking"]
