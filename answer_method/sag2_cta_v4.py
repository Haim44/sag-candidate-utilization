"""Method routines extracted from scripts/sag2_cta_v4.py."""

from __future__ import annotations

import re

from typing import Any, Mapping

from answer_method.audit_sag2_v62_answer_layer_opportunities import is_abstain

PROTECTED_SCHEMAS = frozenset({"binary", "date", "nationality"})

COMPARISON_RE = re.compile(
    r"\b(?:earlier|later|first|last|older|younger|longer|more recently|less recently)\b",
    re.IGNORECASE,
)

LOCAL_ABSTENTION_MARKERS = (
    "information not provided",
    "not provided in the text",
    "not specified in the text",
)

def is_explicit_comparison(question: str) -> bool:
    folded = question.casefold()
    return " or " in folded and bool(COMPARISON_RE.search(question))

def is_original_abstention(answer: str) -> bool:
    folded = answer.casefold()
    return is_abstain(answer) or any(marker in folded for marker in LOCAL_ABSTENTION_MARKERS)

def conservative_observable_guard(
    *,
    question: str,
    schema: str,
    original_answer: str,
    candidate_answer: str,
    votes: int,
    support_views: int,
    original_support_views: int,
) -> dict[str, Any]:
    """Accept only pre-registered low-risk CTA-v3 decisions without using gold."""

    base = {"accepted": False, "answer": original_answer}
    if not candidate_answer.strip() or is_abstain(candidate_answer):
        return {**base, "reason": "candidate_abstention"}
    if schema in PROTECTED_SCHEMAS:
        return {**base, "reason": f"protected_{schema}_needs_path_proof"}
    if is_original_abstention(original_answer) and support_views >= 1:
        return {
            "accepted": True,
            "answer": candidate_answer,
            "reason": "supported_recovery_from_original_abstention",
        }
    if is_explicit_comparison(question):
        if votes == 3 and support_views == 3 and original_support_views == 3:
            return {
                "accepted": True,
                "answer": candidate_answer,
                "reason": "unanimous_full_view_comparison",
            }
        return {**base, "reason": "comparison_needs_complete_dual_operand_proof"}
    if original_support_views == 0 and support_views >= 2:
        return {
            "accepted": True,
            "answer": candidate_answer,
            "reason": "candidate_evidence_dominates_unsupported_original",
        }
    return {**base, "reason": "needs_semantic_path_proof"}

def select_unique_observable_candidate(candidate_set: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Select one unique candidate using support and vote counts only."""

    eligible_ids = set(str(value) for value in candidate_set["eligible_candidate_ids"])
    eligible = [
        candidate
        for candidate in candidate_set["candidates"]
        if str(candidate["candidate_id"]) in eligible_ids
    ]
    if not eligible:
        return None
    ranked = sorted(
        eligible,
        key=lambda row: (
            -int(row["support_views"]),
            -int(row["votes"]),
            str(row["candidate_id"]),
        ),
    )
    if len(ranked) > 1:
        first = (int(ranked[0]["support_views"]), int(ranked[0]["votes"]))
        second = (int(ranked[1]["support_views"]), int(ranked[1]["votes"]))
        if first == second:
            return None
    return ranked[0]
