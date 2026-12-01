"""Method routines extracted from scripts/sag2_cta_v3.py."""

from __future__ import annotations

from collections import Counter

from typing import Any, Mapping, Sequence

from answer_method.audit_sag2_v62_answer_layer_opportunities import is_abstain

from answer_method.run_sag2_ecav_v1 import type_compatible

from answer_method.sag2_guarded_cta_v2 import question_schema

from answer_method.sag2_v64_iirc_cta_tacs import answer_supported, normalize

PROTECTED_SCHEMAS = frozenset({"binary", "date", "nationality"})

def _candidate_id(position: int) -> str:
    return f"T{position}"

def build_candidate_set(
    *,
    question: str,
    original_answer: str,
    trajectory_answers: Sequence[str],
    trajectory_contexts: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Build a no-gold shortlist from Original and three frozen trajectory answers."""

    if len(trajectory_answers) != 3 or len(trajectory_contexts) != 3:
        raise ValueError("CTA-v3 requires exactly three trajectory answers and contexts")

    schema = question_schema(question)
    counts = Counter(normalize(answer) for answer in trajectory_answers)
    candidates: list[dict[str, Any]] = [
        {
            "candidate_id": "O",
            "answer": original_answer,
            "source_trajectories": [],
            "votes": 0,
            "support_views": sum(
                bool(answer_supported(original_answer, context))
                for context in trajectory_contexts
            ),
            "is_original": True,
        }
    ]
    seen = {normalize(original_answer)}
    for position, answer in enumerate(trajectory_answers, 1):
        key = normalize(answer)
        if not key or key in seen:
            continue
        seen.add(key)
        source_trajectories = [
            index + 1
            for index, value in enumerate(trajectory_answers)
            if normalize(value) == key
        ]
        support_views = sum(
            bool(answer_supported(answer, context)) for context in trajectory_contexts
        )
        candidates.append(
            {
                "candidate_id": _candidate_id(position),
                "answer": answer,
                "source_trajectories": source_trajectories,
                "votes": counts[key],
                "support_views": support_views,
                "is_original": False,
            }
        )

    eligible: list[dict[str, Any]] = []
    for candidate in candidates[1:]:
        answer = str(candidate["answer"])
        if is_abstain(answer) or not type_compatible(question, answer):
            continue
        if int(candidate["support_views"]) < 1:
            continue
        if schema in PROTECTED_SCHEMAS and (
            int(candidate["votes"]) < 2 or int(candidate["support_views"]) < 2
        ):
            continue
        eligible.append(candidate)

    return {
        "schema": schema,
        "original_answer": original_answer,
        "original_support_views": int(candidates[0]["support_views"]),
        "candidates": candidates,
        "eligible_candidate_ids": [str(candidate["candidate_id"]) for candidate in eligible],
        "route": bool(eligible),
        "selection_uses_gold": False,
    }
