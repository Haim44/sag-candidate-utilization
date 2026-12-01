"""Method routines extracted from scripts/sag2_ebcssr_v3_trajectory_rebuttal.py."""

from __future__ import annotations

import re

import string

from typing import Any, Mapping, Sequence

METHOD_ID = "EBC-SSR-v3b-trajectory-rebuttal"

BOUNDARY_SOURCE = "CONSENSUS_BOUNDARY"

def normalize_answer(value: object) -> str:
    lowered = str(value).lower()
    without_punctuation = "".join(
        character for character in lowered if character not in string.punctuation
    )
    without_articles = re.sub(r"\b(a|an|the)\b", " ", without_punctuation)
    return " ".join(without_articles.split())

def choose_ebcssr_v3b(
    original: str,
    trajectory_answers: Sequence[str],
    frozen_ebcssr_v2: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the frozen trajectory-rebuttal guard to EBC-SSR-v2.

    Copy-locked consensus-boundary repairs are preserved.  Every other v2
    repair is accepted only when none of the three Reader trajectories
    reproduces the Original answer.  The returned answer is therefore always
    either Original or the already-generated v2 candidate.
    """

    accepted = bool(frozen_ebcssr_v2.get("accepted"))
    candidate = str(frozen_ebcssr_v2.get("answer") or original)
    source = str(frozen_ebcssr_v2.get("source") or "ORIGINAL_SAG2")
    original_votes = sum(
        normalize_answer(answer) == normalize_answer(original)
        for answer in trajectory_answers
    )
    diagnostics = {
        "method_id": METHOD_ID,
        "frozen_v2_accepted": accepted,
        "frozen_v2_source": source,
        "original_trajectory_votes": original_votes,
        "reads_dataset_identity": False,
        "reads_gold_or_score": False,
        "generates_new_answer": False,
    }
    if not accepted:
        return {
            "accepted": False,
            "answer": original,
            "source": "ORIGINAL_SAG2",
            "reason": "frozen_ebc_v2_keep",
            "diagnostics": diagnostics,
        }
    if source != BOUNDARY_SOURCE and original_votes:
        return {
            "accepted": False,
            "answer": original,
            "source": "ORIGINAL_SAG2",
            "reason": "original_reproduced_by_trajectory",
            "diagnostics": diagnostics,
        }
    return {
        "accepted": normalize_answer(candidate) != normalize_answer(original),
        "answer": candidate,
        "source": "EBC_V3B_TRAJECTORY_REBUTTAL",
        "reason": (
            "preserved_copy_locked_consensus_boundary"
            if source == BOUNDARY_SOURCE
            else "variant_guard_pass"
        ),
        "diagnostics": diagnostics,
    }
