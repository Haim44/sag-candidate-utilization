"""Method routines extracted from scripts/sag2_ebcssr_v2_boundary.py."""

from __future__ import annotations

import re

from collections.abc import Mapping, Sequence

from typing import Any

NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "hundred",
    "thousand", "million",
}

MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}

def normalize(value: object) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(value).casefold()))

def type_compatible(question: str, answer: str) -> bool:
    question_norm = normalize(question)
    tokens = set(normalize(answer).split())
    if not tokens:
        return False
    if question_norm.startswith("when "):
        return bool(re.search(r"\b\d{3,4}\b", answer)) or bool(tokens & MONTHS)
    if question_norm.startswith(("how many ", "how much ", "how old ")):
        return bool(re.search(r"\d", answer)) or bool(tokens & NUMBER_WORDS)
    if question_norm.startswith(("is ", "are ", "was ", "were ")):
        return bool(tokens & {"yes", "no"}) or len(tokens) > 1
    return True

def support_count(answer: str, documents: Sequence[Mapping[str, Any]]) -> int:
    needle = normalize(answer)
    if not needle:
        return 0
    return sum(
        needle in normalize(f"{document.get('title', '')} {document.get('text', '')}")
        for document in documents
    )

def choose_base_ebcssr(
    question: str,
    original_answer: str,
    trajectory_answers: Sequence[str],
    trajectory_documents: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Dependency-light exact implementation of the frozen EBC-SSR-v1 rule."""
    if len(trajectory_answers) != 3 or len(trajectory_documents) != 3:
        raise ValueError("EBC-SSR requires exactly three trajectories")
    qualified: dict[str, list[dict[str, Any]]] = {}
    for index, (answer, documents) in enumerate(
        zip(trajectory_answers, trajectory_documents), 1
    ):
        candidate = str(answer).strip()
        if normalize(candidate) == normalize(original_answer) or not type_compatible(
            question, candidate
        ):
            continue
        candidate_support = support_count(candidate, documents)
        original_support = support_count(original_answer, documents)
        if candidate_support < 1 or original_support != 0:
            continue
        qualified.setdefault(normalize(candidate), []).append(
            {
                "trajectory": index,
                "answer": candidate,
                "candidate_support_passages": candidate_support,
                "original_support_passages": original_support,
            }
        )
    if len(qualified) != 1:
        return {
            "accepted": False,
            "answer": original_answer,
            "reason": "no_unique_single_trajectory_evidence_contrast",
            "qualified_candidates": qualified,
        }
    evidence = next(iter(qualified.values()))
    return {
        "accepted": True,
        "answer": str(evidence[0]["answer"]),
        "reason": "unique_single_trajectory_candidate_supported_and_original_unsupported",
        "qualified_candidates": qualified,
        "supporting_trajectories": [int(row["trajectory"]) for row in evidence],
    }

def boundary_candidate(
    question: str, answer: str, documents: Sequence[Mapping[str, Any]]
) -> tuple[str | None, str | None]:
    """Apply the previously frozen EBC-v2 copy-locked boundary templates."""
    question_folded = question.casefold()
    candidate = template = None
    if question_folded.startswith("why ") and any(
        marker in question_folded for marker in (" die", " died", " death")
    ):
        match = re.match(
            r"(?i)^(?:he|she|they)\s+died\s+(?:from|of|due to)\s+(.+?)[.!]?$",
            answer.strip(),
        )
        if match:
            candidate, template = match.group(1).strip(), "CAUSE_SUFFIX"
    if candidate is None and "date of birth" in question_folded:
        match = re.match(r"(?i)^between\s+(.+?)\s*[.!]?$", answer.strip())
        if match:
            candidate, template = match.group(1).strip(), "DATE_RANGE_PREFIX"
    location_question = (
        question_folded.startswith("where ")
        or "place of death" in question_folded
        or "place of birth" in question_folded
    )
    if candidate is None and location_question:
        match = re.match(r"(?i)^battle of\s+(.+?)\s*[.!]?$", answer.strip())
        if match:
            candidate, template = match.group(1).strip(), "EVENT_LOCATION_SUFFIX"
    if (
        candidate is None
        and location_question
        and "present-day" in answer.casefold()
        and "," in answer
    ):
        candidate, template = answer.rsplit(",", 1)[-1].strip(), "PRESENT_DAY_FINAL_LOCATION"
    if not candidate or normalize(candidate) == normalize(answer):
        return None, None
    if len(normalize(candidate).split()) > 8 or support_count(candidate, documents) < 1:
        return None, None
    return candidate, template

def consensus_boundary(
    question: str,
    trajectory_answers: Sequence[str],
    trajectory_documents: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Compile only one answer reproduced and evidence-supported in all three views."""
    if len(trajectory_answers) != 3 or len(trajectory_documents) != 3:
        raise ValueError("boundary compiler requires exactly three trajectories")
    if len({normalize(answer) for answer in trajectory_answers}) != 1:
        return {"accepted": False, "reason": "trajectory_answer_disagreement"}
    compiled = [
        boundary_candidate(question, str(answer), documents)
        for answer, documents in zip(trajectory_answers, trajectory_documents)
    ]
    candidates = {normalize(candidate) for candidate, _ in compiled if candidate}
    if len(candidates) != 1 or any(candidate is None for candidate, _ in compiled):
        return {"accepted": False, "reason": "no_three_view_supported_boundary"}
    answer = next(candidate for candidate, _ in compiled if candidate)
    templates = {template for _, template in compiled if template}
    if len(templates) != 1:
        return {"accepted": False, "reason": "boundary_template_disagreement"}
    return {
        "accepted": True,
        "answer": answer,
        "reason": "three_view_consensus_copy_locked_boundary",
        "template": next(iter(templates)),
        "supporting_trajectories": [1, 2, 3],
    }

def choose_ebcssr_v2(
    question: str,
    original_answer: str,
    trajectory_answers: Sequence[str],
    trajectory_documents: Sequence[Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    base = choose_base_ebcssr(
        question, original_answer, trajectory_answers, trajectory_documents
    )
    boundary = consensus_boundary(question, trajectory_answers, trajectory_documents)
    if boundary["accepted"]:
        return {
            **boundary,
            "source": "CONSENSUS_BOUNDARY",
            "base_accepted": bool(base["accepted"]),
            "base_answer": str(base["answer"]),
        }
    if base["accepted"]:
        return {
            **base,
            "source": "EBC_SSR_V1",
            "base_accepted": True,
            "base_answer": str(base["answer"]),
        }
    return {
        **base,
        "source": "ORIGINAL_SAG2",
        "base_accepted": False,
        "base_answer": str(base["answer"]),
    }
