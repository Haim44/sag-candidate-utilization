"""Method routines extracted from scripts/sag2_cta_ebc_v5_calibrator.py."""

from __future__ import annotations

import math

import re

import string

import unicodedata

from collections import Counter

from typing import Any, Iterable, Mapping, Sequence

MONTH_RE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b",
    re.IGNORECASE,
)

YEAR_RE = re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2}|2100)\b")

NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")

TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)

ABSTENTION_MARKERS = (
    "information not provided",
    "not provided in the text",
    "not specified in the text",
    "cannot be determined",
    "unknown",
)

def normalize_answer(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def is_abstention(value: object) -> bool:
    folded = str(value).casefold().strip()
    return not folded or any(marker in folded for marker in ABSTENTION_MARKERS)

def answer_kind(value: object) -> str:
    text = str(value).strip()
    normalized = normalize_answer(text)
    if is_abstention(text):
        return "abstention"
    if normalized in {"yes", "no"}:
        return "binary"
    if YEAR_RE.fullmatch(text.strip()) or YEAR_RE.fullmatch(normalized):
        return "year"
    if MONTH_RE.search(text) or (YEAR_RE.search(text) and NUMBER_RE.search(text)):
        return "date"
    if NUMBER_RE.fullmatch(text.replace(",", "").strip()):
        return "number"
    tokens = TOKEN_RE.findall(text)
    if len(tokens) <= 2:
        return "short_entity"
    if len(tokens) <= 8:
        return "entity_phrase"
    return "long_text"

def question_kind(question: str, declared_schema: str = "") -> str:
    schema = str(declared_schema).strip().casefold()
    if schema in {"binary", "date", "nationality"}:
        return schema
    folded = question.casefold().strip()
    if re.match(r"^(is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b", folded):
        return "binary"
    if folded.startswith("when ") or "what year" in folded or "what date" in folded:
        return "date"
    if folded.startswith("how many ") or folded.startswith("how much "):
        return "number"
    if folded.startswith("where "):
        return "location"
    if folded.startswith("who ") or "what person" in folded:
        return "person"
    if re.search(r"\b(earlier|later|older|younger|first|last|longer|more recently)\b", folded):
        return "comparison"
    return "other"

def expected_answer_kinds(kind: str) -> set[str]:
    if kind == "binary":
        return {"binary"}
    if kind == "date":
        return {"year", "date"}
    if kind == "number":
        return {"number", "year"}
    if kind in {"location", "person", "nationality", "comparison"}:
        return {"short_entity", "entity_phrase"}
    return {"year", "date", "number", "short_entity", "entity_phrase", "long_text"}

def _event_view_stats(trajectory_event_ids: Sequence[Sequence[object]]) -> dict[str, float]:
    views = [tuple(str(value) for value in row) for row in trajectory_event_ids]
    if len(views) != 3:
        raise ValueError("exactly three trajectory event-id views are required")
    sets = [set(row) for row in views]
    pairwise: list[float] = []
    for left, right in ((0, 1), (0, 2), (1, 2)):
        union = sets[left] | sets[right]
        pairwise.append(len(sets[left] & sets[right]) / len(union) if union else 1.0)
    return {
        "event_unique_views": float(len(set(views))),
        "event_mean_view_size": sum(len(row) for row in views) / 3.0,
        "event_pairwise_jaccard": sum(pairwise) / 3.0,
        "event_union_size": float(len(set().union(*sets))),
    }

def candidate_feature_dict(
    *,
    method: str,
    question: str,
    declared_schema: str,
    original_answer: str,
    candidate_answer: str,
    trajectory_answers: Sequence[str],
    trajectory_event_ids: Sequence[Sequence[object]],
    candidate_sources: Iterable[str],
    cta_reason: str,
    ebc_v2_reason: str,
    ebc_v2_source: str,
    ebc_v3b_reason: str,
    candidate_evidence_views: int = 0,
    candidate_support_passages: int = 0,
    original_support_passages: int = 0,
) -> dict[str, Any]:
    """Build the complete label-free feature mapping used by both methods."""

    if method not in {"cta_v5", "ebc_v4c"}:
        raise ValueError("unknown calibrated method")
    if len(trajectory_answers) != 3:
        raise ValueError("exactly three trajectory answers are required")
    original_norm = normalize_answer(original_answer)
    candidate_norm = normalize_answer(candidate_answer)
    trajectory_norms = [normalize_answer(value) for value in trajectory_answers]
    if not candidate_norm or candidate_norm == original_norm:
        raise ValueError("candidate must be a nonempty non-Original existing answer")
    qkind = question_kind(question, declared_schema)
    ckind = answer_kind(candidate_answer)
    okind = answer_kind(original_answer)
    sources = set(str(value) for value in candidate_sources)
    counts = Counter(trajectory_norms)
    candidate_tokens = set(TOKEN_RE.findall(candidate_norm))
    original_tokens = set(TOKEN_RE.findall(original_norm))
    token_union = candidate_tokens | original_tokens
    features: dict[str, Any] = {
        "method": method,
        "question_kind": qkind,
        "declared_schema": str(declared_schema or "unknown").casefold(),
        "candidate_kind": ckind,
        "original_kind": okind,
        "cta_reason": str(cta_reason or "unknown"),
        "ebc_v2_reason": str(ebc_v2_reason or "unknown"),
        "ebc_v2_source": str(ebc_v2_source or "unknown"),
        "ebc_v3b_reason": str(ebc_v3b_reason or "unknown"),
        "candidate_votes": float(counts[candidate_norm]),
        "original_votes": float(counts[original_norm]),
        "distinct_trajectory_answers": float(len(set(trajectory_norms))),
        "candidate_matches_expected_kind": float(ckind in expected_answer_kinds(qkind)),
        "original_matches_expected_kind": float(okind in expected_answer_kinds(qkind)),
        "candidate_is_abstention": float(is_abstention(candidate_answer)),
        "original_is_abstention": float(is_abstention(original_answer)),
        "candidate_token_count": float(len(candidate_tokens)),
        "original_token_count": float(len(original_tokens)),
        "candidate_original_token_jaccard": (
            len(candidate_tokens & original_tokens) / len(token_union) if token_union else 1.0
        ),
        "candidate_has_year": float(bool(YEAR_RE.search(candidate_answer))),
        "original_has_year": float(bool(YEAR_RE.search(original_answer))),
        "candidate_has_number": float(bool(NUMBER_RE.search(candidate_answer))),
        "original_has_number": float(bool(NUMBER_RE.search(original_answer))),
        "source_trajectory": float("trajectory" in sources),
        "source_cta": float("cta" in sources),
        "source_ebc": float("ebc" in sources),
        "candidate_evidence_views": float(candidate_evidence_views),
        "candidate_support_passages": float(candidate_support_passages),
        "original_support_passages": float(original_support_passages),
    }
    features.update(_event_view_stats(trajectory_event_ids))
    return features

def expand_features(features: Mapping[str, Any]) -> dict[str, float]:
    """Match sklearn DictVectorizer's simple numeric/string expansion."""

    expanded: dict[str, float] = {}
    for key, value in features.items():
        if isinstance(value, str):
            expanded[f"{key}={value}"] = 1.0
        elif isinstance(value, bool):
            expanded[key] = float(value)
        elif isinstance(value, (int, float)):
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("non-finite feature")
            expanded[key] = number
        else:
            raise TypeError(f"unsupported feature type for {key}: {type(value)!r}")
    return expanded

def logistic_probability(model: Mapping[str, Any], features: Mapping[str, Any]) -> float:
    expanded = expand_features(features)
    coefficients = model.get("coefficients")
    if not isinstance(coefficients, Mapping):
        raise ValueError("model coefficients missing")
    value = float(model.get("intercept", 0.0)) + sum(
        float(coefficients.get(name, 0.0)) * number for name, number in expanded.items()
    )
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)

def score_candidate(
    *, model: Mapping[str, Any], features: Mapping[str, Any]
) -> dict[str, float]:
    gain = logistic_probability(model["gain_model"], features)
    harm = logistic_probability(model["harm_model"], features)
    return {"gain_probability": gain, "harm_probability": harm, "utility": gain - harm}

def choose_existing_candidate(
    *,
    original_answer: str,
    candidates: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any],
) -> dict[str, Any]:
    """Select at most one existing answer, otherwise fail closed to Original."""

    scored: list[tuple[float, float, float, str, Mapping[str, Any]]] = []
    for candidate in candidates:
        answer = str(candidate["answer"])
        if not answer.strip() or is_abstention(answer) or normalize_answer(answer) == normalize_answer(original_answer):
            continue
        scores = score_candidate(model=model, features=candidate["features"])
        scored.append(
            (
                scores["utility"],
                scores["gain_probability"],
                -scores["harm_probability"],
                normalize_answer(answer),
                {**candidate, **scores},
            )
        )
    if not scored:
        return {"accepted": False, "answer": original_answer, "reason": "no_existing_alternative"}
    winner = sorted(scored, key=lambda row: (-row[0], -row[1], -row[2], row[3]))[0][4]
    if (
        float(winner["gain_probability"]) < float(model["gain_threshold"])
        or float(winner["harm_probability"]) > float(model["harm_threshold"])
        or float(winner["utility"]) < float(model["utility_threshold"])
    ):
        return {
            "accepted": False,
            "answer": original_answer,
            "reason": "calibrated_safety_gate_keep",
            "gain_probability": float(winner["gain_probability"]),
            "harm_probability": float(winner["harm_probability"]),
        }
    return {
        "accepted": True,
        "answer": str(winner["answer"]),
        "reason": "calibrated_existing_answer_accept",
        "gain_probability": float(winner["gain_probability"]),
        "harm_probability": float(winner["harm_probability"]),
        "utility": float(winner["utility"]),
    }
