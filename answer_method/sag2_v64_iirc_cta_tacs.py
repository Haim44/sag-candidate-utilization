"""Method routines extracted from scripts/sag2_v64_iirc_cta_tacs.py."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from answer_method.audit_sag2_v62_answer_layer_opportunities import is_abstain

def normalize(value: str) -> str:
    return " ".join(value.casefold().split())

def answer_supported(answer: str, passages: Sequence[Mapping[str, Any]]) -> bool:
    needle = normalize(answer)
    if not needle or is_abstain(answer):
        return False
    return any(needle in normalize(f"{row['title']} {row['text']}") for row in passages)
