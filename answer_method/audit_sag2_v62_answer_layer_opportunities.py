"""Method routines extracted from scripts/audit_sag2_v62_answer_layer_opportunities.py."""

from __future__ import annotations

import re

import unicodedata

ABSTAIN_PATTERNS = (
    "i don't know",
    "i do not know",
    "cannot determine",
    "can't determine",
    "insufficient information",
    "not enough information",
    "no answer",
    "unknown",
)

def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", str(text)).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())

def is_abstain(answer: str) -> bool:
    normalized = normalize(answer)
    return not normalized or any(pattern in normalized for pattern in ABSTAIN_PATTERNS)
