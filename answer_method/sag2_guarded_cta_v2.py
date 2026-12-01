"""Method routines extracted from scripts/sag2_guarded_cta_v2.py."""

from __future__ import annotations

import re

from answer_method.sag2_v64_iirc_cta_tacs import normalize

def question_schema(question: str) -> str:
    value = normalize(question)
    if "nationality" in value:
        return "nationality"
    patterns = (
        ("binary", r"^(is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b"),
        ("person", r"^who\b"),
        ("location", r"^where\b"),
        ("date", r"^(when|what year|which year|what date)\b"),
        ("count", r"^(how many|how much)\b"),
        ("choice", r"^which\b"),
    )
    for schema, pattern in patterns:
        if re.search(pattern, value):
            return schema
    return "other"
