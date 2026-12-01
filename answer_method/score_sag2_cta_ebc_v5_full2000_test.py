"""Method routines extracted from scripts/score_sag2_cta_ebc_v5_full2000_test.py."""

from __future__ import annotations

from typing import Any, Mapping

from answer_method.develop_sag2_cta_ebc_v5_full2000 import EPS, normalize_answer

def joint_answer(
    original: str, cta: Mapping[str, Any], ebc: Mapping[str, Any]
) -> tuple[str, str]:
    if cta["accepted"] and ebc["accepted"]:
        if normalize_answer(cta["answer"]) == normalize_answer(ebc["answer"]):
            return str(cta["answer"]), "cta_ebc_agree"
        cta_utility = float(cta.get("utility", -1.0))
        ebc_utility = float(ebc.get("utility", -1.0))
        if abs(cta_utility - ebc_utility) <= EPS:
            return original, "utility_tie_fail_closed"
        return (
            (str(cta["answer"]), "cta_higher_utility")
            if cta_utility > ebc_utility
            else (str(ebc["answer"]), "ebc_higher_utility")
        )
    if cta["accepted"]:
        return str(cta["answer"]), "cta_only"
    if ebc["accepted"]:
        return str(ebc["answer"]), "ebc_only"
    return original, "both_keep"
