"""Method routines extracted from scripts/run_sag2_ecav_v1.py."""

from __future__ import annotations

import re

NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "hundred", "thousand", "million",
}

MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}

def normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))

def type_compatible(question: str, answer: str) -> bool:
    q = normalize(question)
    tokens = set(normalize(answer).split())
    if not tokens:
        return False
    if q.startswith("when "):
        return bool(re.search(r"\b\d{3,4}\b", answer)) or bool(tokens & MONTHS)
    if q.startswith("how many ") or q.startswith("how much ") or q.startswith("how old "):
        return bool(re.search(r"\d", answer)) or bool(tokens & NUMBER_WORDS)
    if q.startswith("is ") or q.startswith("are ") or q.startswith("was ") or q.startswith("were "):
        return bool(tokens & {"yes", "no"}) or len(tokens) > 1
    return True
