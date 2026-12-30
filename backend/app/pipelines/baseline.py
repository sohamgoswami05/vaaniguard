import re
from typing import List
from app.schemas import BaselineResult

# Standard static keyword blocklist (intentionally naive to represent legacy filters)
STATIC_KEYWORDS: List[str] = [
    "bloody",
    "mental",
    "idiot",
    "stupid",
    "pagal",
    "bakwas",
    "chapri",
    "chhapri",
    "bewakoof",
    "fattu",
    "loosu",
    "kela",
    "nautanki",
    "shut up",
    "kill",
    "hate",
]


def run_keyword_baseline(text: str) -> BaselineResult:
    lowered = text.lower()
    matched: List[str] = []

    for term in STATIC_KEYWORDS:
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, lowered):
            matched.append(term)

    flagged = len(matched) > 0
    return BaselineResult(
        flagged=flagged,
        matched_terms=matched,
        verdict="flagged" if flagged else "clean",
    )
