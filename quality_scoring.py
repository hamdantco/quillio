"""Six separate quality scores for Digital Product Factory.

Accuracy is computed from source-backed claim verdicts (quality_verifier.py),
not from the AI editor. The other five scores are driven mainly by deterministic
rule issues. A contradicted factual claim caps the overall score and is listed
as a critical error so it cannot be hidden by strong writing scores.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any


DIMENSION_WEIGHTS: dict[str, float] = {
    "Accuracy": 0.30,
    "Practical usefulness": 0.20,
    "Content depth": 0.15,
    "Originality and repetition": 0.10,
    "Completeness": 0.15,
    "Readability": 0.10,
}

# Category -> penalty points for each dimension. A dimension's total deduction
# is capped at 55 so one repeated issue cannot drive every score to zero.
DIMENSION_PENALTIES: dict[str, dict[str, int]] = {
    "Accuracy": {
        "math_error": 30,
        "country_relevance": 10,
        "unverified_claim": 10,
        "unverified_price": 7,
        "unsupported_generalisation": 7,
        "vague_claim": 5,
    },
    "Practical usefulness": {
        "missing_planned_exercise": 16,
        "weak_exercise": 10,
        "exercise_not_applied": 10,
        "missing_practical_exercise": 16,
        "missing_actionable_steps": 12,
        "missing_practical_steps": 15,
        "generic_advice": 9,
        "missing_worked_example": 10,
        "weak_example": 8,
        "missing_planned_example": 6,
        "unprovided_resource": 6,
        "missing_promised_section": 15,
        "toolkit_missing_section": 10,
        "missing_toolkit": 25,
        "toolkit_incomplete_questions": 6,
        "toolkit_incomplete_checklist": 6,
    },
    "Content depth": {
        "chapter_too_short": 20,
        "chapter_too_long": 5,
        "missing_planned_section": 8,
        "generic_advice": 8,
        "unsupported_generalisation": 6,
        "vague_claim": 5,
        "weak_example": 8,
        "missing_actionable_steps": 10,
        "missing_practical_steps": 8,
        "missing_worked_example": 6,
    },
    "Originality and repetition": {
        "repeated_wording": 8,
        "repetitive_wording": 5,
        "repeated_explanation": 12,
        "repetitive_chapter_structure": 10,
        "chapter_off_topic": 15,
    },
    "Completeness": {
        "missing_planned_exercise": 12,
        "exercise_not_applied": 8,
        "missing_planned_section": 8,
        "missing_planned_example": 8,
        "missing_promised_section": 15,
        "missing_toolkit": 30,
        "toolkit_missing_section": 12,
        "toolkit_incomplete_questions": 6,
        "toolkit_incomplete_checklist": 6,
        "toolkit_too_short": 10,
        "missing_chapter_takeaway": 8,
        "possible_truncation": 20,
        "audience_mismatch": 10,
        "missing_worked_example": 6,
        "missing_practical_steps": 8,
    },
    "Readability": {
        "chapter_too_long": 8,
        "chapter_too_short": 5,
        "formatting_glitch": 4,
        "malformed_example_label": 5,
        "non_english_script": 25,
        "meta_language": 10,
        "unfinished_code_block": 5,
        "hard_to_read": 10,
    },
}

CRITICAL_CAP = 40
UNAVAILABLE_CAP = 60
FACTUAL_ISSUE_CATEGORIES = {"factual_contradiction", "factual_unsupported"}


def _flesch(text: str) -> float:
    plain = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    plain = re.sub(r"[*_`>#\[\]()|]", " ", plain)
    plain = re.sub(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+", "", plain)
    sentences = [
        part for part in re.split(r"(?<=[.!?])\s+|\n+", plain)
        if len(re.findall(r"[A-Za-z]+", part)) >= 3
    ]
    words = re.findall(r"[A-Za-z]+", plain)
    if not sentences or not words:
        return 0.0

    def syllables(word: str) -> int:
        word = word.lower()
        groups = re.findall(r"[aeiouy]+", word)
        count = len(groups)
        if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
            count -= 1
        return max(1, count)

    sentence_count = len(sentences)
    word_count = len(words)
    syllable_count = sum(syllables(word) for word in words)
    score = (
        206.835
        - 1.015 * (word_count / sentence_count)
        - 84.6 * (syllable_count / word_count)
    )
    return max(0.0, min(100.0, score))


def check_readability(
    chapters: list[tuple[str, str]],
    is_children: bool = False,
) -> list[dict[str, Any]]:
    """Flag chapters that are unusually hard to read for a practical guide."""

    if is_children:
        return []
    issues: list[dict[str, Any]] = []
    for index, (title, text) in enumerate(chapters, start=1):
        if len(text.split()) < 80:
            continue
        ease = _flesch(text)
        if ease < 25:
            issues.append({
                "chapter": index,
                "chapter_title": title,
                "severity": "LOW",
                "category": "hard_to_read",
                "quote": "",
                "reason": (
                    f"The chapter reads at a difficult level (Flesch reading ease "
                    f"{ease:.0f} out of 100). Long, dense sentences make the "
                    "practical steps harder to follow."
                ),
                "suggestion": (
                    "Shorten sentences, split long lists into separate bullets, "
                    "and prefer plain words."
                ),
            })
    return issues


def _claim_record_matches_issue(claim: dict[str, Any], issue: dict[str, Any]) -> bool:
    if issue.get("category") not in FACTUAL_ISSUE_CATEGORIES:
        return False
    if issue.get("source") != "fact_check":
        return False
    return (
        str(issue.get("quote", "")).strip() == str(claim.get("quote", "")).strip()
        or str(issue.get("claim", "")).strip() == str(claim.get("claim", "")).strip()
        or (
            int(issue.get("chapter", 0)) == int(claim.get("chapter", -1))
            and str(issue.get("claim", "")).strip() == str(claim.get("claim", "")).strip()
        )
    )


def compute_quality_scores(
    issues: list[dict[str, Any]],
    fact_report: dict[str, Any] | None,
    chapters: list[tuple[str, str]],
    product_type: str = "General Non-fiction",
) -> dict[str, Any]:
    """Return scores, overall, cap details, critical errors and claim records."""

    rule_issues = [
        issue for issue in issues
        if issue.get("source") != "ai" and str(issue.get("severity", "")).upper() in ("HIGH", "MEDIUM", "LOW")
    ]
    claims = list((fact_report or {}).get("claims", []) or [])
    is_children = product_type == "Children's Book"
    notes: dict[str, str] = {}

    # --- Accuracy ---------------------------------------------------------
    accuracy: int | None = None
    fact_available = bool(fact_report and fact_report.get("available"))
    if is_children:
        notes["Accuracy"] = "Not applicable: a children's storybook is not a factual guide."
    elif fact_report is None or not fact_report.get("attempted"):
        notes["Accuracy"] = "Fact-checking did not run, so accuracy was not scored."
    elif not fact_available:
        notes["Accuracy"] = (
            "Fact-checking could not retrieve or evaluate sources, so accuracy "
            "was not scored and the book cannot pass the factual gate."
        )
    elif not claims:
        accuracy = 100
        notes["Accuracy"] = "No externally verifiable factual claims were detected."
    else:
        verified = sum(1 for claim in claims if claim.get("status") == "verified")
        contradicted = sum(1 for claim in claims if claim.get("status") == "contradicted")
        unsupported = sum(1 for claim in claims if claim.get("status") == "unsupported")
        accuracy = round(100 * verified / len(claims))
        notes["Accuracy"] = (
            f"{verified} of {len(claims)} checked factual claims were supported by a "
            f"fetched source; {unsupported} unsupported; {contradicted} contradicted."
        )

    # --- Rule-issue driven dimensions ------------------------------------
    scores: dict[str, int | None] = {"Accuracy": accuracy}
    for dimension, penalties in DIMENSION_PENALTIES.items():
        if dimension == "Accuracy":
            continue
        deduction = 0
        for issue in rule_issues:
            category = str(issue.get("category", ""))
            penalty = penalties.get(category, 0)
            if not penalty:
                continue
            # The fact checker's own claim issues are already reflected in
            # Accuracy; do not punish other dimensions twice for them.
            if dimension == "Accuracy" and category in FACTUAL_ISSUE_CATEGORIES:
                continue
            deduction += penalty
        scores[dimension] = max(0, 100 - min(55, deduction))

    # --- Readability adjustment from text metrics ------------------------
    full_text = "\n".join(text for _, text in chapters)
    if not is_children and full_text.strip():
        ease = _flesch(full_text)
        adjustment = 0
        if ease < 25:
            adjustment = min(30, round((25 - ease) * 2))
        elif ease > 85:
            adjustment = 5
        scores["Readability"] = max(0, int(scores["Readability"] or 0) - adjustment)
        notes["Readability"] = (
            f"Flesch reading ease {ease:.0f}/100"
            + (" (plain English)." if ease >= 60 else " (dense; shorter sentences would help).")
        )
    else:
        notes["Readability"] = "Short story text is scored by the rule checks above."

    # --- Overall weighted score ------------------------------------------
    available = {name: value for name, value in scores.items() if value is not None}
    total_weight = sum(DIMENSION_WEIGHTS[name] for name in available)
    if total_weight:
        weighted = sum(
            value * DIMENSION_WEIGHTS[name] for name, value in available.items()
        ) / total_weight
    else:
        weighted = 0.0
    overall_before_cap = round(weighted)

    # --- Critical factual errors -----------------------------------------
    contradicted_claims = [
        claim for claim in claims if claim.get("status") == "contradicted"
    ]
    critical_errors: list[dict[str, Any]] = []
    for claim in contradicted_claims:
        critical_errors.append({
            "type": "contradicted_claim",
            "chapter": claim.get("chapter"),
            "chapter_title": claim.get("chapter_title", ""),
            "claim": claim.get("claim", ""),
            "reason": claim.get("reason", ""),
            "source_url": claim.get("source_url", ""),
            "source_title": claim.get("source_title", ""),
            "evidence_quote": claim.get("evidence_quote", ""),
        })
    # A contradiction issue that has no surviving claim record (for example
    # carried over from an older report) still counts as critical.
    for issue in rule_issues:
        if issue.get("category") != "factual_contradiction":
            continue
        if any(_claim_record_matches_issue(claim, issue) for claim in contradicted_claims):
            continue
        critical_errors.append({
            "type": "contradicted_claim",
            "chapter": issue.get("chapter"),
            "chapter_title": issue.get("chapter_title", ""),
            "claim": issue.get("claim", issue.get("quote", "")),
            "reason": issue.get("reason", ""),
            "source_url": issue.get("source_url", ""),
            "source_title": issue.get("source_title", ""),
            "evidence_quote": issue.get("evidence_quote", ""),
        })

    overall = overall_before_cap
    cap_reason = ""
    if critical_errors:
        overall = min(overall, CRITICAL_CAP)
        cap_reason = (
            f"{len(critical_errors)} contradicted factual claim(s) cap the overall "
            f"score at {CRITICAL_CAP}."
        )
    elif not is_children and fact_report is not None and not fact_available:
        overall = min(overall, UNAVAILABLE_CAP)
        cap_reason = (
            f"Fact-checking could not verify the book's claims, so the overall "
            f"score is capped at {UNAVAILABLE_CAP}."
        )

    report = {
        "scores": scores,
        "weights": DIMENSION_WEIGHTS,
        "score_notes": notes,
        "overall": int(overall),
        "overall_before_cap": int(overall_before_cap),
        "cap_applied": overall != overall_before_cap,
        "cap_reason": cap_reason,
        "critical_errors": critical_errors,
        "critical_count": len(critical_errors),
        "claims": claims,
        "fact_check": {
            "attempted": bool(fact_report and fact_report.get("attempted")),
            "available": fact_available,
            "method": (fact_report or {}).get("method", ""),
            "claim_count": len(claims),
            "verified": sum(1 for c in claims if c.get("status") == "verified"),
            "unsupported": sum(1 for c in claims if c.get("status") == "unsupported"),
            "contradicted": sum(1 for c in claims if c.get("status") == "contradicted"),
            "errors": (fact_report or {}).get("errors", []),
            "checked_at": (fact_report or {}).get("checked_at", ""),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return report


__all__ = [
    "DIMENSION_WEIGHTS",
    "check_readability",
    "compute_quality_scores",
]
