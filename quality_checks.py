"""Deterministic quality checks used by Digital Product Factory.

These checks compare the finished book with its original plan and look for
generic advice, missing actionable detail, unsupported generalisations and
repeated structures. They do not use an AI model and never claim to verify a
fact against the outside world (see quality_verifier.py for that).
"""

from __future__ import annotations

import math
import re
from typing import Any


STOPWORDS = {
    # Basic function words. These must be filtered or generic sentences share
    # "keywords" with every chapter (for example "the", "and", "how", "for").
    "all", "am", "an", "and", "any", "are", "as", "at", "be", "been", "but",
    "by", "can", "did", "do", "does", "for", "get", "got", "had", "has", "he",
    "her", "him", "his", "how", "if", "in", "into", "is", "it", "its", "may",
    "me", "my", "no", "nor", "not", "of", "off", "on", "once", "or", "our",
    "out", "per", "she", "the", "too", "up", "via", "was", "we", "who", "why", "you",
    "about", "above", "after", "again", "against", "also", "always", "among",
    "another", "around", "because", "before", "being", "below", "between",
    "both", "cannot", "could", "doing", "during", "each", "either", "else",
    "even", "ever", "every", "from", "further", "have", "having", "here",
    "hers", "herself", "himself", "into", "itself", "just", "like", "make",
    "many", "might", "more", "most", "much", "must", "myself", "need",
    "needs", "never", "only", "other", "ought", "ours", "ourselves", "over",
    "same", "shall", "should", "some", "such", "than", "that", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "under", "until", "very", "want", "wants", "were",
    "what", "when", "where", "which", "while", "whom", "whose", "will",
    "with", "within", "without", "would", "your", "yours", "yourself",
    "yourselves", "reader", "readers", "book", "guide", "chapter", "using",
    "used", "use", "also", "will", "well", "often", "usually", "typically",
}

GENERIC_ADVICE_PHRASES = [
    "be confident", "stay confident", "present yourself confidently",
    "be positive", "stay positive", "think positively", "be professional",
    "act professionally", "work hard", "do your best", "keep trying",
    "never give up", "be yourself", "pay attention to detail",
    "communicate effectively", "stay focused", "be prepared", "be honest",
    "be patient", "be polite", "be organized", "be organised", "keep learning",
    "stay motivated", "believe in yourself", "dress appropriately",
    "show enthusiasm", "be flexible", "manage your time well",
    "always double-check", "follow your passion",
]

CONCRETE_VERB_RE = re.compile(
    r"\b(?:write|draft|list|open|create|build|use|prepare|gather|collect|"
    r"choose|select|compare|identify|mark|set|download|copy|fill|complete|"
    r"calculate|add|save|check|ask|send|schedule|call|visit|read|record|"
    r"highlight|name|rename|scan|upload|remove|cut|reduce|track|measure|"
    r"review|practise|practice|rehearse|rank|pick|shortlist|arrange|format|"
    r"divide|enter|note|follow|reply|attach|bookmark|subscribe|update|"
    r"verify|confirm|count|label|place|keep|allocate|block|simulate|map|"
    r"outline|start|stop|begin|finish|apply|register|log|print|sign|store|"
    r"replace|rewrite|correct|sort|group|match|practice|time|give|put|find|"
    r"look|search|explain|describe|show|tell|state|mention|include)\b",
    re.IGNORECASE,
)

# Instruction verbs that appear in almost every exercise. They are not, on
# their own, evidence that an exercise applies this chapter, so the
# exercise_not_applied check ignores them when looking for shared topic terms.
GENERIC_TASK_WORDS = {
    "write", "draft", "list", "describe", "create", "make", "use", "choose",
    "select", "check", "read", "review", "explain", "show", "tell", "state",
    "mention", "include", "look", "find", "search", "give", "put", "note",
    "name", "answer", "think", "try", "start", "complete", "prepare", "add",
    "keep", "set", "pick", "copy",
}

EXERCISE_LABEL_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:[-*+]\s*)?(?:\*\*|__)?\s*"
    r"(?:practice\s+exercise|exercise|try\s+it(?:\s+yourself)?|your\s+turn|"
    r"practice\s+task|action\s+task|activity)\s*(?:\*\*|__)?\s*(?::|$)",
    re.IGNORECASE,
)

EXAMPLE_LABEL_RE = re.compile(
    r"(?im)^\s*(?:#{1,6}\s*)?(?:[-*+]\s*)?\**\s*example\b[^\n]{0,45}?(?:\([^)]*\))?\s*:",
)

CLOSING_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*|__)?\s*(?:chapter\s+|key\s+)?"
    r"(?:takeaway|practice\s+exercise|exercise|try\s+it(?:\s+yourself)?|"
    r"your\s+turn|practice\s+task|action\s+task)\s*(?:\*\*|__)?\s*(?::|$)",
    re.IGNORECASE,
)

GENERALISATION_PATTERNS = [
    r"\b(?:most|many|the majority of)\s+(?:job[- ]portals?|portals?|websites?|"
    r"apps?|employers?|recruiters?|companies|firms|banks?|departments?|"
    r"agencies|commissions?|government agencies|public[- ]sector "
    r"(?:employers?|organi[sz]ations?|departments?)|ads?|advertisements?|"
    r"vacancies|posts?|public[- ]sector posts?)\b",
    r"\b(?:every|all|each)\s+(?:recruiting authorit(?:y|ies)|government "
    r"(?:agency|agencies|department|departments|website|websites)|"
    r"public[- ]sector|employers?|recruiters?|portals?|job[- ]portals?|"
    r"vacanc(?:y|ies)|sanctioned vacanc(?:y|ies)|advertisements?|ads?|"
    r"banks?|companies)\b",
    r"\b(?:usually|typically|generally|almost always|in most cases|often)\b"
    r"[^.\n]{0,70}\b(?:exams?|tests?|interviews?|applications?|portals?|"
    r"employers?|agencies|departments?|commissions?|banks?|fees?|rules?|"
    r"polic(?:y|ies)|required?|must|qualif(?:y|ied|ication))\b",
    r"\b(?:exams?|tests?|interviews?|applications?|portals?|employers?|"
    r"agencies|departments?|commissions?)\b[^.\n]{0,40}"
    r"\b(?:usually|typically|generally|almost always|in most cases)\b",
    r"\b(?:experts?|studies|research|surveys?|statistics)\s+"
    r"(?:show|shows|say|says|suggest|suggests|prove|proves|indicate|indicates)\b",
    r"\b(?:it is|it's)\s+(?:well[- ]known|widely known|proven|a fact that|"
    r"common knowledge)\b",
    r"\b(?:everyone|everybody|most people|nobody)\s+"
    r"(?:knows?|agrees?|says?|believes?|prefers?|wants?|should)\b",
    r"\b(?:never|always)\b[^.\n]{0,60}\b(?:employers?|recruiters?|agencies|"
    r"departments?|commissions?|portals?|government|banks?|exams?|tests?|"
    r"interviews?)\b",
    r"\b(?:automatically\s+(?:reject\w*|disqualif\w*)|"
    r"(?:reject\w*|disqualif\w*)[^.\n]{0,25}automatically)\b",
]


def _issue(
    chapter: int,
    title: str,
    severity: str,
    category: str,
    reason: str,
    suggestion: str,
    quote: str = "",
) -> dict[str, Any]:
    return {
        "chapter": chapter,
        "chapter_title": title,
        "severity": severity,
        "category": category,
        "quote": quote[:300],
        "reason": reason,
        "suggestion": suggestion,
    }


def _stem(word: str) -> str:
    word = word.lower()
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 5 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word


def keywords(text: str) -> list[str]:
    """Unique meaningful word stems, in order of appearance."""

    result: list[str] = []
    for word in re.findall(r"[A-Za-z][A-Za-z0-9'-]+", str(text).lower()):
        word = word.strip("'-")
        if len(word) < 3 or word in STOPWORDS:
            continue
        stem = _stem(word)
        if len(stem) < 3 or stem in STOPWORDS or stem in result:
            continue
        result.append(stem)
    return result


def _term_match(term: str, haystack: set[str]) -> bool:
    if term in haystack:
        return True
    # Tolerate simple suffix differences the stemmer does not cover.
    for other in haystack:
        if len(term) >= 5 and len(other) >= 5 and (term.startswith(other) or other.startswith(term)):
            return True
    return False


def _sentences(text: str) -> list[str]:
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    cleaned = re.sub(r"[*_`>]+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*(?:[-*+]|\d+[.)])\s+", "", cleaned)
    return [
        " ".join(part.split())
        for part in re.split(r"(?<=[.!?])\s+|\n+", cleaned)
        if part.strip()
    ]


def _split_closing(text: str) -> tuple[str, str]:
    """Split body from exercise/takeaway closing lines (first closing wins)."""

    lines = text.splitlines()
    for index, line in enumerate(lines):
        if CLOSING_LINE_RE.match(line):
            return "\n".join(lines[:index]).rstrip(), "\n".join(lines[index:]).strip()
    return text, ""


def extract_exercise_block(text: str) -> tuple[bool, str]:
    """Return (found, exercise_text) for a chapter's practice exercise."""

    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = EXERCISE_LABEL_RE.match(line)
        if not match:
            continue
        remainder = line[match.end():].strip(" *_:-\t")
        collected = [remainder] if remainder else []
        for following in lines[index + 1:]:
            stripped = following.strip()
            if not stripped:
                if collected:
                    break
                continue
            if CLOSING_LINE_RE.match(stripped) or re.match(r"^\s*#{1,6}\s+", stripped):
                break
            collected.append(stripped)
            if len(" ".join(collected).split()) >= 55:
                break
        exercise = " ".join(" ".join(collected).split()).strip("*_ ")
        return True, exercise
    return False, ""


def extract_example_block(text: str) -> tuple[bool, str]:
    """Return (found, example_text) for the labelled fictional example."""

    match = EXAMPLE_LABEL_RE.search(text)
    if not match:
        return False, ""
    rest = text[match.end():]
    collected = [rest.splitlines()[0]] if rest.splitlines() else []
    for line in rest.splitlines()[1:]:
        if not line.strip():
            if collected:
                break
            continue
        if CLOSING_LINE_RE.match(line) or re.match(r"^\s*#{1,6}\s+", line):
            break
        collected.append(line)
        if len(" ".join(collected).split()) >= 90:
            break
    example = " ".join(" ".join(collected).split()).strip("*_ ")
    return True, example


def _check_chapter_plan(
    plan: dict[str, Any],
    chapter_text: str,
    chapter_number: int,
    chapter_title: str,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    text_terms = set(keywords(chapter_text))
    body = _split_closing(chapter_text)[0]
    body_terms = set(keywords(body))

    # 1. Promised key points should actually be mentioned.
    missing_points: list[str] = []
    for point in plan.get("key_points", []) or []:
        point_terms = keywords(str(point))
        if len(point_terms) < 2:
            continue
        if not any(_term_match(term, text_terms) for term in point_terms):
            missing_points.append(str(point))
    if missing_points:
        issues.append(_issue(
            chapter_number, chapter_title, "MEDIUM", "missing_planned_section",
            "The original chapter plan promised these points, but the finished "
            "chapter does not cover them: " + "; ".join(missing_points[:3]) + ".",
            "Work each promised point into the existing steps or explanation "
            "within the word limit; remove filler instead of the promised point.",
            "; ".join(missing_points[:3]),
        ))

    # 2. Planned practical steps: flag only when most of the plan's actions
    # vanished, not when one supporting detail was dropped.
    steps = [str(step) for step in (plan.get("practical_steps") or []) if str(step).strip()]
    missing_steps = []
    for step in steps:
        step_terms = keywords(step)
        if len(step_terms) < 2:
            continue
        matched = sum(1 for term in step_terms if _term_match(term, text_terms))
        if matched == 0:
            missing_steps.append(step)
    if steps and len(missing_steps) >= max(2, math.ceil(len(steps) * 0.67)):
        issues.append(_issue(
            chapter_number, chapter_title, "MEDIUM", "missing_planned_section",
            "Most of the practical steps in the original chapter plan are absent "
            "from the finished chapter: " + "; ".join(missing_steps[:3]) + ".",
            "Turn the planned steps into short, concrete instructions the reader "
            "can follow.",
            "; ".join(missing_steps[:3]),
        ))

    # 3. Planned example should be reflected in the labelled example.
    planned_example = str(plan.get("example", "")).strip()
    has_example, example_text = extract_example_block(chapter_text)
    if planned_example and has_example:
        plan_terms = keywords(planned_example)
        if len(plan_terms) >= 3:
            example_terms = set(keywords(example_text))
            if not any(_term_match(term, example_terms) for term in plan_terms):
                issues.append(_issue(
                    chapter_number, chapter_title, "MEDIUM", "missing_planned_example",
                    "The labelled example does not illustrate the example promised "
                    "in the original chapter plan.",
                    "Replace or adjust the example so it demonstrates the planned "
                    "situation while keeping it clearly labelled as fictional.",
                    example_text[:180],
                ))

    # 4. Planned exercise: must exist, be a concrete task, and use the chapter.
    planned_exercise = str(plan.get("exercise", "")).strip()
    # The exercise sits in the closing block, so search the whole chapter.
    found_exercise, exercise_text = extract_exercise_block(chapter_text)
    if planned_exercise and not found_exercise:
        issues.append(_issue(
            chapter_number, chapter_title, "HIGH", "missing_planned_exercise",
            "The chapter plan promised a practical exercise, but the finished "
            "chapter has no exercise for the reader.",
            "Add a one-sentence '**Practice exercise:**' task that asks the reader "
            "to apply this chapter's steps to their own situation.",
            planned_exercise[:180],
        ))
    elif found_exercise:
        exercise_words = exercise_text.split()
        if len(exercise_words) < 6 or not CONCRETE_VERB_RE.search(exercise_text):
            issues.append(_issue(
                chapter_number, chapter_title, "MEDIUM", "weak_exercise",
                "The exercise does not give a concrete task the reader can carry out.",
                "Name a specific action and what the reader should produce (for "
                "example: list, write, compare or prepare something).",
                exercise_text[:180],
            ))
        else:
            exercise_terms = keywords(exercise_text)
            source_terms = body_terms | set(keywords(
                " ".join([
                    str(plan.get("objective", "")),
                    " ".join(map(str, plan.get("key_points", []) or [])),
                    " ".join(steps),
                    planned_exercise,
                ])
            ))
            topic_terms = [term for term in exercise_terms if term not in GENERIC_TASK_WORDS]
            matched = [term for term in topic_terms if _term_match(term, source_terms)]
            needed = 2 if len(topic_terms) >= 5 else 1
            if topic_terms and len(matched) < needed:
                issues.append(_issue(
                    chapter_number, chapter_title, "MEDIUM", "exercise_not_applied",
                    "The exercise does not clearly require the reader to use this "
                    "chapter's steps; it shares almost no task or topic with the "
                    "chapter or its plan.",
                    "Rewrite the exercise so it asks the reader to apply a specific "
                    "action taught in this chapter to their own documents or situation.",
                    exercise_text[:180],
                ))
    return issues


def check_plan_coverage(
    brief: dict[str, Any],
    chapters: list[tuple[str, str]],
    toolkit: str = "",
    requirements: str = "",
    resources: list[tuple[str, str, str]] | None = None,
    is_children: bool = False,
) -> list[dict[str, Any]]:
    """Compare finished chapters/toolkit with the plan and stated promises."""

    issues: list[dict[str, Any]] = []
    plans = brief.get("chapter_plans") or []
    if len(plans) == len(chapters):
        for index, ((title, text), plan) in enumerate(zip(chapters, plans), start=1):
            if not is_children and isinstance(plan, dict):
                issues.extend(_check_chapter_plan(plan, text, index, title))

    # Toolkit promised for every non-children product.
    if not is_children and not toolkit.strip():
        issues.append(_issue(
            0, "Practical toolkit", "HIGH", "missing_toolkit",
            "The book has no practical toolkit appendix, even though one is part "
            "of the product format.",
            "Generate the toolkit with its checklist, templates, examples and "
            "practice questions before exporting.",
        ))
    if not is_children and toolkit.strip() and not extract_toolkit_headings(toolkit):
        issues.append(_issue(
            0, "Practical toolkit", "MEDIUM", "missing_promised_section",
            "The toolkit has no clear section headings, so its resources cannot "
            "be checked against the promised toolkit.",
            "Use the required section headings and put each resource under its heading.",
        ))

    # Deliverables promised by the user or by the book's own promise.
    promise_text = " ".join([
        str(requirements or ""),
        str(brief.get("promise", "")),
        str(brief.get("subtitle", "")),
        " ".join(map(str, brief.get("promised_resources", []) or [])),
    ]).lower()
    actual = (toolkit + "\n" + "\n".join(text for _, text in chapters)).lower()
    deliverable_patterns: list[tuple[str, str, str | None]] = [
        ("a checklist", r"\bchecklists?\b", r"\bchecklist\b"),
        ("templates", r"\btemplates?\b", r"\btemplate\b"),
        ("worksheets", r"\bworksheets?\b", r"\bworksheet\b"),
        ("exercises or practice tasks", r"\bexercises?\b|\bpractice tasks?\b",
         r"practice\s+exercise|\bexercises?\b|\bworksheets?\b|practice questions?"),
        ("worked examples or case studies", r"\bworked examples?\b|\bcase stud(?:y|ies)\b",
         r"worked examples?|example \(fictional\)|\bexamples?\b"),
        ("a glossary or key terms", r"\bglossary\b|\bkey terms\b", r"key terms|\bglossary\b"),
        ("practice questions or a quiz", r"\bpractice questions?\b|\bquiz(?:zes)?\b",
         r"practice questions?|\bquiz(?:zes)?\b"),
    ]
    for label, promise_re, present_re in deliverable_patterns:
        if re.search(promise_re, promise_text) and present_re:
            if not re.search(present_re, actual):
                issues.append(_issue(
                    0, "Whole book", "MEDIUM", "missing_promised_section",
                    f"The brief or user requirements promised {label}, but the "
                    "finished book does not include it.",
                    f"Add {label} to the toolkit (or the relevant chapter), or remove "
                    "the promise from the book description.",
                    label,
                ))

    # A promised resource list must contain checked links, not model-written ones.
    if re.search(r"\b(?:resource list|verified resources|list of (?:useful )?(?:websites|links|resources|organisations|organizations))\b", promise_text):
        if not resources:
            issues.append(_issue(
                0, "Whole book", "MEDIUM", "missing_promised_section",
                "The brief promised a list of resources or verified websites, but "
                "no checked resources are attached to this product.",
                "Supply a checked resource list that fits this topic, or remove "
                "the resource-list promise from the brief.",
                "resource list",
            ))

    # Audience/problem fit: the finished text should use the brief's vocabulary.
    fit_terms = keywords(" ".join([
        str(brief.get("topic", "")),
        str(brief.get("audience", "")),
        str(brief.get("reader_problem", "")),
        str(brief.get("promise", "")),
    ]))
    fit_terms = [term for term in fit_terms if term not in {"practical", "step", "simple", "easy"}]
    if len(fit_terms) >= 4:
        actual_terms = set(keywords(actual))
        matched = sum(1 for term in fit_terms if _term_match(term, actual_terms))
        if matched / len(fit_terms) < 0.30:
            issues.append(_issue(
                0, "Whole book", "MEDIUM", "audience_mismatch",
                "The finished book shares little of the subject, audience or "
                "problem language from the original brief, so it may not solve "
                "the stated reader's problem.",
                "Rewrite the chapters and toolkit around the original reader's "
                "problem and situation described in the brief.",
            ))
    return issues


def extract_toolkit_headings(toolkit: str) -> list[str]:
    return [
        re.sub(r"^#{1,6}\s+", "", line).strip()
        for line in toolkit.splitlines()
        if re.match(r"^\s*#{1,6}\s+\S", line)
    ]


def check_content_depth(
    chapters: list[tuple[str, str]],
    is_children: bool = False,
) -> list[dict[str, Any]]:
    """Generic advice, missing actionable steps, weak examples, vague claims."""

    issues: list[dict[str, Any]] = []
    if is_children:
        return issues

    for index, (title, text) in enumerate(chapters, start=1):
        # Generic advice: hollow phrase with no concrete action in the sentence.
        generic_hits: list[str] = []
        for sentence in _sentences(text):
            lower = sentence.lower()
            matched_phrase = next(
                (phrase for phrase in GENERIC_ADVICE_PHRASES if phrase in lower),
                "",
            )
            if not matched_phrase:
                continue
            if CONCRETE_VERB_RE.search(sentence) or re.search(r"\d", sentence):
                continue
            generic_hits.append(sentence[:180])
        if generic_hits:
            issues.append(_issue(
                index, title, "MEDIUM", "generic_advice",
                "The chapter gives general encouragement without saying how to do "
                "it: " + "; ".join(f"'{hit}'" for hit in generic_hits[:3]) + ".",
                "Replace each general sentence with a specific action, script, "
                "example or criterion the reader can apply.",
                " | ".join(generic_hits[:3]),
            ))

        # Actionable steps: at least two list items with a concrete verb.
        action_items = 0
        for line in text.splitlines():
            stripped = line.strip()
            if not re.match(r"^(?:[-*+]|\d+[.)])\s+", stripped):
                continue
            item = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", stripped)
            item = re.sub(r"^\*\*[^*]{1,60}\*\*\s*[–—-]?\s*", "", item)
            if len(item.split()) >= 4 and CONCRETE_VERB_RE.search(item):
                action_items += 1
        if action_items < 2:
            issues.append(_issue(
                index, title, "MEDIUM", "missing_actionable_steps",
                f"Only {action_items} practical step(s) with a concrete action were "
                "found. The chapter explains the subject but does not show enough "
                "of how to do it.",
                "Add at least two short, concrete steps that start with an action "
                "verb and say what to do, where, or with what.",
            ))

        # Example must contain a real mini-scenario, not just a label.
        has_example, example_text = extract_example_block(text)
        if has_example:
            example_words = example_text.split()
            if len(example_words) < 12:
                issues.append(_issue(
                    index, title, "MEDIUM", "weak_example",
                    "The labelled example is too brief to show a realistic "
                    "situation or how the advice works.",
                    "Add a concrete situation (who, what they have, what they do "
                    "and the result) in two or three sentences.",
                    example_text[:180],
                ))

        # Unsupported generalisations and absolute claims.
        generalisations: list[str] = []
        for sentence in _sentences(text):
            for pattern in GENERALISATION_PATTERNS:
                match = re.search(pattern, sentence, flags=re.IGNORECASE)
                if match:
                    generalisations.append(sentence[:180])
                    break
        if generalisations:
            unique = list(dict.fromkeys(generalisations))
            issues.append(_issue(
                index, title, "MEDIUM", "unsupported_generalisation",
                "The chapter makes broad claims about what groups, portals, "
                "exams or official processes usually or always do, without a "
                "source: " + "; ".join(f"'{item}'" for item in unique[:3]) + ".",
                "Soften the statement, describe one concrete case, or cite a "
                "reliable source that was actually checked. Avoid 'most', 'every', "
                "'always' and 'automatically' unless a source confirms them.",
                " | ".join(unique[:3]),
            ))
    return issues


def _opening_content_words(text: str) -> list[str]:
    body = re.sub(r"(?m)^\s*#{1,6}\s+.*$", "", text)
    first_para = next(
        (" ".join(line.split()) for line in body.splitlines() if len(line.split()) >= 6),
        "",
    )
    return keywords(first_para)[:15]


def _first_prose_sentence(text: str) -> str:
    body = re.sub(r"(?m)^\s*#{1,6}\s+.*$", "", text)
    for line in body.splitlines():
        stripped = " ".join(line.split())
        if len(stripped.split()) >= 6:
            sentence = re.split(r"(?<=[.!?])\s+", stripped)[0]
            return sentence[:200]
    return ""


def check_structure_and_repetition(
    chapters: list[tuple[str, str]],
    is_children: bool = False,
) -> list[dict[str, Any]]:
    """Repeated openings/structures and repeated explanations across chapters."""

    issues: list[dict[str, Any]] = []
    if is_children or len(chapters) < 2:
        return issues

    openings = [_opening_content_words(text) for _, text in chapters]
    first_sentences = [_first_prose_sentence(text) for _, text in chapters]

    def add(index: int, category: str, reason: str, quote: str, severity: str = "MEDIUM") -> None:
        issues.append(_issue(
            index, chapters[index - 1][0], severity, category, reason,
            "Rewrite the opening or explanation in this chapter so it adds new "
            "value and does not repeat another chapter's structure or wording.",
            quote,
        ))

    # 1. Very similar chapter openings.
    for i in range(len(chapters)):
        for j in range(i + 1, len(chapters)):
            a, b = set(openings[i]), set(openings[j])
            if len(a) < 4 or len(b) < 4:
                continue
            similarity = len(a & b) / len(a | b)
            if similarity >= 0.45:
                add(
                    j + 1, "repetitive_chapter_structure",
                    f"The opening of chapter {j + 1} closely repeats the opening of "
                    f"chapter {i + 1} (shared vocabulary and sentence pattern). Each "
                    "chapter should start from its own distinct problem.",
                    first_sentences[j],
                )

    # 2. The same rare opening two-word phrase in three or more chapters.
    generic_bigrams = {
        ("public", "sector"), ("government", "job"), ("job", "application"),
        ("in", "this"), ("this", "chapter"), ("you", "need"), ("you", "can"),
        ("in", "order"), ("such", "as"), ("as", "well"), ("more", "than"),
    }
    bigram_chapters: dict[tuple[str, str], list[int]] = {}
    for idx, words in enumerate(openings, start=1):
        if len(words) < 2:
            continue
        seen_bigrams: set[tuple[str, str]] = set()
        for left, right in zip(words[:10], words[1:11]):
            bigram = (left, right)
            if bigram in generic_bigrams or len(left) < 4 or len(right) < 4:
                continue
            if bigram not in seen_bigrams:
                seen_bigrams.add(bigram)
                bigram_chapters.setdefault(bigram, []).append(idx)
    flagged_openings: set[int] = set()
    for bigram, indexes in bigram_chapters.items():
        if len(indexes) < 3:
            continue
        for idx in indexes[1:]:
            if idx in flagged_openings:
                continue
            flagged_openings.add(idx)
            add(
                idx, "repetitive_chapter_structure",
                "The phrase '" + " ".join(bigram) + "' opens or near-opens "
                f"{len(indexes)} chapters (chapters "
                + ", ".join(map(str, indexes))
                + "), so the chapters feel formulaic rather than distinct.",
                first_sentences[idx - 1],
            )

    # 3. Two or more shared four-word explanations across chapters.
    shingles: list[set[tuple[str, ...]]] = []
    for _, text in chapters:
        words = keywords(text)
        shingles.append({
            tuple(words[pos:pos + 4])
            for pos in range(max(0, len(words) - 3))
        })
    for i in range(len(chapters)):
        for j in range(i + 1, len(chapters)):
            shared = shingles[i] & shingles[j]
            if len(shared) >= 2:
                phrase = max((" ".join(item) for item in shared), key=lambda item: len(item))
                add(
                    j + 1, "repeated_explanation",
                    f"Chapter {j + 1} repeats {len(shared)} substantial four-word "
                    f"explanation(s) already given in chapter {i + 1}, including "
                    f"'{phrase}'.",
                    phrase,
                    severity="MEDIUM",
                )
    return issues
