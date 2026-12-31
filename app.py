"""Quillio (formerly Digital Product Factory).

A Streamlit app that plans, writes, quality-checks and exports complete
non-fiction e-books. It talks to the Groq API through the official groq
SDK, with the key read from a .env file. Ollama (local) and any
OpenAI-compatible API remain selectable in Settings as alternatives.
"""

from __future__ import annotations

import base64
import html
import json
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, load_dotenv
from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    GroqError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    XPreformatted,
)

from quality_checks import (
    CLOSING_LINE_RE,
    check_content_depth,
    check_plan_coverage,
    check_structure_and_repetition,
    extract_exercise_block,
)
from quality_scoring import check_readability, compute_quality_scores
from quality_verifier import FactVerifier

try:  # Used only to read metadata from PDFs saved by older versions.
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None  # type: ignore[assignment]


# =========================================================
# CONFIGURATION
# =========================================================

APP_DIR = Path(__file__).resolve().parent

# The product name shown on the website: browser tab, top bar, hero, PDF
# covers and PDF metadata. Change it here to rename the whole site.
BRAND_NAME = "Quillio"


def _truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _detect_public_mode() -> bool:
    """Whether this copy is running as a shared public website.

    Turned on by the DPF_PUBLIC_MODE environment variable (set it in the
    hosting dashboard) or the same key in Streamlit secrets. Adding
    GROQ_API_KEY to Streamlit secrets also turns it on by itself, so on
    Streamlit Community Cloud the owner only has to add the key to Secrets.
    In public mode:

    - the Groq key comes only from the server's environment configuration
      (a real GROQ_API_KEY environment variable or GROQ_API_KEY in Streamlit
      secrets). It is used on the server for every visitor, is never shown,
      logged, sent to the browser or written to disk, and visitors are never
      asked to enter a key;
    - generated books go to a private temporary folder for that session, so
      one visitor never sees another visitor's books;
    - nothing is written to the shared config.json and the local-only
      providers (Ollama, custom API) are not offered.
    """

    if _truthy(os.environ.get("DPF_PUBLIC_MODE")):
        return True
    try:
        if _truthy(st.secrets.get("DPF_PUBLIC_MODE", "")):
            return True
        # Putting a shared GROQ_API_KEY in Streamlit secrets is enough on its
        # own: the app then runs in public/shared-key mode, so every visitor
        # can generate right away with the owner's key without pasting one.
        return bool(str(st.secrets.get("GROQ_API_KEY", "") or "").strip())
    except Exception:
        return False


PUBLIC_MODE = _detect_public_mode()


def _session_products_dir() -> Path:
    """Private per-session folder used instead of products/ in public mode."""

    try:
        folder = st.session_state.get("public_products_dir")
        if folder and Path(folder).is_dir():
            return Path(folder)
        folder = tempfile.mkdtemp(prefix="dpf_books_")
        st.session_state["public_products_dir"] = folder
        return Path(folder)
    except Exception:
        return Path(tempfile.mkdtemp(prefix="dpf_books_"))


if PUBLIC_MODE:
    PRODUCTS_DIR = _session_products_dir()
else:
    PRODUCTS_DIR = APP_DIR / "products"
    PRODUCTS_DIR.mkdir(exist_ok=True)

CONFIG_PATH = APP_DIR / "config.json"

# Secrets live in the .env file next to app.py (never in config.json or in
# code). load_dotenv reads it once at startup without overriding variables
# that are already set in the real environment.
ENV_PATH = APP_DIR / ".env"
load_dotenv(ENV_PATH)

# Ways to reach an AI model. "groq" is the default and uses the cloud Groq
# API through the official groq SDK. "ollama" runs locally on this computer.
# "custom" talks to any service that speaks the OpenAI chat format.
PROVIDER_GROQ = "groq"
PROVIDER_OLLAMA = "ollama"
PROVIDER_CUSTOM = "custom"

PROVIDER_LABELS = {
    PROVIDER_GROQ: "Groq (cloud API)",
    PROVIDER_OLLAMA: "Ollama (local)",
    PROVIDER_CUSTOM: "Custom API (OpenAI-compatible)",
}

# Groq settings. The API key itself is NOT stored here: it is read from the
# GROQ_API_KEY entry in .env (see groq_api_key()).
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
GROQ_REASONING_EFFORTS = ["low", "medium", "high"]
GROQ_TIMEOUT = 300  # seconds per request
# Only these Groq models accept the reasoning_effort / reasoning_format
# options; other models would reject the request.
_GROQ_REASONING_PREFIXES = ("openai/gpt-oss",)

DEFAULT_CONFIG: dict[str, Any] = {
    "provider": PROVIDER_GROQ,
    "groq_model": GROQ_DEFAULT_MODEL,
    "groq_reasoning_effort": "low",
    "groq_json_mode": True,
    "ollama_url": "http://localhost:11434/api/generate",
    "ollama_model": "qwen3:4b-instruct",
    "api_base_url": "https://api.openai.com/v1",
    "api_model": "",
    "api_key": "",
    "api_json_mode": True,
}

# A key can come from an environment variable instead of the config file.
# (GROQ_API_KEY is read directly from .env / the environment, never here.)
ENV_OVERRIDES = {
    "provider": "DPF_PROVIDER",
    "groq_model": "DPF_GROQ_MODEL",
    "groq_reasoning_effort": "DPF_GROQ_REASONING_EFFORT",
    "ollama_url": "DPF_OLLAMA_URL",
    "ollama_model": "DPF_OLLAMA_MODEL",
    "api_base_url": "DPF_API_BASE_URL",
    "api_model": "DPF_API_MODEL",
    "api_key": "DPF_API_KEY",
}

CATEGORIES = [
    "E-book",
    "Digital Planner",
    "Workbook",
    "Spreadsheet",
    "Presentation",
]

# ---------------------------------------------------------------------------
# TOKEN BUDGETS
# ---------------------------------------------------------------------------
# These are deliberately generous. The old values (2200 for a whole book plan
# and 800 per chapter section) are the main reason generation stopped halfway.
# Each budget is the maximum number of tokens the model may produce for that
# one request. They are tuned so a full plan or section finishes naturally
# instead of being cut off mid-sentence.
BRIEF_BASE_TOKENS = 2200
BRIEF_TOKENS_PER_CHAPTER = 900
BRIEF_MAX_TOKENS = 10000
# Children's stories keep the old, longer format.
CHILDREN_STORY_TOKENS = 2200
# Other chapters are written as one short, complete chapter. A 250-300 word
# chapter needs roughly 400 tokens of visible text, but reasoning models spend
# part of the budget on hidden reasoning before writing anything, so the
# ceiling leaves room for both. Any overshoot is trimmed afterwards.
SHORT_CHAPTER_TOKENS = 2000
SHORT_CHAPTER_MAX_WORDS = 300
# What a rewrite aims for (the user's 250-300 word window) and the floor below
# which a chapter is rejected as incomplete. The small gap allows for models
# that land a few words short after two attempts.
SHORT_CHAPTER_TARGET_MIN_WORDS = 250
SHORT_CHAPTER_MIN_WORDS = 235
REVIEW_TOKENS = 2000
# The practical toolkit appendix (sample CV, cover letter, templates, practice
# questions, checklist) is longer than a chapter and gets its own budget.
TOOLKIT_TOKENS = 4200
TOOLKIT_MIN_WORDS = 500
TOOLKIT_MAX_WORDS = 1500

# --- Automatic quality pipeline --------------------------------------------
# Automatic mode picks from this bank of proven, practical, evergreen product
# ideas instead of letting a small model invent a vague topic. Each one is a
# job-to-be-done that a specific reader would pay a small price to solve, and
# each can be finished with a useful toolkit (templates, checklists, examples).
# "key" is a word used to skip ideas already covered by an earlier product.
AUTOMATIC_IDEAS: list[dict[str, str]] = [
    {
        "key": "job",
        "topic": "How a fresh graduate gets their first job: CV, cover letter and interviews",
        "audience": "Final-year university students and recent graduates in Pakistan",
        "angle": "CV, cover letter and interview preparation with ready-to-use templates",
    },
    {
        "key": "freelance",
        "topic": "How to start freelancing from Pakistan and win your first paying client",
        "audience": "Students and beginners in Pakistan who want to earn online",
        "angle": "choosing a service, building a profile, pricing, first proposals, getting paid",
    },
    {
        "key": "excel",
        "topic": "MS Excel for office jobs: the formulas and reports employers ask for",
        "audience": "New office workers and job seekers in Pakistan",
        "angle": "step-by-step formulas, formatting, simple reports and practice tasks",
    },
    {
        "key": "budget",
        "topic": "Budgeting your first salary: a practical money plan for young professionals in Pakistan",
        "audience": "Young professionals earning their first salary in Pakistan",
        "angle": "budget, emergency fund, saving habits and avoiding debt traps",
    },
    {
        "key": "government_jobs",
        "topic": "How to find and apply for government jobs in Pakistan",
        "audience": "Graduates and job seekers aiming for public-sector jobs in Pakistan",
        "angle": "where vacancies are posted, reading the ad, eligibility, application steps, test and interview preparation (refer to official websites and commissions only in general terms or as [placeholders], never by name, address or menu steps)",
    },
    {
        "key": "home_food",
        "topic": "Starting a small home food business in Pakistan: from first customer to steady orders",
        "audience": "Home cooks in Pakistan who want to sell food",
        "angle": "pricing, hygiene basics, packaging, taking orders on WhatsApp and simple marketing",
    },
    {
        "key": "email",
        "topic": "Professional email and workplace writing for your first office job",
        "audience": "New employees and interns in Pakistan",
        "angle": "email structure, tone, requests, follow-ups, meeting notes and templates",
    },
    {
        "key": "tutoring",
        "topic": "Starting a home tutoring service: finding students and teaching well",
        "audience": "University students and teachers in Pakistan who want to tutor",
        "angle": "setting fees, finding first students, lesson planning and progress updates",
    },
    {
        "key": "digital_marketing",
        "topic": "Social media marketing for small local businesses in Pakistan",
        "audience": "Small shop and business owners in Pakistan",
        "angle": "choosing a platform, content calendar, simple photos, WhatsApp updates and measuring results",
    },
    {
        "key": "renting",
        "topic": "Renting your first flat in Pakistan: a renter's practical guide",
        "audience": "Students and young professionals renting for the first time in Pakistan",
        "angle": "budget, agreement basics, advance and security, utilities, moving checklist",
    },
    {
        "key": "used_car",
        "topic": "Buying a used car in Pakistan without getting burned: a practical checklist",
        "audience": "First-time car buyers in Pakistan",
        "angle": "budgeting, shortlisting, inspection, documents, transfer and test-drive checklist",
    },
    {
        "key": "content_writing",
        "topic": "Content writing for beginners: build samples and find your first client",
        "audience": "Students and career-changers in Pakistan who want to write for a living",
        "angle": "writing samples, finding clients, pitching, pricing and simple writing templates",
    },
]

# How hard the pipeline tries before it asks a human to look. Each stage is
# cheap to retry compared with publishing a broken book.
BRIEF_ATTEMPTS = 3
CHAPTER_ATTEMPTS = 3
CHAPTER_REPAIR_ROUNDS = 2
TOOLKIT_ATTEMPTS = 3
REVIEW_ROUNDS = 2
REVIEW_ATTEMPTS = 2

# Issue categories the pipeline can fix automatically. They come from the
# app's own rule checks (never from the AI reviewer's opinions).
AUTO_FIX_CATEGORIES = {
    "meta_language",
    "non_english_script",
    "unlabelled_example",
    "incomplete_example",
    "formatting_glitch",
    "missing_worked_example",
    "missing_chapter_takeaway",
    "missing_practical_steps",
    "missing_common_mistakes",
    "missing_practical_exercise",
    "chapter_too_long",
    "chapter_too_short",
    "possible_truncation",
    "unfinished_code_block",
    "repeated_wording",
    "repetitive_wording",
    "chapter_off_topic",
    "toolkit_missing_section",
    "toolkit_too_short",
    "toolkit_incomplete_questions",
    "toolkit_incomplete_checklist",
    "real_organisation",
    "invented_service_name",
    "incomplete_letter_template",
    "malformed_example_label",
    "vague_claim",
    "unverified_website",
    # Plan-vs-output, depth, exercise and source-backed fact checks.
    "missing_planned_exercise",
    "weak_exercise",
    "exercise_not_applied",
    "missing_planned_section",
    "missing_planned_example",
    "missing_promised_section",
    "missing_toolkit",
    "missing_actionable_steps",
    "generic_advice",
    "unsupported_generalisation",
    "weak_example",
    "repeated_explanation",
    "repetitive_chapter_structure",
    "factual_contradiction",
    "factual_unsupported",
}

_TOOLKIT_ITEM_RE = re.compile(r"(?m)^\s*[-*+]\s*\[[ xX]?\]")
# The review prompt sends each chapter to the model. Very long chapters made
# that request exceed provider size limits (HTTP 413), so the text sent for
# review is capped; the rule-based checks still see the full chapter.
REVIEW_TEXT_LIMIT = 6000
REVIEW_OTHER_PREVIEW = 400
# Reasoning models (gpt-oss, deepseek-r1, qwen3 thinking) spend part of the
# budget on hidden reasoning before writing any visible answer. A 32-token
# budget can therefore return an empty reply, making a working key look broken.
CONNECTION_TEST_TOKENS = 400

# Sent with every custom-API request. Cloudflare fronts several providers and
# blocks Python's default "Python-urllib" agent (403, error 1010) before the
# API key is checked. A browser-style agent is accepted.
CUSTOM_API_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

# How many times we will ask the model to continue a section that stopped
# early before giving up. Each round gets a larger budget.
CONTINUATION_ROUNDS = 4

# Ollama's default context is often only 2048 tokens, which silently truncates
# long book plans. Give it room for the prompt plus the full output.
OLLAMA_NUM_CTX = 16384

REQUEST_TIMEOUT = 900  # seconds; local models can be slow


# --- Verified resources ----------------------------------------------------
# Websites listed in the PDF as further help. Each address was opened and
# checked before being added (last checked December 2026). Only include the
# list when the book is a Pakistan job-application guide, so a children's
# story or a budgeting book never shows job portals.
VERIFIED_RESOURCES: dict[str, list[tuple[str, str, str]]] = {
    "Pakistan": [
        (
            "National Jobs Portal",
            "https://njp.gov.pk",
            "Federal government vacancies and online applications.",
        ),
        (
            "Punjab Job Portal",
            "https://jobs.punjab.gov.pk",
            "Government jobs in Punjab with online applications.",
        ),
        (
            "Federal Public Service Commission (FPSC)",
            "https://www.fpsc.gov.pk",
            "Federal government vacancies and competitive exams.",
        ),
        (
            "Higher Education Commission (HEC)",
            "https://www.hec.gov.pk",
            "Scholarships, internships and graduate opportunities.",
        ),
        (
            "Rozee.pk",
            "https://www.rozee.pk",
            "Private-sector job listings across Pakistan.",
        ),
        (
            "Mustakbil.com",
            "https://www.mustakbil.com",
            "Job listings and CV posting for Pakistani job seekers.",
        ),
    ],
}

# A job-application book is about getting hired (CV, cover letter, interviews).
# Merely mentioning "jobs" or "job seekers" is not enough: an Excel guide for
# office jobs, or a salary-budgeting book, must not get the CV toolkit or the
# job-portal resource list.
_JOB_APPLICATION_RE = re.compile(
    r"\b(?:cv|resume|résumé|cover\s+letters?|interviews?|"
    r"job\s+(?:applications?|search|hunting)|"
    r"(?:find|finding|get|getting|land|landing|look(?:ing)?\s+for)\s+"
    r"(?:a|your|their|my)\s+(?:first\s+)?job|"
    r"first\s+job|hiring|recruit(?:er|ment|ing)?)\b",
    re.IGNORECASE,
)

CHILDREN_TOPIC_KEYWORDS = (
    "toddler", "children aged", "kids", "storybook", "picture book",
    "baby", "ages 2", "ages 3", "ages 4",
)

# Well-known real organisations. A fictional sample must not name a real
# university, bank or company: the sample's details are invented, so naming a
# real institution could read as a claim about that institution. Models fall
# back on famous names when told to write a "realistic" CV, so the rule check
# below catches them and the repair loop replaces them with [placeholders].
REAL_ORGANISATION_PATTERNS: list[tuple[str, str]] = [
    (r"\bLUMS\b|Lahore University of Management Sciences", "LUMS"),
    (r"\bNUST\b|National University of Sciences and Technology", "NUST"),
    (r"FAST[ -]?NU(?:CES)?|National University of Computer and Emerging Sciences", "FAST-NU"),
    (r"Institute of Business Administration", "IBA"),
    (r"Aga Khan University", "Aga Khan University"),
    (r"University of the Punjab|Punjab University", "University of the Punjab"),
    (r"\bUET\b|University of Engineering and Technology", "UET"),
    (r"\bCOMSATS\b", "COMSATS"),
    (r"Bahria University", "Bahria University"),
    (r"Air University", "Air University"),
    (r"Quaid-e-Azam University", "Quaid-e-Azam University"),
    (r"Habib University", "Habib University"),
    (r"\bSZABIST\b", "SZABIST"),
    (r"\bGIKI\b|Ghulam Ishaq Khan Institute", "GIKI"),
    (r"\bHBL\b|Habib Bank", "HBL / Habib Bank"),
    (r"\bUBL\b|United Bank Limited", "UBL / United Bank"),
    (r"MCB Bank|Muslim Commercial Bank", "MCB Bank"),
    (r"Meezan Bank", "Meezan Bank"),
    (r"Bank Alfalah", "Bank Alfalah"),
    (r"Faysal Bank", "Faysal Bank"),
    (r"Askari Bank", "Askari Bank"),
    (r"Bank Al Habib", "Bank Al Habib"),
    (r"Standard Chartered", "Standard Chartered"),
    (r"\bTelenor\b", "Telenor"),
    (r"\bUfone\b", "Ufone"),
    (r"\bZong\b", "Zong"),
    (r"\bPTCL\b", "PTCL"),
    (r"\bCareem\b", "Careem"),
    (r"\bDaraz\b", "Daraz"),
    (r"\bFoodpanda\b", "Foodpanda"),
    (r"\bBykea\b", "Bykea"),
    (r"\bEngro\b", "Engro"),
    (r"\bUnilever\b", "Unilever"),
    (r"Nestl[eé]", "Nestlé"),
    (r"\bPPSC\b|Punjab Public Service Commission", "PPSC"),
    (r"\bFPSC\b|Federal Public Service Commission", "FPSC"),
    (r"\bNTS\b|National Testing Service", "NTS"),
    (
        r"The News International|Dawn News|Express Tribune|Business Recorder|"
        r"Geo News|ARY News",
        "a Pakistani newspaper or news channel",
    ),
]


def _find_real_organisations(text: str) -> list[str]:
    """Return labels of well-known real organisations named in the text."""

    found: list[str] = []
    for pattern, label in REAL_ORGANISATION_PATTERNS:
        if label not in found and re.search(pattern, text, flags=re.IGNORECASE):
            found.append(label)
    return found


def _is_job_application_book(brief: dict[str, Any]) -> bool:
    """True for books about getting hired: CVs, cover letters, interviews."""

    details = " ".join(
        str(brief.get(key, ""))
        for key in ("title", "subtitle", "topic", "audience")
    )
    return bool(_JOB_APPLICATION_RE.search(details))


def _is_children_book(brief: dict[str, Any]) -> bool:
    """True for storybooks, which keep their own format and have no toolkit."""

    details = " ".join(
        str(brief.get(key, ""))
        for key in ("title", "subtitle", "topic", "audience")
    ).lower()
    return any(keyword in details for keyword in CHILDREN_TOPIC_KEYWORDS)


def _automatic_used_keys() -> list[str]:
    """Idea keys already tried from the bank in this browser session."""

    try:
        used = st.session_state.get("auto_ideas_used", [])
        return [str(key) for key in used] if isinstance(used, (list, tuple)) else []
    except Exception:
        return []


def _remember_automatic_idea(key: str) -> None:
    """Record a bank idea as tried this session so Automatic keeps rotating."""

    if not key or key == "custom_hint":
        return
    try:
        used = _automatic_used_keys()
        if key not in used:
            used.append(key)
        st.session_state["auto_ideas_used"] = used
    except Exception:
        pass


def _existing_product_stems() -> str:
    """Lower-case file names of products already made, for skipping ideas."""

    if not PRODUCTS_DIR.exists():
        return ""
    return " ".join(path.stem.lower() for path in PRODUCTS_DIR.glob("*.pdf"))


def _automatic_candidates() -> tuple[list[dict[str, str]], list[str]]:
    """Ideas from the bank that are neither published nor tried this session.

    Returns (candidates, published_keys). When the session has tried every
    remaining idea, the session's tried list is cleared so the bank rotates
    again; published ideas stay skipped unless the whole bank is published.
    """

    existing = _existing_product_stems()
    published = [idea["key"] for idea in AUTOMATIC_IDEAS if idea["key"] in existing]

    def fresh(used_keys: list[str]) -> list[dict[str, str]]:
        return [
            idea for idea in AUTOMATIC_IDEAS
            if idea["key"] not in published and idea["key"] not in used_keys
        ]

    candidates = fresh(_automatic_used_keys())
    if not candidates:
        candidates = fresh([])
        try:
            st.session_state["auto_ideas_used"] = []
        except Exception:
            pass
    if not candidates:
        # Every idea in the bank is already published: rotate through the
        # whole bank at random instead of sticking to one idea.
        candidates = list(AUTOMATIC_IDEAS)
    return candidates, published


def choose_automatic_idea(hint: str = "") -> dict[str, str]:
    """Pick a fresh product idea for Automatic mode.

    - With a hint (what the user typed in Automatic mode), the idea is built
      around that hint: the hint is returned with ``hint`` set and the AI
      plans the specific topic, audience and chapters around it.
    - Without a hint, an idea is picked at random from the curated
      AUTOMATIC_IDEAS bank among those not already published (found in the
      product folder) and not already tried in this browser session. The
      random pick means a new session never defaults to the first idea in
      the bank; when the session has tried them all, the rotation restarts.
    """

    clean_hint = " ".join(str(hint or "").split())
    if clean_hint:
        return {
            "key": "custom_hint",
            "topic": clean_hint,
            "audience": "",
            "angle": "",
            "hint": clean_hint,
        }

    candidates, _published = _automatic_candidates()
    idea = random.SystemRandom().choice(candidates)
    return dict(idea)


def _current_automatic_idea(hint: str = "") -> dict[str, str]:
    """The Automatic idea for this browser session, stable until it is used.

    A random pick would otherwise change on every rerun (so the preview could
    show one idea while a different one was written). The pick is kept in the
    browser session and replaced when the hint changes, after a creation
    attempt, after a product is added, or when the form is reset.
    """

    clean_hint = " ".join(str(hint or "").split())
    signature = f"hint:{clean_hint}" if clean_hint else f"bank:{_existing_product_stems()}"
    try:
        stash = st.session_state.get("auto_idea_current")
        if (
            isinstance(stash, dict)
            and stash.get("signature") == signature
            and isinstance(stash.get("idea"), dict)
        ):
            return dict(stash["idea"])
    except Exception:
        pass
    idea = choose_automatic_idea(clean_hint)
    try:
        st.session_state["auto_idea_current"] = {"signature": signature, "idea": idea}
    except Exception:
        pass
    return idea

# Sections every toolkit must contain, matched against its Markdown headings.
# Job-application books get the CV / cover-letter toolkit.
JOB_TOOLKIT_SECTIONS: list[tuple[str, str, str]] = [
    (
        "sample_cv",
        r"sample\s+(?:cv|resume|résumé)",
        "a complete fictional sample CV",
    ),
    (
        "sample_cover_letter",
        r"sample\s+cover\s+letter",
        "a complete fictional sample cover letter",
    ),
    (
        "templates",
        r"template",
        "reusable fill-in templates",
    ),
    (
        "practice_questions",
        r"question",
        "interview practice questions with short model answers",
    ),
    (
        "checklist",
        r"checklist",
        "a final application checklist",
    ),
]

# Every other non-children book gets a practical toolkit shaped around its own
# topic: actions, templates, worked examples, self-test questions and key terms.
GENERIC_TOOLKIT_SECTIONS: list[tuple[str, str, str]] = [
    (
        "checklist",
        r"checklist",
        "a quick-start checklist",
    ),
    (
        "templates",
        r"template|worksheet",
        "reusable fill-in templates or worksheets",
    ),
    (
        "worked_examples",
        r"\bexample",
        "fictional worked examples",
    ),
    (
        "practice_questions",
        r"question",
        "practice questions with model answers",
    ),
    (
        "key_terms",
        r"key terms|glossary",
        "a short list of key terms",
    ),
]

TOOLKIT_PLANS: dict[str, dict[str, Any]] = {
    "job": {
        "sections": JOB_TOOLKIT_SECTIONS,
        "title": "Your Job-Application Toolkit",
        "questions": 12,
        "checklist": 10,
    },
    "generic": {
        "sections": GENERIC_TOOLKIT_SECTIONS,
        "title": "Practical Toolkit",
        "questions": 10,
        "checklist": 10,
    },
}


def _toolkit_plan(brief: dict[str, Any] | None) -> dict[str, Any]:
    if brief is not None and not _is_job_application_book(brief):
        return TOOLKIT_PLANS["generic"]
    return TOOLKIT_PLANS["job"]


# --- Generation result tracking -------------------------------------------
# ask_ai records whether the last reply was cut off by the token limit, so the
# caller can ask for a continuation instead of guessing from punctuation.
LAST_GENERATION: dict[str, Any] = {"truncated": False, "hit_limit": False}

try:
    st.set_page_config(
        page_title=BRAND_NAME,
        page_icon="📚",
        layout="wide",
        # The navigation lives in a top bar (see show_top_nav), so the
        # sidebar is kept closed.
        initial_sidebar_state="collapsed",
    )
except Exception:
    # Allows the module to be imported in tests outside a Streamlit run.
    pass


# =========================================================
# STYLING
# =========================================================

def inject_css() -> None:
    """Apply the app's visual theme: a clean, Google-style black and white.

    Every element keeps readable dark text on a white or light-grey surface.
    Streamlit's own widget colours come from .streamlit/config.toml; this
    stylesheet adds typography, spacing, pill buttons, cards and responsive
    tweaks. It never hides text inside widgets.
    """

    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Roboto:wght@400;500;700&display=swap');

:root {
    --dpf-ink: #202124;
    --dpf-ink-2: #3C4043;
    --dpf-muted: #5F6368;
    --dpf-line: #DADCE0;
    --dpf-line-soft: #E8EAED;
    --dpf-surface: #FFFFFF;
    --dpf-surface-2: #F8F9FA;
    --dpf-hover: #F1F3F4;
    --dpf-active: #E8EAED;
    --dpf-accent: #2563EB;
    --dpf-accent-strong: #1D4ED8;
    --dpf-accent-soft: #EEF4FF;
    --dpf-accent-line: #BFD3FF;
    --dpf-shadow: 0 1px 2px rgba(60, 64, 67, 0.08), 0 1px 3px 1px rgba(60, 64, 67, 0.06);
    --dpf-shadow-hover: 0 1px 3px rgba(60, 64, 67, 0.12), 0 4px 8px 3px rgba(60, 64, 67, 0.08);
    --dpf-font: 'Inter', 'Roboto', 'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif;
}

/* ---------- Typography ---------- */
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] *,
[data-testid="stSidebar"] *,
button, input, textarea, select {
    font-family: var(--dpf-font) !important;
}
code, pre, kbd, samp,
[data-testid="stCode"] * {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, 'Liberation Mono', monospace !important;
}
/* Streamlit draws its own icons (expander arrows, select arrows, alert
   icons...) as ligature text in the bundled "Material Symbols Rounded" font.
   The rule above puts Inter on every element, which turned those icons into
   overlapping words like "keyboard_arrow_down". Give icon spans their font
   back so the glyphs render as icons. */
[data-testid="stIconMaterial"],
span[data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal !important;
    font-style: normal !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap !important;
    font-feature-settings: 'liga' !important;
    -webkit-font-feature-settings: 'liga' !important;
    direction: ltr !important;
}

[data-testid="stAppViewContainer"] {
    background: var(--dpf-surface);
    color: var(--dpf-ink);
}
[data-testid="stHeader"] {
    background: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(8px);
}
[data-testid="stMainBlockContainer"],
.block-container {
    padding-top: 2.4rem !important;
    padding-bottom: 4rem !important;
    max-width: 1180px;
}

/* ---------- Hero: soft blue-tinted light surface ---------- */
.dpf-hero {
    background: linear-gradient(135deg, #F3F7FF 0%, #FFFFFF 55%, #F5F2FF 100%);
    border: 1px solid #DCE6FB;
    border-radius: 24px;
    padding: 40px 42px 36px;
    color: var(--dpf-ink);
    margin-bottom: 24px;
}
.dpf-badge {
    display: inline-block;
    font-size: 11.5px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    font-weight: 600;
    color: var(--dpf-accent);
    background: var(--dpf-surface);
    border: 1px solid var(--dpf-accent-line);
    padding: 6px 13px;
    border-radius: 999px;
    margin-bottom: 16px;
}
.dpf-hero h1 {
    font-size: 40px;
    line-height: 1.15;
    margin: 0 0 10px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--dpf-ink);
}
.dpf-hero p {
    font-size: 16px;
    line-height: 1.6;
    max-width: 700px;
    margin: 0;
    color: var(--dpf-muted);
}

/* ---------- Feature cards ---------- */
.dpf-card {
    background: var(--dpf-surface);
    border: 1px solid var(--dpf-line);
    border-radius: 16px;
    padding: 22px 22px 20px;
    height: 100%;
    box-shadow: var(--dpf-shadow);
    transition: box-shadow 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
}
.dpf-card:hover {
    box-shadow: var(--dpf-shadow-hover);
    border-color: #C6C9CE;
    transform: translateY(-2px);
}
.dpf-card .dpf-icon-tile {
    width: 42px;
    height: 42px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: var(--dpf-hover);
    border: 1px solid var(--dpf-line-soft);
    margin-bottom: 14px;
}
.dpf-card .dpf-icon-tile svg { width: 21px; height: 21px; }
.dpf-card h3 { font-size: 16px; margin: 0 0 6px; color: var(--dpf-ink); font-weight: 600; letter-spacing: -0.01em; }
.dpf-card p { font-size: 14px; line-height: 1.55; color: var(--dpf-muted); margin: 0; }

/* ---------- Stats row ---------- */
.dpf-stats { display: flex; gap: 12px; flex-wrap: wrap; margin: 22px 0 28px; }
.dpf-stat {
    flex: 1 1 160px;
    background: var(--dpf-surface);
    border: 1px solid var(--dpf-line);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: var(--dpf-shadow);
    transition: box-shadow 0.2s ease, border-color 0.2s ease;
}
.dpf-stat:hover { box-shadow: var(--dpf-shadow-hover); border-color: #C6C9CE; }
.dpf-stat-value {
    display: block;
    font-size: 24px;
    font-weight: 700;
    color: var(--dpf-ink);
    letter-spacing: -0.02em;
}
.dpf-stat-value.small { font-size: 14.5px; line-height: 1.35; padding-top: 6px; font-weight: 600; }
.dpf-stat-label {
    display: block;
    font-size: 11.5px;
    color: var(--dpf-muted);
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    font-weight: 600;
}

/* ---------- Section headings ---------- */
.dpf-section-title {
    font-size: 21px;
    font-weight: 700;
    color: var(--dpf-ink);
    margin: 10px 0 4px;
    letter-spacing: -0.015em;
}
.dpf-section-sub { color: var(--dpf-muted); font-size: 14.5px; margin-bottom: 16px; }
.dpf-chip {
    display: inline-block;
    background: var(--dpf-hover);
    color: var(--dpf-ink-2);
    border: 1px solid var(--dpf-line-soft);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
    margin: 0 6px 6px 0;
}

/* ---------- Option pills for radios inside pages ---------- */
/* Streamlit 1.67 radio markup (the top-nav pills use the same markup and are
   restyled separately under .st-key-top_nav below):
   [role="radiogroup"] > div[data-selected] > label[data-testid="stRadioOption"]
     > div > div:first-child (outer circle) > div (inner dot)
     > div[data-testid="stMarkdownContainer"] > p (label text)
   Colours are set explicitly so the page looks the same whatever theme the
   host applies (Streamlit Cloud's fallback theme is red / dark in dark mode). */
[data-testid="stMain"] [data-testid="stRadioGroup"] {
    gap: 6px;
}
[data-testid="stMain"] [data-testid="stRadioOption"] {
    margin: 0;
    padding: 7px 14px;
    border-radius: 999px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--dpf-ink) !important;
    transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stMain"] [data-testid="stRadioOption"]:hover {
    background: var(--dpf-hover) !important;
}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"],
[data-testid="stMain"] [data-testid="stRadioOption"]:has(input:checked) {
    background: var(--dpf-accent-soft) !important;
    border-color: var(--dpf-accent-line) !important;
}
[data-testid="stMain"] [data-testid="stRadioOption"] p {
    color: var(--dpf-ink) !important;
    font-weight: 500;
}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stMain"] [data-testid="stRadioOption"]:has(input:checked) p {
    color: var(--dpf-accent-strong) !important;
    font-weight: 700;
}
/* The radio circle: white with a dark ring when unselected, and an accent
   ring with an accent dot when selected. The top-nav hides this circle. */
[data-testid="stMain"] [data-testid="stRadioOption"] > div > div:first-child {
    width: 18px !important;
    height: 18px !important;
    border-radius: 50% !important;
    border: 2px solid #4B5563 !important;
    background: #FFFFFF !important;
    box-sizing: border-box !important;
    flex: none;
}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child,
[data-testid="stMain"] [data-testid="stRadioOption"]:has(input:checked) > div > div:first-child {
    border-color: var(--dpf-accent-strong) !important;
    background: #FFFFFF !important;
}
[data-testid="stMain"] [data-testid="stRadioOption"] > div > div:first-child > div {
    width: 8px !important;
    height: 8px !important;
    border-radius: 50% !important;
    background: transparent !important;
}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div,
[data-testid="stMain"] [data-testid="stRadioOption"]:has(input:checked) > div > div:first-child > div {
    background: var(--dpf-accent-strong) !important;
}

/* ---------- Top bar: brand, AI engine pill and the main menu ---------- */
.dpf-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px 20px;
    flex-wrap: wrap;
    margin: 0 0 4px;
}
.dpf-top-brand-name {
    font-size: 22px;
    font-weight: 700;
    color: var(--dpf-ink);
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.dpf-top-brand-sub {
    font-size: 13px;
    color: var(--dpf-muted);
    margin-top: 2px;
}
.dpf-top-engine {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    max-width: 100%;
    background: var(--dpf-surface);
    border: 1px solid var(--dpf-line);
    border-radius: 999px;
    padding: 8px 15px;
    font-size: 13px;
    color: var(--dpf-muted);
    box-shadow: var(--dpf-shadow);
}
.dpf-top-engine strong { color: var(--dpf-ink); font-weight: 600; }
.dpf-top-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--dpf-ink);
    flex: none;
}

/* The main menu: a horizontal radio row styled as large pill tabs.
   st.container(key="top_nav") adds the class st-key-top_nav to the block.
   In this Streamlit version every option is
   [role="radiogroup"] > div > label[data-testid="stRadioOption"]
   and the label holds a wrapper div with the round dot first and the text
   second. */
.st-key-top_nav {
    margin-top: 14px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--dpf-line-soft);
}
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadio"] { margin: 0; }
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadio"] [role="radiogroup"] {
    gap: 10px;
    flex-wrap: wrap;
    width: auto;
}
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"] {
    margin: 0;
    padding: 13px 30px;
    border-radius: 999px;
    border: 1px solid var(--dpf-line) !important;
    background: var(--dpf-surface) !important;
    box-shadow: var(--dpf-shadow);
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"]:hover {
    background: var(--dpf-hover) !important;
    border-color: #C6C9CE !important;
}
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"]:has(input:checked),
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"][data-selected="true"] {
    background: var(--dpf-ink) !important;
    border-color: var(--dpf-ink) !important;
    box-shadow: var(--dpf-shadow-hover);
}
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"] p {
    font-size: 18px;
    font-weight: 600;
    line-height: 1.2;
    color: var(--dpf-ink) !important;
    white-space: nowrap;
}
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"]:has(input:checked) p,
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"][data-selected="true"] p {
    color: #FFFFFF !important;
}
/* The dark pill already marks the active page, so hide the round radio dot
   (the first of the two children inside the label's wrapper div). */
[data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"] > div > div:first-child {
    display: none;
}

@media (max-width: 640px) {
    .dpf-top-brand-name { font-size: 19px; }
    [data-testid="stMain"] .st-key-top_nav [data-testid="stRadio"] [role="radiogroup"] { gap: 8px; }
    [data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"] {
        padding: 11px 18px;
    }
    [data-testid="stMain"] .st-key-top_nav [data-testid="stRadioOption"] p {
        font-size: 16px;
    }
}

/* ---------- Buttons: rounded pills ---------- */
div.stButton > button,
div.stFormSubmitButton > button,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button,
button[kind="primary"],
button[kind="primaryFormSubmit"],
button[kind="secondary"] {
    border-radius: 999px;
    min-height: 2.5rem;
    font-weight: 600;
    font-size: 14.5px;
    padding: 0.6rem 1.15rem;
    transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}
div.stButton > button[kind="primary"],
div.stFormSubmitButton > button,
button[kind="primary"],
button[kind="primaryFormSubmit"],
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--dpf-ink);
    border: 1px solid var(--dpf-ink);
    color: #FFFFFF;
    box-shadow: var(--dpf-shadow);
}
div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button:hover,
button[kind="primary"]:hover,
button[kind="primaryFormSubmit"]:hover,
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover {
    background: var(--dpf-ink-2);
    border-color: var(--dpf-ink-2);
    color: #FFFFFF;
    box-shadow: var(--dpf-shadow-hover);
}
button[kind="secondary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button[kind="secondary"] {
    background: var(--dpf-surface);
    border: 1px solid var(--dpf-line);
    color: var(--dpf-ink);
}
button[kind="secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stDownloadButton"] button[kind="secondary"]:hover {
    background: var(--dpf-hover);
    border-color: #C6C9CE;
    color: var(--dpf-ink);
}
button:focus-visible,
a:focus-visible {
    outline: 2px solid var(--dpf-ink) !important;
    outline-offset: 2px;
}

/* ---------- Forms, inputs and containers ---------- */
[data-testid="stMain"] h1 {
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--dpf-ink);
}
[data-testid="stForm"] {
    border: 1px solid var(--dpf-line);
    border-radius: 18px;
    background: var(--dpf-surface);
    padding: 1.35rem 1.35rem 1.15rem;
    box-shadow: var(--dpf-shadow);
}
/* Bordered st.container blocks carry a st-key-<key> class on the block
   itself in this Streamlit version. */
[data-testid="stMain"] .st-key-create_form_card,
[data-testid="stMain"] .st-key-preview_card,
[data-testid="stMain"] [class*="st-key-lib_card_"] {
    border-color: var(--dpf-line);
    background: var(--dpf-surface);
    border-radius: 16px;
    box-shadow: var(--dpf-shadow);
}
[data-testid="stMain"] [data-testid="stTextInput"] input,
[data-testid="stMain"] [data-testid="stTextArea"] textarea,
[data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="textarea"],
[data-testid="stMain"] [data-baseweb="select"] > div {
    border-radius: 10px;
    background: var(--dpf-surface);
    color: var(--dpf-ink);
}
[data-testid="stMain"] [data-testid="stTextInput"] input:focus,
[data-testid="stMain"] [data-testid="stTextArea"] textarea:focus {
    border-color: var(--dpf-ink);
    box-shadow: 0 0 0 1px var(--dpf-ink);
}
[data-testid="stMain"] label[data-testid="stWidgetLabel"] p {
    font-weight: 500;
    color: var(--dpf-ink-2);
}

/* ---------- Form controls: explicit light-theme colours ---------- */
/* Streamlit Cloud's fallback theme turns fields dark (or red) when a
   visitor's system is in dark mode and the repo does not ship a theme
   config. These rules pin every Creation-mode / Settings control to the
   app's own palette so the page always matches its white surface. */
[data-testid="stMain"] [data-testid="stTextInputRootElement"],
[data-testid="stMain"] [data-testid="stTextAreaRootElement"] {
    background-color: var(--dpf-surface) !important;
    border: 1px solid var(--dpf-line) !important;
    border-radius: 10px !important;
    color: var(--dpf-ink) !important;
}
[data-testid="stMain"] [data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stMain"] [data-testid="stTextAreaRootElement"]:focus-within {
    border-color: var(--dpf-ink) !important;
    box-shadow: 0 0 0 1px var(--dpf-ink) !important;
}
[data-testid="stMain"] [data-testid="stTextInputField"],
[data-testid="stMain"] [data-testid="stTextArea"] textarea {
    background-color: var(--dpf-surface) !important;
    color: var(--dpf-ink) !important;
    -webkit-text-fill-color: var(--dpf-ink) !important;
    caret-color: var(--dpf-ink) !important;
}
[data-testid="stMain"] [data-testid="stTextInputField"]::placeholder,
[data-testid="stMain"] [data-testid="stTextArea"] textarea::placeholder {
    color: var(--dpf-muted) !important;
    -webkit-text-fill-color: var(--dpf-muted) !important;
    opacity: 1 !important;
}
/* Selectbox (react-aria combobox) and its dropdown list. */
[data-testid="stMain"] [data-testid="stSelectbox"] [role="group"] {
    background-color: var(--dpf-surface) !important;
    border: 1px solid var(--dpf-line) !important;
    border-radius: 10px !important;
    color: var(--dpf-ink) !important;
}
[data-testid="stMain"] [data-testid="stSelectbox"] [role="group"]:focus-within {
    border-color: var(--dpf-ink) !important;
    box-shadow: 0 0 0 1px var(--dpf-ink) !important;
}
[data-testid="stMain"] [data-testid="stSelectbox"] input[role="combobox"] {
    color: var(--dpf-ink) !important;
    -webkit-text-fill-color: var(--dpf-ink) !important;
    caret-color: var(--dpf-ink) !important;
    background-color: transparent !important;
}
[data-testid="stMain"] [data-testid="stSelectbox"] [role="group"] button svg {
    fill: var(--dpf-muted) !important;
    color: var(--dpf-muted) !important;
}
[data-testid="stSelectboxVirtualDropdown"] {
    background-color: var(--dpf-surface) !important;
    color: var(--dpf-ink) !important;
    border: 1px solid var(--dpf-line) !important;
    border-radius: 12px !important;
    box-shadow: 0 8px 24px rgba(60, 64, 67, 0.16) !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="listbox"] {
    background-color: transparent !important;
    color: var(--dpf-ink) !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] {
    color: var(--dpf-ink) !important;
    background-color: transparent !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered],
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover {
    background-color: var(--dpf-hover) !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] {
    background-color: var(--dpf-accent-soft) !important;
    color: var(--dpf-accent-strong) !important;
    font-weight: 600;
}
/* Slider: neutral grey track, dark thumb, dark labels. */
[data-testid="stMain"] [data-testid="stSlider"] [role="group"] > div > div:first-child {
    background-image: none !important;
    background-color: #DDE1E6 !important;
    border-radius: 999px !important;
}
[data-testid="stMain"] [data-testid="stSlider"] [role="group"] > div > div:nth-child(2) {
    background-color: var(--dpf-ink) !important;
    border-color: var(--dpf-ink) !important;
}
[data-testid="stMain"] [data-testid="stSlider"] [data-testid="stSliderThumbValue"] p {
    color: var(--dpf-ink) !important;
    font-weight: 700;
}
[data-testid="stMain"] [data-testid="stSlider"] [data-testid="stSliderTickBar"] p {
    color: var(--dpf-muted) !important;
}
/* Checkbox: label text and box use the app palette, not the host theme. */
[data-testid="stMain"] [data-testid="stCheckbox"] p {
    color: var(--dpf-ink) !important;
}
[data-testid="stMain"] [data-testid="stCheckbox"] label > div:first-of-type {
    background-color: var(--dpf-surface) !important;
    border: 1px solid #9AA0A6 !important;
    color: #FFFFFF !important;
}
[data-testid="stMain"] [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type {
    background-color: var(--dpf-ink) !important;
    border-color: var(--dpf-ink) !important;
    color: #FFFFFF !important;
}
[data-testid="stMain"] [data-testid="stCheckbox"] label > div:first-of-type svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    stroke: #FFFFFF !important;
}
[data-testid="stMain"] [data-testid="stCaptionContainer"],
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
    color: var(--dpf-muted);
}
[data-testid="stMetric"] {
    background: var(--dpf-surface);
    border: 1px solid var(--dpf-line);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: var(--dpf-shadow);
}
[data-testid="stMetricValue"] { color: var(--dpf-ink); font-weight: 700; }
[data-testid="stExpander"] {
    border-radius: 14px;
    border-color: var(--dpf-line);
}
[data-testid="stExpander"] summary {
    font-weight: 600;
    color: var(--dpf-ink);
}
/* Alert boxes: darker text so warnings and errors stay easy to read. */
[data-testid="stAlert"] p,
[data-testid="stAlert"] li {
    font-weight: 500;
}
[data-testid="stAlertContentError"] p,
[data-testid="stAlertContentError"] li {
    color: #7F1D1D !important;
}
[data-testid="stAlertContentWarning"] p,
[data-testid="stAlertContentWarning"] li {
    color: #6B3A06 !important;
}
[data-testid="stAlertContentInfo"] p,
[data-testid="stAlertContentInfo"] li {
    color: #17357F !important;
}
[data-testid="stAlertContentSuccess"] p,
[data-testid="stAlertContentSuccess"] li {
    color: #14532D !important;
}

/* ---------- Quality control report: issue headings ---------- */
.dpf-issue-head {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin: 6px 0 12px;
    padding: 12px 16px;
    border-radius: 12px;
    border: 1px solid var(--dpf-line);
    border-left-width: 5px;
    background: var(--dpf-surface-2);
    color: var(--dpf-ink);
    font-size: 17px;
    font-weight: 700;
    line-height: 1.3;
    letter-spacing: -0.01em;
}
.dpf-issue-tag {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 800;
    letter-spacing: 0.09em;
    color: #FFFFFF;
    background: var(--dpf-ink);
}
.dpf-issue-high {
    background: #FDECEC;
    border-color: #F1B7B7;
    border-left-color: #991B1B;
    color: #7F1D1D;
}
.dpf-issue-high .dpf-issue-tag { background: #991B1B; }
.dpf-issue-medium {
    background: #FDF3DC;
    border-color: #EFD08E;
    border-left-color: #92400E;
    color: #6B3A06;
}
.dpf-issue-medium .dpf-issue-tag { background: #92400E; }
.dpf-issue-low {
    background: #E8F1FE;
    border-color: #B5CFF7;
    border-left-color: #1D4ED8;
    color: #17357F;
}
.dpf-issue-low .dpf-issue-tag { background: #1D4ED8; }

/* ---------- Digital library (storefront) ---------- */
.dpf-lib-head {
    padding: 6px 0 20px;
    border-bottom: 1px solid var(--dpf-line-soft);
    margin-bottom: 20px;
}
.dpf-lib-eyebrow {
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--dpf-muted);
}
.dpf-lib-title {
    font-size: 38px;
    line-height: 1.1;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--dpf-ink);
    margin: 8px 0 10px;
}
.dpf-lib-sub {
    font-size: 15.5px;
    line-height: 1.55;
    color: var(--dpf-muted);
    max-width: 640px;
    margin: 0;
}
.dpf-lib-count {
    font-size: 13.5px;
    color: var(--dpf-muted);
    margin: 4px 0 16px;
}
.dpf-lib-count b { color: var(--dpf-ink); font-weight: 600; }

/* Cover previews: typographic black book covers drawn in CSS. */
.dpf-cover {
    aspect-ratio: 4 / 5;
    border-radius: 14px;
    padding: 16px 16px 14px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    background: linear-gradient(160deg, #0B0B0B 0%, #1C1C1C 62%, #2E2E2E 100%);
    color: #FFFFFF;
    overflow: hidden;
    position: relative;
    margin-bottom: 16px;
    box-shadow: 0 10px 24px -16px rgba(0, 0, 0, 0.65);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.dpf-cover::after {
    content: "";
    position: absolute;
    left: 16px;
    right: 16px;
    bottom: 48px;
    height: 1px;
    background: rgba(255, 255, 255, 0.22);
}
.dpf-cover:hover {
    transform: translateY(-3px);
    box-shadow: 0 16px 30px -16px rgba(0, 0, 0, 0.7);
}
.dpf-cover-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}
.dpf-cover-tag {
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #D9D9D9;
    border: 1px solid rgba(255, 255, 255, 0.28);
    padding: 3px 8px;
    border-radius: 999px;
    white-space: nowrap;
}
.dpf-cover-title {
    font-size: 21px;
    line-height: 1.2;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin: 12px 0;
    padding-bottom: 44px;
    display: -webkit-box;
    -webkit-line-clamp: 5;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.dpf-cover-foot {
    position: absolute;
    left: 16px;
    right: 16px;
    bottom: 14px;
    font-size: 10px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #BDBDBD;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.dpf-cover-lg {
    aspect-ratio: 4 / 5;
    padding: 24px 24px 22px;
    border-radius: 18px;
    margin-bottom: 0;
}
.dpf-cover-lg .dpf-cover-title {
    font-size: 32px;
    -webkit-line-clamp: 7;
    padding-bottom: 56px;
}
.dpf-cover-lg::after { left: 24px; right: 24px; bottom: 58px; }
.dpf-cover-lg .dpf-cover-foot { left: 24px; bottom: 18px; font-size: 11px; }

/* Product cards in the grid. */
.dpf-prod-body { padding: 0 2px 4px; }
.dpf-prod-cat {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--dpf-muted);
    margin-bottom: 6px;
}
.dpf-prod-title {
    font-size: 16.5px;
    line-height: 1.3;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: var(--dpf-ink);
    margin-bottom: 6px;
}
.dpf-prod-desc {
    font-size: 13.5px;
    line-height: 1.5;
    color: var(--dpf-muted);
    margin-bottom: 10px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.dpf-prod-meta {
    font-size: 12px;
    color: var(--dpf-muted);
    padding-top: 10px;
    border-top: 1px solid var(--dpf-line-soft);
    margin-bottom: 4px;
}

/* Category filter pills: rounded, with a clear focus ring.
   st.pills and st.segmented_control both render inside stButtonGroup. */
[data-testid="stButtonGroup"] button[data-variant="pills"],
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
    border-radius: 999px !important;
    transition: background 0.15s ease, border-color 0.15s ease;
}
[data-testid="stButtonGroup"] button:focus-visible {
    outline: 2px solid var(--dpf-ink) !important;
    outline-offset: 2px;
}

/* Detail view. */
.dpf-detail-bar { margin-bottom: 6px; }
.dpf-detail-body { padding-top: 4px; }
.dpf-detail-chip {
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--dpf-ink-2);
    background: var(--dpf-hover);
    border: 1px solid var(--dpf-line-soft);
    padding: 4px 11px;
    border-radius: 999px;
    margin-bottom: 12px;
}
.dpf-detail-title {
    font-size: 32px;
    line-height: 1.15;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--dpf-ink);
    margin: 0 0 10px;
    padding: 0;
}
.dpf-detail-desc {
    font-size: 16px;
    line-height: 1.55;
    color: var(--dpf-muted);
    margin: 0 0 18px;
}
.dpf-detail-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 14px;
}
.dpf-detail-meta > div {
    flex: 1 1 120px;
    background: var(--dpf-surface-2);
    border: 1px solid var(--dpf-line-soft);
    border-radius: 12px;
    padding: 10px 13px;
}
.dpf-detail-meta span {
    display: block;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--dpf-muted);
    font-weight: 600;
    margin-bottom: 2px;
}
.dpf-detail-meta b { font-size: 15px; color: var(--dpf-ink); font-weight: 600; }
.dpf-detail-inside {
    background: var(--dpf-surface);
    border: 1px solid var(--dpf-line);
    border-radius: 14px;
    padding: 14px 18px 12px;
    margin: 4px 0 16px;
    box-shadow: var(--dpf-shadow);
}
.dpf-detail-inside-title {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--dpf-muted);
    margin-bottom: 6px;
}
.dpf-detail-inside ul { margin: 0; padding-left: 18px; }
.dpf-detail-inside li {
    font-size: 14.5px;
    line-height: 1.6;
    color: var(--dpf-ink);
}

/* Empty states. */
.dpf-empty {
    border: 1px dashed var(--dpf-line);
    border-radius: 18px;
    background: var(--dpf-surface-2);
    padding: 44px 32px;
    text-align: center;
    margin-top: 10px;
}
.dpf-empty-title {
    font-size: 19px;
    font-weight: 700;
    color: var(--dpf-ink);
    margin-bottom: 8px;
    letter-spacing: -0.015em;
}
.dpf-empty p { font-size: 14.5px; line-height: 1.6; color: var(--dpf-muted); max-width: 460px; margin: 0 auto; }

/* ---------- Create Product page ---------- */
.st-key-create_form_card {
    padding: 1.6rem 1.6rem 1.45rem !important;
    border-radius: 20px !important;
    border-color: #DDE3EC !important;
    background: var(--dpf-surface) !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04),
                0 12px 30px -20px rgba(16, 40, 90, 0.25) !important;
}
.st-key-preview_card {
    padding: 1.4rem 1.4rem 1.3rem !important;
    border-radius: 20px !important;
    border-color: #E1E7F0 !important;
    background: var(--dpf-surface-2) !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04) !important;
}

/* Numbered section headers inside the form card. */
.dpf-form-section {
    display: flex;
    align-items: flex-start;
    gap: 12px;
}
.dpf-form-step {
    flex: 0 0 28px;
    width: 28px;
    height: 28px;
    border-radius: 999px;
    background: var(--dpf-accent-soft);
    border: 1px solid var(--dpf-accent-line);
    color: var(--dpf-accent);
    font-size: 13px;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-top: 1px;
}
.dpf-form-step-title {
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.012em;
    line-height: 1.3;
    color: var(--dpf-ink);
}
.dpf-form-step-hint {
    font-size: 13px;
    line-height: 1.45;
    color: var(--dpf-muted);
    margin-top: 2px;
}
.dpf-form-rule {
    height: 1px;
    background: var(--dpf-line-soft);
    margin: 6px 0 4px;
}

/* Primary action inside the form card: accent blue, easy to spot. */
.st-key-create_form_card [data-testid="stBaseButton-primary"],
.st-key-create_form_card button[kind="primary"] {
    background: var(--dpf-accent) !important;
    border: 1px solid var(--dpf-accent) !important;
    color: #FFFFFF !important;
    min-height: 2.9rem;
    font-size: 15px;
    box-shadow: 0 10px 20px -12px rgba(37, 99, 235, 0.75) !important;
}
.st-key-create_form_card [data-testid="stBaseButton-primary"]:hover,
.st-key-create_form_card button[kind="primary"]:hover {
    background: var(--dpf-accent-strong) !important;
    border-color: var(--dpf-accent-strong) !important;
    transform: translateY(-1px);
    box-shadow: 0 12px 24px -12px rgba(37, 99, 235, 0.85) !important;
}
.st-key-create_form_card [data-testid="stBaseButton-primary"]:active,
.st-key-create_form_card button[kind="primary"]:active {
    transform: translateY(0);
}
.st-key-create_form_card [data-testid="stBaseButton-secondary"] {
    min-height: 2.9rem;
}

/* Live preview card. */
.dpf-preview-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
}
.dpf-preview-label {
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--dpf-muted);
}
.dpf-preview-badge {
    font-size: 12px;
    font-weight: 600;
    color: var(--dpf-accent);
    background: var(--dpf-accent-soft);
    border: 1px solid var(--dpf-accent-line);
    padding: 3px 11px;
    border-radius: 999px;
}
.dpf-cover.dpf-preview-cover {
    width: 100%;
    max-width: 236px;
    margin: 4px auto 16px;
    border-radius: 16px;
}
.dpf-preview-cover .dpf-cover-title { font-size: 19px; }
.dpf-preview-title {
    font-size: 19px;
    line-height: 1.3;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--dpf-ink);
    margin-bottom: 4px;
    overflow-wrap: anywhere;
}
.dpf-preview-desc {
    font-size: 14px;
    line-height: 1.5;
    color: var(--dpf-muted);
    margin-bottom: 14px;
    overflow-wrap: anywhere;
}
.dpf-preview-meta {
    border-top: 1px solid var(--dpf-line-soft);
    margin-bottom: 12px;
}
.dpf-preview-meta > div {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    padding: 8px 0;
    border-bottom: 1px solid var(--dpf-line-soft);
}
.dpf-preview-meta span {
    font-size: 12.5px;
    color: var(--dpf-muted);
    white-space: nowrap;
}
.dpf-preview-meta b {
    font-size: 13.5px;
    font-weight: 600;
    color: var(--dpf-ink);
    text-align: right;
    overflow-wrap: anywhere;
}
.dpf-preview-hint {
    font-size: 13px;
    line-height: 1.5;
    color: var(--dpf-muted);
    background: var(--dpf-surface);
    border: 1px dashed var(--dpf-line);
    border-radius: 12px;
    padding: 10px 12px;
}
.dpf-preview-hint.ok {
    color: #166534;
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
}

/* ---------- Small screens ---------- */
@media (max-width: 900px) {
    .dpf-lib-title { font-size: 30px; }
    .dpf-detail-title { font-size: 26px; }
    .dpf-cover-lg .dpf-cover-title { font-size: 26px; }
    .st-key-create_form_card { padding: 1.15rem 1.1rem 1.05rem !important; }
    .st-key-preview_card { padding: 1.15rem 1.1rem 1.05rem !important; }
    .dpf-cover.dpf-preview-cover { max-width: 200px; }
    [data-testid="stMainBlockContainer"],
    .block-container {
        /* Keep the top bar clear of Streamlit's fixed header on small screens. */
        padding-top: 3.4rem !important;
        padding-left: 1.1rem !important;
        padding-right: 1.1rem !important;
    }
    .dpf-hero {
        padding: 26px 22px 24px;
        border-radius: 18px;
    }
    .dpf-hero h1 { font-size: 30px; }
    .dpf-hero p { font-size: 15px; }
    .dpf-section-title { font-size: 19px; }
    .dpf-stat { flex: 1 1 45%; }
    [data-testid="stForm"] { padding: 1rem; }
}
@media (max-width: 520px) {
    .dpf-hero h1 { font-size: 26px; }
    .dpf-stat { flex: 1 1 100%; }
    .dpf-stats { gap: 10px; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        transition: none !important;
        animation: none !important;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )

def escape_html(value: Any) -> str:
    return html.escape(str(value or ""))


def md_escape(value: Any) -> str:
    """Escape Markdown/HTML punctuation so quoted book text shows literally.

    A quote such as "5 * 3 = 15" or a title with underscores must not turn
    into italics, bold, headings or links in the quality report.
    """

    text = str(value if value is not None else "")
    return re.sub(r"([\\`*_{}\[\]()#+!|~<>$])", r"\\\1", text)


def md_inline(value: Any) -> str:
    """Escape text and flatten it to one line for use inside a Markdown
    paragraph (quotes, titles, reasons and suggestions in the report)."""

    return md_escape(" ".join(str(value if value is not None else "").split()))


# =========================================================
# CONFIGURATION STORAGE
# =========================================================

def load_config() -> dict[str, Any]:
    """Read config.json, fall back to defaults, apply env overrides."""

    config = dict(DEFAULT_CONFIG)

    if PUBLIC_MODE:
        # Public website: ignore the shared config.json and never allow the
        # local-only providers or a server-side API key. Only safe display
        # settings can come from the host's environment.
        for key, env_name in ENV_OVERRIDES.items():
            if key in ("provider", "api_key") or key.startswith(("ollama_", "api_")):
                continue
            value = os.environ.get(env_name)
            if value:
                config[key] = value
        return config

    try:
        if CONFIG_PATH.exists():
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for key in DEFAULT_CONFIG:
                    if key in saved and saved[key] is not None:
                        config[key] = saved[key]
    except Exception:
        # A broken config file must not stop the app from starting.
        config = dict(DEFAULT_CONFIG)

    for key, env_name in ENV_OVERRIDES.items():
        value = os.environ.get(env_name)
        if value:
            config[key] = value

    return config


def save_config(config: dict[str, Any]) -> None:
    """Write config.json (local mode only). The API key is stored in plain text."""

    if PUBLIC_MODE:
        # Public website: settings live in this visitor's session; nothing is
        # written to the shared server disk.
        return

    CONFIG_PATH.write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def config_value(config: dict[str, Any], key: str) -> str:
    value = config.get(key, DEFAULT_CONFIG[key])
    return str(value).strip() if value is not None else ""


# =========================================================
# AI OUTPUT CLEANING
# =========================================================

def clean_ai_output(text: str) -> str:
    """Remove reasoning blocks, stray fences and surrounding whitespace."""

    if not text:
        return ""

    text = str(text).strip()

    # Remove complete or unclosed <think> blocks.
    text = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<think\b[^>]*>.*$", "", text, flags=re.DOTALL | re.IGNORECASE)

    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]

    text = re.sub(r"^\s*```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)

    return text.strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first valid JSON object, tolerating truncation and fences."""

    text = clean_ai_output(text)

    start = text.find("{")
    if start == -1:
        raise ValueError("The AI did not return valid JSON.")

    candidate = text[start:]
    end = candidate.rfind("}")

    while end != -1:
        chunk = candidate[: end + 1]
        # Remove trailing commas that small models love to add.
        chunk = re.sub(r",\s*([}\]])", r"\1", chunk)
        try:
            result = json.loads(chunk)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
        end = candidate.rfind("}", 0, end)

    raise ValueError("The AI returned incorrectly formatted JSON.")


# =========================================================
# AI CONNECTION (GROQ SDK, OLLAMA OR CUSTOM API)
# =========================================================

def current_config() -> dict[str, Any]:
    """The active configuration for this session."""

    if "config" not in st.session_state:
        st.session_state["config"] = load_config()
    return st.session_state["config"]


def active_provider() -> str:
    provider = config_value(current_config(), "provider")
    return provider if provider in PROVIDER_LABELS else PROVIDER_GROQ


def active_model_name() -> str:
    config = current_config()
    provider = active_provider()
    if provider == PROVIDER_GROQ:
        return config_value(config, "groq_model") or GROQ_DEFAULT_MODEL
    if provider == PROVIDER_CUSTOM:
        return config_value(config, "api_model") or "not set"
    return config_value(config, "ollama_model") or "not set"


# ---------------------------------------------------------
# Groq: key handling and the official SDK client
# ---------------------------------------------------------

def _read_env_file_key() -> str:
    """Return GROQ_API_KEY from the .env file, or "" if there is none."""

    try:
        if ENV_PATH.exists():
            values = dotenv_values(ENV_PATH)
            return str(values.get("GROQ_API_KEY") or "").strip()
    except Exception:
        pass
    return ""


# The .env value seen at startup, so edits made while the server is running
# can be picked up without restarting it.
_DOTENV_KEY_AT_STARTUP = _read_env_file_key()


# Shown to visitors when the server has no key configured. It never asks the
# visitor for a key: the owner configures the key on the server.
SERVER_KEY_MISSING_MESSAGE = (
    "Product creation is temporarily unavailable: the site's AI key is not "
    "configured on the server. Please try again later or let the site owner "
    "know."
)


def _server_env_groq_key() -> str:
    """GROQ_API_KEY from the real process environment, not from .env.

    load_dotenv() copies the .env file into os.environ at startup, and the
    Streamlit server re-runs app.py on every interaction. A value in
    os.environ that matches the .env entry is therefore treated as coming
    from .env and ignored in public mode; only a key that is set in the
    server's own environment (hosting dashboard, Docker, systemd, shell)
    counts. A real environment variable is never overridden by .env, so the
    two differ whenever the server key is genuinely configured.
    """

    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key and env_key != _read_env_file_key():
        return env_key
    return ""


def _public_shared_key() -> str:
    """The site's Groq key in public mode, read from the server only.

    The owner provides it through the server's environment configuration:
    a real ``GROQ_API_KEY`` environment variable (set it in the hosting
    dashboard or the server's environment), or ``GROQ_API_KEY = "gsk_..."``
    in Streamlit secrets (the app's Secrets box on Streamlit Community
    Cloud, or .streamlit/secrets.toml locally). The local .env file is
    deliberately ignored in public mode.

    The value is read on the server, never shown, logged, sent to the
    browser or written to disk.
    """

    env_key = _server_env_groq_key()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "") or "").strip()
    except Exception:
        return ""


def public_shared_key_active() -> bool:
    """True when this public site has a server-side key configured."""

    return PUBLIC_MODE and bool(_public_shared_key())


def groq_api_key() -> str:
    """The Groq API key.

    Local mode: read from .env (or a real environment variable).
    Public mode: only the site's server-side key (a real environment
    variable or Streamlit secrets). Visitors never supply a key, so nothing
    from the browser is ever used to build API requests.
    The key is never written to config.json, logged or shown.
    """

    if PUBLIC_MODE:
        return _public_shared_key()

    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    file_key = _read_env_file_key()

    # If .env was edited after startup, prefer the fresh file value so the
    # user can rotate the key without restarting the server.
    if file_key and file_key != _DOTENV_KEY_AT_STARTUP:
        return file_key
    return env_key or file_key


def groq_key_status() -> tuple[bool, str]:
    """Whether a key is configured, without ever revealing it."""

    if PUBLIC_MODE:
        if _public_shared_key():
            return True, (
                "Groq API key active — this site provides its own key, so "
                "you can start creating right away."
            )
        return False, SERVER_KEY_MISSING_MESSAGE

    key = groq_api_key()
    if not key:
        return False, (
            "No Groq API key found. Open the .env file next to app.py and put "
            "your key after GROQ_API_KEY= (then save the file)."
        )
    source = ".env" if _read_env_file_key() == key else "the environment"
    return True, f"Groq API key loaded from {source}."


# One SDK client is reused for every request in this process, per key.
_GROQ_CLIENT: Any = None
_GROQ_CLIENT_KEY = ""


def groq_client() -> Any:
    """Build (or reuse) the official groq SDK client."""

    global _GROQ_CLIENT, _GROQ_CLIENT_KEY

    key = groq_api_key()
    if not key:
        if PUBLIC_MODE:
            raise RuntimeError(SERVER_KEY_MISSING_MESSAGE)
        raise RuntimeError(
            "No Groq API key found. Add GROQ_API_KEY to the .env file next to "
            "app.py, save it, then try again."
        )

    if _GROQ_CLIENT is None or _GROQ_CLIENT_KEY != key:
        _GROQ_CLIENT = Groq(api_key=key, timeout=GROQ_TIMEOUT, max_retries=0)
        _GROQ_CLIENT_KEY = key
    return _GROQ_CLIENT


def groq_model_name() -> str:
    model = config_value(current_config(), "groq_model")
    return model or GROQ_DEFAULT_MODEL


def groq_error_detail(exc: Exception) -> str:
    """A short, readable message from a Groq SDK error (never includes the key)."""

    detail = ""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error_field = body.get("error")
        if isinstance(error_field, dict) and error_field.get("message"):
            detail = str(error_field["message"]).strip()
        elif body.get("message"):
            detail = str(body["message"]).strip()
    if not detail:
        detail = str(getattr(exc, "message", "") or exc).strip()
    # Never echo anything key-shaped back to the screen.
    return re.sub(r"gsk_[A-Za-z0-9_\-]+", "[redacted]", detail)


def groq_retry_after_seconds(exc: Exception) -> float | None:
    """Seconds to wait from a Retry-After / x-ratelimit-reset header, if sent."""

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    for name in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        raw = headers.get(name)
        if not raw:
            continue
        match = re.search(r"([\d.]+)\s*(ms|s|m|h)?", str(raw))
        if not match:
            continue
        value = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        if unit == "ms":
            return value / 1000
        if unit == "m":
            return value * 60
        if unit == "h":
            return value * 3600
        return value
    return None


def _groq_runtime_error(exc: Exception, model: str) -> RuntimeError:
    """Translate a groq SDK exception into a clear, actionable message."""

    detail = groq_error_detail(exc)
    status = getattr(exc, "status_code", None)

    if isinstance(exc, APITimeoutError):
        return RuntimeError(
            "Groq took too long to respond. Please try again."
        )
    if isinstance(exc, APIConnectionError):
        return RuntimeError(
            "Cannot connect to Groq. Check your internet connection and try "
            "again."
        )
    if isinstance(exc, AuthenticationError) or status == 401:
        if PUBLIC_MODE:
            return RuntimeError(
                "The site's AI key was rejected by Groq (HTTP 401). Please "
                "try again later or let the site owner know."
            )
        return RuntimeError(
            "Wrong API key: Groq rejected the key in .env (HTTP 401). Check "
            "GROQ_API_KEY in the .env file next to app.py."
        )
    if isinstance(exc, RateLimitError) or status == 429:
        wait = groq_retry_after_seconds(exc)
        hint = f" {detail}" if detail else ""
        if wait is not None and "try again in" not in hint.lower():
            hint += f" Please try again in {max(wait, 0.1):.1f}s."
        return RuntimeError(
            "Groq rate limit reached (HTTP 429)."
            f"{hint or ' Please try again shortly.'}"
        )
    if isinstance(exc, PermissionDeniedError) or status == 403:
        return RuntimeError(
            "Groq refused access to this model or account (HTTP 403). "
            f"{detail or 'Check your Groq plan and model permissions.'}"
        )
    if isinstance(exc, NotFoundError) or status == 404:
        return RuntimeError(
            f"Groq returned HTTP 404: the model '{model}' is not available to "
            f"this account. Pick another model in Settings. {detail}".strip()
        )
    if status is not None:
        return RuntimeError(
            f"Groq returned HTTP {status}. "
            f"{detail or 'Check the model name in Settings and try again.'}"
        )
    return RuntimeError(
        f"The Groq request failed: {detail or type(exc).__name__}"
    )


def ask_groq(
    prompt: str,
    temperature: float = 0.5,
    num_predict: int = 1800,
    response_format: str | None = None,
) -> str:
    """Send one prompt to Groq through the official groq SDK."""

    model = groq_model_name()
    config = current_config()
    client = groq_client()

    request: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": num_predict,
        "stream": False,
    }

    # JSON mode is optional: if Groq rejects it for this model we retry once
    # without it and extract the JSON from plain text later.
    use_json = (
        response_format == "json" and bool(config.get("groq_json_mode", True))
    )
    if use_json:
        request["response_format"] = {"type": "json_object"}

    # gpt-oss models spend part of the token budget on hidden reasoning.
    # A low effort keeps that small (and leaves room for the visible answer);
    # hiding the reasoning keeps it out of the text the app has to clean.
    if model.startswith(_GROQ_REASONING_PREFIXES):
        effort = config_value(config, "groq_reasoning_effort") or "low"
        if effort in GROQ_REASONING_EFFORTS:
            request["reasoning_effort"] = effort
        request["reasoning_format"] = "hidden"

    try:
        try:
            response = client.chat.completions.create(**request)
        except BadRequestError as exc:
            if not use_json:
                raise _groq_runtime_error(exc, model) from exc
            request.pop("response_format", None)
            try:
                response = client.chat.completions.create(**request)
            except GroqError as exc2:
                raise _groq_runtime_error(exc2, model) from exc2
    except GroqError as exc:
        raise _groq_runtime_error(exc, model) from exc

    choices = getattr(response, "choices", None) or []
    if not choices:
        raise RuntimeError(
            "Groq returned no answer. Try again, or pick another model in "
            "Settings."
        )

    choice = choices[0]
    message = getattr(choice, "message", None)
    content = getattr(message, "content", "") or ""
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in content
        )

    # Groq reports finish_reason="length" when max_tokens cut the reply off.
    finish_reason = str(getattr(choice, "finish_reason", "") or "").lower()
    hit_limit = finish_reason == "length"
    LAST_GENERATION["hit_limit"] = hit_limit
    LAST_GENERATION["truncated"] = hit_limit

    answer = clean_ai_output(str(content))
    if not answer:
        if hit_limit:
            raise RuntimeError(
                "Groq hit the token limit before writing any visible answer "
                "(the model may have used the whole budget for reasoning). "
                "Please try again."
            )
        raise RuntimeError("The AI returned an empty response.")
    return answer


def list_groq_models() -> list[str]:
    """Model IDs available to this Groq account (raises RuntimeError)."""

    client = groq_client()
    try:
        page = client.models.list()
        return sorted(str(item.id) for item in page.data if getattr(item, "id", ""))
    except GroqError as exc:
        raise _groq_runtime_error(exc, groq_model_name()) from exc


def network_error_message(exc: Exception, provider: str) -> str:
    """Turn a low-level networking error into something readable."""

    reason = getattr(exc, "reason", exc)
    text = str(reason)

    if "timed out" in text.lower() or isinstance(reason, TimeoutError):
        return "The AI service took too long to respond. Please try again."

    if provider == PROVIDER_OLLAMA:
        return "Cannot connect to Ollama. Open the Ollama application."

    return (
        "Cannot reach the custom API. Check the base URL, "
        f"your internet connection and the API key. ({text})"
    )


def build_custom_endpoint(base_url: str) -> str:
    """Accept a base URL with or without /chat/completions on the end."""

    base_url = base_url.strip().rstrip("/")

    if not base_url:
        raise RuntimeError("No API base URL is set. Add one in Settings.")

    if not base_url.startswith(("http://", "https://")):
        base_url = "https://" + base_url

    if base_url.endswith("/chat/completions"):
        return base_url

    return base_url + "/chat/completions"


def build_preview_url(base_url: str) -> str:
    """Show the user the exact URL that will be called, without raising."""

    base_url = (base_url or "").strip().rstrip("/")

    if not base_url:
        return "not set"

    if not base_url.startswith(("http://", "https://")):
        base_url = "https://" + base_url

    if base_url.endswith("/chat/completions"):
        return base_url

    return base_url + "/chat/completions"


class _HttpError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.detail = detail


def _extract_http_error(exc: urllib.error.HTTPError) -> str:
    """Pull a readable message out of an HTTP error body."""

    try:
        body = exc.read().decode("utf-8", errors="replace")
        data = json.loads(body)
        if isinstance(data, dict):
            error_field = data.get("error")
            if isinstance(error_field, dict):
                message = error_field.get("message")
                if message:
                    return str(message)
            elif error_field:
                return str(error_field)
            if data.get("message"):
                return str(data["message"])
        return body[:300]
    except Exception:
        return ""


def ask_custom_api(
    prompt: str,
    temperature: float,
    num_predict: int,
    response_format: str | None,
) -> str:

    config = current_config()

    base_url = config_value(config, "api_base_url")
    model = config_value(config, "api_model")
    api_key = config_value(config, "api_key")

    if not model:
        raise RuntimeError("No API model name is set. Add one in Settings.")

    endpoint = build_custom_endpoint(base_url)

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": num_predict,
        "stream": False,
    }

    # JSON mode is optional: some providers reject it, so we tolerate
    # failure and fall back to extracting JSON from plain text later.
    use_json = response_format == "json" and bool(config.get("api_json_mode", True))
    if use_json:
        payload["response_format"] = {"type": "json_object"}

    # Some providers sit behind Cloudflare, which rejects Python's default
    # "Python-urllib/x.y" User-Agent with a 403 error 1010 before the key is
    # even checked. Sending a normal browser-style agent avoids that.
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": CUSTOM_API_USER_AGENT,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def send(data: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(data).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise _HttpError(exc.code, _extract_http_error(exc)) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(network_error_message(exc, PROVIDER_CUSTOM)) from exc
        except TimeoutError as exc:
            raise RuntimeError(
                "The custom API took too long to respond. Please try again."
            ) from exc

    try:
        result = send(payload)
    except _HttpError as exc:
        # If JSON mode itself was rejected, retry once without it.
        if use_json and exc.status in (400, 422):
            payload.pop("response_format", None)
            try:
                result = send(payload)
            except _HttpError as exc2:
                raise RuntimeError(
                    f"The custom API returned HTTP {exc2.status}. "
                    f"{exc2.detail or 'Check the API key, model name and URL.'}"
                ) from exc2
        else:
            raise RuntimeError(
                f"The custom API returned HTTP {exc.status}. "
                f"{exc.detail or 'Check the API key, model name and URL.'}"
            ) from exc

    if not isinstance(result, dict):
        raise RuntimeError("The custom API returned an unexpected response.")

    choices = result.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("The custom API returned no answer. Check the model name.")

    message = choices[0].get("message") or {}
    content = message.get("content", "")

    # Some reasoning models put the visible answer in "reasoning_content"
    # only, and some wrap content in a list of parts.
    if not content:
        content = message.get("reasoning_content", "")

    if isinstance(content, list):
        content = "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict)
        )

    # OpenAI-compatible APIs report finish_reason="length" when the reply was
    # cut off by max_tokens.
    finish_reason = str(choices[0].get("finish_reason", "")).lower()
    LAST_GENERATION["hit_limit"] = finish_reason == "length"
    LAST_GENERATION["truncated"] = LAST_GENERATION["hit_limit"]

    return clean_ai_output(str(content))


def ask_ollama(
    prompt: str,
    temperature: float = 0.5,
    num_predict: int = 1800,
    response_format: str | None = None,
) -> str:

    config = current_config()

    payload: dict[str, Any] = {
        "model": config_value(config, "ollama_model"),
        "prompt": prompt,
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": OLLAMA_NUM_CTX,
        },
    }

    if response_format:
        payload["format"] = response_format

    request = urllib.request.Request(
        config_value(config, "ollama_url"),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = _extract_http_error(exc)
        raise RuntimeError(
            f"Ollama returned HTTP {exc.code}. {detail or 'Check the model name.'}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(network_error_message(exc, PROVIDER_OLLAMA)) from exc
    except TimeoutError as exc:
        raise RuntimeError("Ollama took too long to respond. Please try again.") from exc

    if not isinstance(result, dict):
        raise RuntimeError("Ollama returned an unexpected response.")

    answer = clean_ai_output(str(result.get("response", "")))
    if not answer:
        raise RuntimeError("The AI returned an empty response.")

    # Ollama reports the reason generation stopped. "length" means it ran out
    # of tokens and the reply is incomplete, regardless of punctuation.
    done_reason = str(result.get("done_reason", "")).lower()
    LAST_GENERATION["hit_limit"] = done_reason == "length"
    LAST_GENERATION["truncated"] = LAST_GENERATION["hit_limit"]

    return answer


# Errors that retrying cannot fix (bad configuration, bad key), or a daily
# quota that will not reset while we wait. Per-minute limits are different:
# those are waited out below.
_NON_RETRYABLE = (
    "No API model name is set",
    "No API base URL is set",
    "No Groq API key",
    "Wrong API key",
    "HTTP 401",
    "HTTP 403",
    "HTTP 404",
    "requests per day",
    "tokens per day",
)


def _is_quota_error(exc_or_message: Any) -> bool:
    """True when the provider's daily allowance is used up."""

    message = str(exc_or_message).lower()
    return any(snippet in message for snippet in (
        "requests per day", "tokens per day", "daily allowance",
    ))


def _quota_error_text(message: str) -> str:
    """Turn a raw daily-limit error into a friendly, actionable sentence."""

    hint = ""
    match = re.search(
        r"try again in ([0-9a-z.\s]{1,20}?)(?:\.|,|$)", message, re.IGNORECASE
    )
    if match:
        hint = f" The limit resets in about {match.group(1).strip()}."
    return (
        "The AI provider's free daily allowance is used up for this model."
        f"{hint} Wait for the reset, or switch to another provider in "
        "Settings, then try again. No book was lost."
    )

# A 429 means "slow down", not "this failed". Free tiers often allow only a few
# thousand tokens per minute, and one chapter is several requests, so the wait
# can be tens of seconds. These are separate from ordinary failure retries.
RATE_LIMIT_MAX_WAITS = 8


def _rate_limit_wait_seconds(message: str, wait_number: int) -> float:
    """How long to pause after an HTTP 429, from the provider's hint if given."""

    match = re.search(
        r"try again in ([\d.]+)\s*(ms|milliseconds?|s|secs?|seconds?|m|mins?|minutes?)",
        message,
        re.IGNORECASE,
    )
    if match:
        value = float(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("ms") or unit.startswith("milli"):
            seconds = value / 1000
        elif unit.startswith("m"):
            seconds = value * 60
        else:
            seconds = value
        # Add a small margin so we do not come back a hair too early. Daily
        # quota errors never reach here (see _NON_RETRYABLE); this covers
        # per-minute token windows, which can still be a few minutes long.
        return min(max(seconds + 1.0, 2.0), 300.0)

    # No hint: back off progressively.
    return min(10.0 * wait_number, 60.0)


def ask_ai(
    prompt: str,
    temperature: float = 0.5,
    num_predict: int = 1800,
    response_format: str | None = None,
    attempts: int = 3,
) -> str:
    """Send one prompt to the selected provider, retrying transient failures."""

    provider = active_provider()
    last_exc: Exception | None = None

    # Reset before every request so a previous reply's stop reason cannot make
    # this one look truncated.
    LAST_GENERATION["hit_limit"] = False
    LAST_GENERATION["truncated"] = False

    attempt = 1
    rate_limit_waits = 0

    while attempt <= attempts:
        try:
            if provider == PROVIDER_GROQ:
                answer = ask_groq(
                    prompt,
                    temperature=temperature,
                    num_predict=num_predict,
                    response_format=response_format,
                )
            elif provider == PROVIDER_CUSTOM:
                answer = ask_custom_api(prompt, temperature, num_predict, response_format)
            else:
                answer = ask_ollama(
                    prompt,
                    temperature=temperature,
                    num_predict=num_predict,
                    response_format=response_format,
                )

            if not answer.strip():
                raise RuntimeError("The AI returned an empty response.")
            return answer

        except RuntimeError as exc:
            message = str(exc)
            if _is_quota_error(message):
                # Waiting a few seconds will not bring a daily allowance back,
                # so fail fast with a message the user can act on.
                raise RuntimeError(_quota_error_text(message)) from exc
            if any(snippet in message for snippet in _NON_RETRYABLE):
                raise
            last_exc = exc

            # A rate limit is not a failed request: wait for the provider's
            # token window to move on, without using up a normal attempt.
            rate_limited = "HTTP 429" in message or "rate limit" in message.lower()
            if rate_limited and rate_limit_waits < RATE_LIMIT_MAX_WAITS:
                rate_limit_waits += 1
                time.sleep(_rate_limit_wait_seconds(message, rate_limit_waits))
                continue

            if attempt < attempts:
                time.sleep(min(1.5 * attempt, 6))
            attempt += 1

    raise RuntimeError(
        f"The AI request failed after {attempts} attempts. Last error: {last_exc}"
    )


def check_groq() -> tuple[bool, str]:
    """Verify the .env key, the account's model list and a tiny completion."""

    ready, status = groq_key_status()
    if not ready:
        return False, status

    model = groq_model_name()

    # 1. Make sure the selected model is really available to this account.
    try:
        available = list_groq_models()
    except RuntimeError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"The connection test failed: {exc}"

    if available and model not in available:
        usable = [
            name for name in available
            if not any(skip in name for skip in ("whisper", "guard", "orpheus"))
        ]
        return False, (
            f"Model {model} is not available to this Groq account. "
            f"Choose one of: {', '.join(usable) or ', '.join(available)}."
        )

    # 2. Send a tiny real request so the key and model are proven to work.
    try:
        answer = ask_groq(
            "Reply with the single word: ready",
            temperature=0.0,
            num_predict=CONNECTION_TEST_TOKENS,
            response_format=None,
        )
    except RuntimeError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"The connection test failed: {exc}"

    if not answer.strip():
        return False, "Groq connected but returned an empty answer."

    return True, f"Connected to Groq. Model {model} replied successfully."


def check_ollama() -> tuple[bool, str]:

    config = current_config()
    model_name = config_value(config, "ollama_model")
    ollama_url = config_value(config, "ollama_url")

    # Ollama's tag list lives next to the generate endpoint.
    if "/api/" in ollama_url:
        tags_url = ollama_url.split("/api/")[0] + "/api/tags"
    else:
        tags_url = ollama_url.rstrip("/") + "/api/tags"

    request = urllib.request.Request(tags_url, method="GET")

    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8"))

        names = [item.get("name", "") for item in data.get("models", [])]
        if any(
            name == model_name or name.startswith(model_name + ":")
            for name in names
        ):
            return True, f"{model_name} is available."
        return False, f"Model {model_name} was not found."
    except Exception:
        return False, "Ollama is not responding."


def check_custom_api() -> tuple[bool, str]:
    """Send a tiny real request so we test the key, URL and model at once."""

    config = current_config()
    model = config_value(config, "api_model")

    if not model:
        return False, "No API model name is set. Add one in Settings."

    try:
        answer = ask_custom_api(
            "Reply with the single word: ready",
            temperature=0.0,
            num_predict=CONNECTION_TEST_TOKENS,
            response_format=None,
        )
    except RuntimeError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"The connection test failed: {exc}"

    if not answer.strip():
        return False, "The API connected but returned an empty answer."

    return True, f"Connected. Model {model} replied successfully."


def check_ai_connection() -> tuple[bool, str]:
    """Test whichever provider is currently selected."""

    provider = active_provider()
    if provider == PROVIDER_GROQ:
        return check_groq()
    if provider == PROVIDER_CUSTOM:
        return check_custom_api()
    return check_ollama()


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def clean_filename(value: str) -> str:
    value = re.sub(r"[^\w\- ]", "", value, flags=re.UNICODE)
    value = re.sub(r"\s+", "_", value.strip())
    return value[:70] or "digital_product"


def normalize_title(value: Any) -> str:
    """Normalise a chapter title so minor formatting differences still match."""

    text = str(value or "").strip()
    text = re.sub(
        r"^\s*(?:chapter\s+)?\d+\s*[:.)\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^\s*chapter\s+[ivxlcdm]+\s*[:.\-]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def is_placeholder(value: str) -> bool:
    placeholders = [
        "chapter 1 title",
        "chapter 2 title",
        "chapter 3 title",
        "chapter title",
        "specific book title",
        "book title",
        "target reader",
        "book topic",
        "useful subtitle",
        "reader problem",
        "realistic outcome for the reader",
        "your title here",
        "insert title",
        "placeholder",
    ]

    normalized = str(value or "").lower().strip()
    return (
        not normalized
        or normalized in placeholders
        or normalized.startswith("insert ")
        or normalized.startswith("replace ")
    )


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def _looks_truncated(text: str) -> bool:
    """Heuristic: does the text appear to stop in the middle of a sentence?

    This is only a secondary signal. The authoritative answer comes from the
    provider's stop reason (see _ensure_complete).
    """

    stripped = text.strip()
    if not stripped:
        return False

    if stripped.count("```") % 2 != 0:
        return True

    last_line = ""
    for line in reversed(stripped.splitlines()):
        if line.strip():
            last_line = line.strip()
            break

    if not last_line:
        return False

    last_line = re.sub(r"[*_`~]+$", "", last_line).rstrip()

    # Headings, list items, table rows and quotes do not need punctuation.
    if re.match(r"^(#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>|={3,}|-{3,})", last_line):
        return False

    if re.search(r"""[.!?…]["'’”)\]]*$""", last_line):
        return False

    if re.search(r"[,;:–—-]$", last_line):
        return True

    return len(last_line.split()) >= 6


def _strip_repeated_prefix(original: str, addition: str, max_words: int = 12) -> str:
    """Remove text the model repeated instead of continuing.

    Small models often restart from the last few words, a whole sentence, or a
    heading. We look for the longest word-level overlap between the end of the
    original and the start of the addition, and drop it so the join reads once.
    """

    addition = addition.lstrip()
    if not addition or not original.strip():
        return addition

    tail = original.rstrip()

    # A single very common short word ("the", "and") is too risky to strip when
    # the previous sentence was already finished.
    ended_cleanly = bool(re.search(r"""[.!?…]["'’”)\]]*$""", tail))

    def words(value: str) -> list[str]:
        return [
            re.sub(r"^[^\w]+|[^\w]+$", "", w.lower())
            for w in value.split()
        ]

    original_words = [w for w in words(tail) if w]
    addition_words = words(addition)

    limit = min(len(original_words), len(addition_words), max_words)

    overlap = 0
    for size in range(limit, 0, -1):
        tail_slice = original_words[-size:]
        head_slice = addition_words[:size]
        if tail_slice != head_slice:
            continue
        if size == 1 and (ended_cleanly or len(tail_slice[0]) < 5):
            continue
        overlap = size
        break

    if not overlap:
        return addition

    # Find the end of the overlapping words in the real addition text.
    matches = list(re.finditer(r"\S+", addition))
    if overlap >= len(matches):
        return ""

    last_word = matches[overlap - 1].group()
    remainder = addition[matches[overlap - 1].end():].lstrip()

    # Keep a comma or colon that belonged to the repeated word; drop sentence
    # enders, which would split the sentence in two.
    trailing = ""
    punct = re.search(r"[.,;:!?…]+$", last_word)
    if punct and punct.group(0) in {",", ";", ":"}:
        trailing = punct.group(0)

    if not remainder:
        return ""

    return (trailing + " " + remainder).strip() if trailing else remainder


def _ensure_complete(
    text: str,
    temperature: float = 0.3,
    num_predict: int = 1200,
    rounds: int = CONTINUATION_ROUNDS,
    label: str = "",
) -> str:
    """Keep asking the model to finish text that stopped early.

    The provider's stop reason is the primary signal: if it said "length", we
    definitely need a continuation even when the sentence looks finished. A
    punctuation check catches the case where the model simply stopped talking.
    """

    text = (text or "").strip()
    if not text:
        return text

    # Recorded by ask_ai for the request that produced this text.
    hit_limit = bool(LAST_GENERATION.get("hit_limit"))

    for round_number in range(1, rounds + 1):

        needs_more = hit_limit or _looks_truncated(text)

        if not needs_more:
            break

        # Feed the model more of the story each time so the join is coherent.
        tail_length = min(1200 + round_number * 800, 6000)
        tail = text[-tail_length:]

        prompt = f"""You are continuing a piece of writing that was cut off.

Continue EXACTLY from where the text stops. Rules:

- Write only the continuation. Do not repeat anything already written.
- Do not restate the heading or the previous sentence.
- Do not add commentary, notes, summaries or explanations.
- Do not start with phrases like "Continuing from" or "Picking up".
- Finish the current sentence and complete the thought naturally.

TEXT SO FAR:
{tail}
"""

        # Escalate the budget each round: the model is evidently long-winded.
        budget = min(int(num_predict * (1 + 0.5 * (round_number - 1))), 8000)

        try:
            more = ask_ai(prompt, temperature=temperature, num_predict=budget)
        except RuntimeError:
            # Continuation failing must not destroy the work already done.
            break

        more = clean_ai_output(more).strip()
        if not more:
            break

        more = _strip_repeated_prefix(text, more)
        if not more:
            break

        # Do not insert a space before punctuation such as ", which ...".
        if more[0] in ",.;:!?…)]}":
            joiner = ""
        elif text.endswith((" ", "\n", "-", "(", "[")):
            joiner = ""
        else:
            joiner = " "

        text = text.rstrip() + joiner + more

        hit_limit = bool(LAST_GENERATION.get("hit_limit"))

    return text


def _trim_to_word_limit(text: str, max_words: int) -> str:
    """Cut generated text to at most max_words at a clean boundary.

    The short-chapter prompt asks for 250-300 words, but a model may overshoot
    or a continuation may add extra text. Keep complete sentences and drop
    trailing headings, rules or list intros that would be left dangling.
    """

    if count_words(text) <= max_words:
        return text.strip()

    # Keep the closing exercise and takeaway lines out of the trimming so the
    # chapter still ends with the reader task and a proper conclusion. Only the
    # body is shortened.
    body, closing = _split_chapter_closing(text)
    closing_words = count_words(closing)
    if closing and 5 <= closing_words <= max_words - 20:
        budget = max_words - closing_words
    else:
        body, closing = text, ""
        budget = max_words

    kept_lines: list[str] = []
    total = 0

    for raw_line in body.splitlines():
        line = raw_line.rstrip()
        words = count_words(line)

        if total + words <= budget:
            kept_lines.append(line)
            total += words
            continue

        # This line would cross the limit. Keep whole sentences from it that
        # still fit, then stop.
        remaining = budget - total
        if remaining > 2 and not line.lstrip().startswith(("#", "|", "```")):
            for sentence in re.split(r"(?<=[.!?])\s+", line.strip()):
                sentence_words = count_words(sentence)
                if sentence_words <= remaining:
                    kept_lines.append(sentence)
                    remaining -= sentence_words
                    total += sentence_words
                else:
                    break
        break

    # Remove trailing lines that only introduce content that is no longer there.
    while kept_lines:
        last = kept_lines[-1].strip()
        if (
            not last
            or last.startswith("#")
            or re.fullmatch(r"[-*_]{3,}", last)
            or last.endswith(":")
            or re.fullmatch(r"(?:\d+[.)]|[-*+])", last)
            # A bold-only line is a label/heading, for example "**Example**".
            or re.fullmatch(r"(?:\*\*|__)[^*_]+(?:\*\*|__):?", last)
        ):
            kept_lines.pop()
            continue
        break

    result = "\n".join(kept_lines).strip()
    if closing:
        result = (result + "\n\n" + closing).strip() if result else closing
    return result


def _split_chapter_closing(text: str) -> tuple[str, str]:
    """Split body from the closing exercise/takeaway block (first one wins)."""

    lines = text.splitlines()
    for index, line in enumerate(lines):
        if CLOSING_LINE_RE.match(line):
            return (
                "\n".join(lines[:index]).rstrip(),
                "\n".join(lines[index:]).strip(),
            )
    return text, ""


_TAKEAWAY_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*|__)?\s*(?:chapter\s+|key\s+)?takeaway\s*:?",
    re.IGNORECASE,
)


def _split_takeaway(text: str) -> tuple[str, str]:
    """Split text into (body, takeaway block).

    The takeaway block starts at a line labelled "takeaway" (for example
    "**Chapter takeaway:** ...") and includes everything after it.
    """

    lines = text.splitlines()
    for index, line in enumerate(lines):
        if _TAKEAWAY_LINE_RE.match(line):
            return (
                "\n".join(lines[:index]).rstrip(),
                "\n".join(lines[index:]).strip(),
            )
    return text, ""


def _star_example_incomplete(text: str) -> bool:
    """True when a STAR-style example stops before Action or Result.

    Models label the parts in several ways ("(Situation)", "*Situation*:",
    "**Situation:**", "Situation -"), so markdown emphasis is ignored before
    looking for the labels. A STAR-style example is one with a Situation
    label plus a Task label or the word STAR; prose that only mentions a
    "situation" is left alone.
    """

    cleaned = re.sub(r"[*_]", "", text)
    labels = {
        part: bool(re.search(
            rf"(?i)(?:^|[\s(\[]){part}s?\s*[\):\-–—]", cleaned
        ))
        for part in ("situation", "task", "action", "result")
    }
    if not labels["situation"]:
        return False
    mentions_star = bool(re.search(r"(?i)\bSTAR\b", cleaned))
    if not (labels["task"] or mentions_star):
        return False
    return not (labels["action"] and labels["result"])


def _rewrite_short_chapter(
    text: str,
    chapter_title: str,
    word_count: int,
    requirements: str,
) -> str:
    """Ask for one rewrite when a short chapter comes back under length.

    Models that try to count words often stop well short. The draft is handed
    back so the model expands its own work instead of inventing a new chapter.
    """

    if word_count > SHORT_CHAPTER_MAX_WORDS:
        length_note = (
            f"The draft below is too long ({word_count} words). Cut it down so "
            "it has between 250 and 300 words (aim for 275). Remove repetition "
            "and padding, not the endings. Keep the introduction, the most "
            "important points, a short example, the closing practice exercise "
            "line and the closing takeaway line."
        )
    else:
        length_note = (
            f"The draft below is too short ({word_count} words). Rewrite it so "
            "it has between 250 and 300 words (aim for 275). Add specific, "
            "practical detail instead of filler, and finish with the "
            "\"**Practice exercise:**\" line and the \"**Chapter takeaway:**\" line."
        )

    prompt = f"""You are a professional non-fiction author and publishing editor.

{length_note}
Never write more than 300 words.

RULES:
- Keep the same topic ("{chapter_title}") and the same main points.
- Write for a reader. Never mention a brief, plan, outline, prompt, excerpt,
  assignment, course, facilitator, deadline or submission.
- Use a short introduction, three or four numbered or bulleted points, one
  short fictional example labelled "**Example (fictional):**", a one-sentence
  "**Practice exercise:**" line that asks the reader to apply the chapter's
  steps, and a final line that starts with "**Chapter takeaway:**".
- Complete the example; if it uses STAR, give Situation, Task, Action and
  Result. Never say the example person got an interview or job.
- No tables, no code blocks, no emojis. English only.
- Do not use percentage figures, money figures or survey results anywhere,
  even inside the fictional example. Describe outcomes in words instead.
- Do not quote statistics, surveys, salary figures or named sources.
- Do not invent real people, companies, apps, prices or results. Use
  [bracketed] placeholders such as [Company], [University] and [email]. Never
  name a real university, bank, company or organisation (such as LUMS, NUST,
  HBL or Telenor) in the example. Never write an invented brand or service
  name outside brackets (not "PakJob" or "CareerLink"); write "job portals"
  or [Job Portal] instead.
- Do not include letter or email templates ("Dear ...") in the chapter; the
  Toolkit appendix already provides them. Describe a letter in one sentence.
- Never say how many people apply for a role or how common something is
  (avoid "hundreds of graduates", "thousands of", "most employers").
- Avoid absolute claims about employers ("all employers", "always", "never").
- Keep the example clearly labelled as fictional; never present invented
  results as real achievements.
- Do not add a word count. Do not repeat the chapter title.

ADDITIONAL USER REQUIREMENTS:
{requirements or "None"}

DRAFT:
{text[:REVIEW_TEXT_LIMIT]}

Return only the finished chapter.
"""

    try:
        rewritten = ask_ai(
            prompt,
            temperature=0.4,
            num_predict=SHORT_CHAPTER_TOKENS,
        )
    except RuntimeError:
        return ""

    rewritten = clean_ai_output(rewritten).strip()
    if not rewritten:
        return ""

    rewritten = _ensure_complete(
        rewritten,
        temperature=0.3,
        num_predict=800,
        label=f"chapter '{chapter_title}'",
    )
    return rewritten.strip()


# =========================================================
# CREATE BOOK PLAN
# =========================================================

def _brief_token_budget(chapter_count: int) -> int:
    return min(
        BRIEF_BASE_TOKENS + chapter_count * BRIEF_TOKENS_PER_CHAPTER,
        BRIEF_MAX_TOKENS,
    )


def _build_brief_prompt(
    mode: str,
    topic: str,
    audience: str,
    country: str,
    currency: str,
    requirements: str,
    chapter_count: int,
    idea: dict[str, Any] | None = None,
) -> str:

    if mode == "Automatic":
        idea_lines = ""
        if idea and idea.get("hint"):
            idea_lines = f"""
THE USER'S REQUESTED TOPIC (build a fresh e-book around this request; do not
replace it with an unrelated subject):

{idea['hint']}

Decide the specific target audience and the reader's outcome yourself so the
book directly serves this request. Keep the title specific and honest, and
keep every chapter practical.
"""
        elif idea:
            idea_lines = f"""
CHOSEN PRODUCT IDEA (build the book around this idea; keep it this specific):

Topic: {idea['topic']}
Audience: {idea['audience']}
Reader outcome to deliver: {idea['angle']}

Do not replace this idea with a different subject, and do not make it vague.
Name the reader's outcome precisely and keep every chapter practical.
"""
        details = f"""
Design one specific, valuable non-fiction e-book based on the chosen product
idea below. Readers should finish it able to do something useful, not just
know more.

{idea_lines}
Target country: {country}
Currency: {currency}

The plan must:
- Solve a real and clearly defined problem for a specific audience.
- Offer practical knowledge worth paying a small price for.
- Work without claiming facts, statistics, prices or policies that were not
  supplied.
- Give the reader a realistic, doable outcome.

Avoid vague subjects and generic self-help topics.
"""
    else:
        details = f"""
The user has selected the book topic and audience.

EXACT TOPIC:
{topic}

EXACT TARGET AUDIENCE:
{audience}

COUNTRY:
{country}

CURRENCY:
{currency}

ADDITIONAL REQUIREMENTS:
{requirements or "None"}

You MUST respect the user's selected topic and audience.
Do not replace them with unrelated subjects.
"""

    return f"""
You are a professional non-fiction book strategist, educational writer and
publishing editor.

Your task is to design a valuable e-book that readers would genuinely find
useful and worth purchasing.

BOOK DETAILS:

{details}

BOOK PLANNING REQUIREMENTS:

1. Create a specific, appealing and honest book title.
2. Explain the practical value of the book.
3. Identify the reader's main problem.
4. Define a realistic outcome for the reader.
5. Create exactly {chapter_count} meaningful chapters.
6. Arrange chapters in a logical learning progression.
7. Give every chapter a different purpose.
8. Avoid repeating the same information across chapters.
9. Make the book sufficiently detailed to solve its subject.
10. Never invent statistics, prices, research or policies.

MOST IMPORTANT: CREATE A DETAILED PLAN FOR EVERY CHAPTER.

Each chapter plan must contain:
- title: Exact chapter title.
- objective: What the reader should understand or achieve.
- key_points: Three or four important subjects to explain. The finished chapter
  is short (250-300 words), so keep the plan focused.
- example: A practical example that makes the subject clear.
- practical_steps: Three actions the reader can follow.
- exercise: A useful exercise for the reader.
- takeaway: The most important lesson from the chapter.

CHAPTER PROGRESSION:

The chapters must work together as one complete book. Early chapters establish
knowledge and understanding. Middle chapters develop practical skills. Later
chapters apply that knowledge to real situations.

Do not create artificial chapters just to reach the requested number.

OUTPUT FORMAT:

Return ONLY valid JSON using exactly this structure:

{{
    "title": "Professional and specific book title",
    "subtitle": "Clear and useful subtitle",
    "topic": "Book topic",
    "audience": "Target audience",
    "reader_problem": "Specific problem being solved",
    "promise": "Realistic reader outcome",
    "chapters": [
        "Chapter title 1",
        "Chapter title 2"
    ],
    "chapter_plans": [
        {{
            "title": "Chapter title 1",
            "objective": "What the reader will learn",
            "key_points": [
                "Important subject 1",
                "Important subject 2",
                "Important subject 3"
            ],
            "example": "A useful practical example",
            "practical_steps": [
                "Action 1",
                "Action 2",
                "Action 3"
            ],
            "exercise": "An exercise for the reader",
            "takeaway": "The main lesson"
        }}
    ]
}}

IMPORTANT VALIDATION RULES:

- Create exactly {chapter_count} chapter titles.
- Create exactly {chapter_count} chapter plans.
- Each chapter plan title must exactly match its chapter title.
- Every chapter needs meaningful and specific information.
- Never use placeholder text.
- Do not write generic descriptions.
- Do not invent facts to make a chapter appear informative.

Return only the JSON object.
"""


def _validate_and_normalize_brief(
    brief: dict[str, Any],
    chapter_count: int,
    mode: str,
    topic: str,
    audience: str,
    country: str,
    currency: str,
) -> dict[str, Any]:

    required = [
        "title",
        "subtitle",
        "topic",
        "audience",
        "reader_problem",
        "promise",
        "chapters",
        "chapter_plans",
    ]

    for key in required:
        if key not in brief:
            raise ValueError(f"The book plan is missing: {key}")

    for key in ["title", "subtitle", "topic", "audience", "reader_problem", "promise"]:
        if not isinstance(brief[key], str) or not brief[key].strip():
            raise ValueError(f"The book plan field '{key}' is invalid.")
        brief[key] = brief[key].strip()
        if is_placeholder(brief[key]):
            raise ValueError(f"The AI generated placeholder text for '{key}'.")

    if not isinstance(brief["chapters"], list):
        raise ValueError("Invalid chapter list.")
    if not isinstance(brief["chapter_plans"], list):
        raise ValueError("Invalid chapter plans.")

    chapters: list[str] = []
    for chapter in brief["chapters"]:
        if not isinstance(chapter, str):
            raise ValueError("Invalid chapter title.")
        chapter = chapter.strip()
        if is_placeholder(chapter):
            raise ValueError("A placeholder chapter title was generated.")
        chapters.append(chapter)

    if len(chapters) != chapter_count:
        raise ValueError("The AI generated an incorrect number of chapters.")

    plans = brief["chapter_plans"]
    if len(plans) != chapter_count:
        raise ValueError("The AI generated an incorrect number of chapter plans.")

    for plan in plans:
        if not isinstance(plan, dict):
            raise ValueError("Invalid chapter plan.")

    # Align plans to chapters by title, so a shuffled order is still accepted.
    remaining = list(plans)
    ordered: list[dict[str, Any]] = []

    for chapter in chapters:
        key = normalize_title(chapter)
        match = next(
            (plan for plan in remaining if normalize_title(plan.get("title", "")) == key),
            None,
        )
        if match is None:
            raise ValueError(
                f"Chapter plan titles do not match chapter titles (looking for '{chapter}')."
            )
        remaining.remove(match)
        ordered.append(match)

    for index, plan in enumerate(ordered, start=1):
        plan["title"] = chapters[index - 1]

        for key in ["objective", "example", "exercise", "takeaway"]:
            if not isinstance(plan.get(key), str) or not plan[key].strip():
                raise ValueError(f"Chapter {index} has an incomplete {key}.")
            plan[key] = plan[key].strip()

        for key in ["key_points", "practical_steps"]:
            value = plan.get(key)
            if not isinstance(value, list) or not value:
                raise ValueError(f"Chapter {index} has incomplete {key}.")
            cleaned = [str(item).strip() for item in value if str(item).strip()]
            if not cleaned:
                raise ValueError(f"Chapter {index} has incomplete {key}.")
            plan[key] = cleaned

    brief["chapters"] = chapters
    brief["chapter_plans"] = ordered

    if mode == "Manual":
        brief["topic"] = topic
        brief["audience"] = audience

    brief["country"] = country
    brief["currency"] = currency

    return brief


def create_product_brief(
    mode: str,
    topic: str,
    audience: str,
    country: str,
    currency: str,
    requirements: str,
    chapter_count: int,
    auto_idea: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Plan the book, validating strictly and retrying until the plan is valid.

    In Automatic mode the idea comes from ``auto_idea`` when the Create page
    already picked one for this run, otherwise it is chosen now: a fresh idea
    built around the user's topic hint if they typed one, or a random unused
    idea from the curated bank. The model then plans around that idea instead
    of inventing a vague one.
    """

    idea: dict[str, Any] | None = None
    if mode == "Automatic":
        idea = (
            dict(auto_idea)
            if isinstance(auto_idea, dict) and auto_idea
            else choose_automatic_idea()
        )
        if idea.get("hint"):
            topic = idea["hint"]
            audience = ""
        else:
            topic = idea["topic"]
            audience = idea["audience"]

    prompt = _build_brief_prompt(
        mode,
        topic,
        audience,
        country,
        currency,
        requirements,
        chapter_count,
        idea=idea,
    )
    budget = _brief_token_budget(chapter_count)
    last_error: Exception | None = None

    for attempt in range(1, BRIEF_ATTEMPTS + 1):
        try:
            raw = ask_ai(
                prompt,
                temperature=0.25,
                num_predict=budget,
                response_format="json",
            )
            brief = parse_json_object(raw)
            brief = _validate_and_normalize_brief(
                brief,
                chapter_count,
                mode,
                topic,
                audience,
                country,
                currency,
            )
            if idea and idea.get("hint"):
                # Built around the user's own topic hint: keep the specific
                # topic the plan produced, but mark it as not a bank idea.
                brief["idea_key"] = ""
            elif idea:
                # Keep the chosen idea as the book's identity so later steps
                # (toolkit, verified resources) match what was planned.
                brief["topic"] = idea["topic"]
                brief["audience"] = idea["audience"]
                brief["idea_key"] = idea["key"]
            return brief
        except (ValueError, RuntimeError) as exc:
            if _is_quota_error(exc):
                raise
            last_error = exc
            prompt += (
                "\n\nCORRECTION REQUIRED: Your previous reply was rejected "
                f"because: {exc}\nReturn a corrected JSON object that fixes "
                "this problem and follows every rule exactly."
            )

    raise ValueError(
        f"Could not create a valid book plan after {BRIEF_ATTEMPTS} attempts. "
        f"Reason: {last_error}"
    )


# =========================================================
# GENERATE CHAPTERS
# =========================================================

def generate_chapter(
    brief: dict[str, Any],
    chapter_title: str,
    chapter_number: int,
    total_chapters: int,
    requirements: str,
) -> str:

    chapter_plan = brief["chapter_plans"][chapter_number - 1]

    if normalize_title(chapter_plan.get("title", "")) != normalize_title(chapter_title):
        raise ValueError("The chapter title does not match its detailed plan.")

    key_points = chapter_plan.get("key_points", [])

    # Collect other chapter plans to prevent repetition. Titles and objectives
    # are enough to avoid overlap; sending full key-point lists for every other
    # chapter makes each request far more expensive to read on a CPU-only model.
    other_plans = []
    for index, plan in enumerate(brief["chapter_plans"], start=1):
        if index != chapter_number:
            other_plans.append(
                f"Chapter {index}: {plan['title']} - {plan['objective']}"
            )
    other_chapters = "\n".join(other_plans)

    # Detect children's books separately.
    book_details = (brief["topic"] + " " + brief["audience"]).lower()
    is_children_book = any(
        word in book_details
        for word in [
            "toddler",
            "children aged",
            "kids",
            "storybook",
            "picture book",
            "baby",
            "ages 2",
            "ages 3",
            "ages 4",
        ]
    )

    if is_children_book:
        detailed_plan = json.dumps(chapter_plan, ensure_ascii=False, indent=2)
        planned_exercise_block = (
            "PLANNED EXERCISE:\n" + chapter_plan["exercise"]
        )
        section_specs = [
            (
                "Complete story",
                """
Write one complete, age-appropriate children's story.

Include:
- A simple beginning.
- An engaging event or problem.
- A gentle solution.
- A happy or reassuring ending.
- Simple vocabulary and natural dialogue.
- Appropriate sounds and playful interaction.
- The lesson from the story.

Keep the story coherent and suitable for the stated age.
Do not write an academic textbook-style chapter.
""",
                key_points,
                CHILDREN_STORY_TOKENS,
            )
        ]
    else:
        # Short chapters cover fewer points. Sending the full plan (practical
        # steps plus an exercise plus a long key-point list) made the model
        # write 400+ words, or drop the ending when trimmed.
        detailed_plan = json.dumps(
            {
                "objective": chapter_plan["objective"],
                "key_points": key_points[:4],
                "example": chapter_plan["example"],
                "takeaway": chapter_plan["takeaway"],
            },
            ensure_ascii=False,
            indent=2,
        )
        planned_exercise_block = (
            "PLANNED PRACTICE EXERCISE FOR THE READER:\n"
            + chapter_plan["exercise"]
        )

        # One request per chapter, written to a strict length. Splitting a
        # 250-300 word chapter into four sections made the model pad, drift
        # into later chapters and produce far more text than needed.
        section_specs = [
            (
                "The complete chapter",
                """
Write the ENTIRE chapter in 250 to 300 words (about 275 words is ideal).
Never write more than 300 words. Cover only the most important points.

Use this shape and keep every part brief:
- An introduction of two or three sentences that says why this matters.
- A short Markdown heading (##) and a numbered or bulleted list of three or
  four points. One or two sentences per point is enough.
- One short fictional example, clearly labelled "**Example (fictional):**" (two
  or three sentences). Say in the example that it is made up. Complete the
  example: if it uses STAR, give Situation, Task, Action and Result. An example
  shows what a document or answer looks like; never say the person got an
  interview, job or offer because of it.
- A single line starting with "**Practice exercise:**" that turns the planned
  exercise above into ONE concrete task the reader can do now (one sentence,
  about 12 to 22 words). It must ask the reader to produce, list, compare or
  prepare something using this chapter's steps. Never write only "think about"
  or "reflect on" the topic.
- A final single line starting with "**Chapter takeaway:**" that sums up the
  chapter. Stop right after it.

Do not add any other headings or sections.

Rules:
- Write ONLY this chapter. Do not write anything that belongs to another chapter.
- Write for a reader. Never mention a brief, plan, outline, prompt, excerpt,
  assignment, course, facilitator, deadline or submission.
- Do not tell the reader to submit, upload or email anything.
- Use plain prose, headings and lists only. No tables. No code blocks.
- Write in English only. Do not use emojis or non-English scripts.
- Do not use percentage figures, money figures or survey results anywhere,
  even inside the fictional example. Describe outcomes in words instead.
- Do not quote statistics, surveys, salary figures or named sources. Never
  present invented results as real achievements.
- Do not invent real people, companies, apps, prices or results. Use
  [bracketed] placeholders such as [Company], [University], [email] and
  [phone] instead of sample names or contact details. Never name a real
  university, bank, company, government department, commission, newspaper, TV
  channel or organisation (such as LUMS, NUST, HBL, Telenor, PPSC, FPSC, NTS
  or The News) in the example. Never write an invented brand or service name
  outside brackets (not "PakJob" or "CareerLink"); write "job portals" or
  [Job Portal] instead.
- Never give a web address or domain, and never describe the menus, tabs or
  buttons of a real website (not "click the Current Vacancies tab"). Write
  "official government websites", "job portals" or [Website] instead.
- Do not include letter or email templates ("Dear ...") in the chapter; the
  Toolkit appendix already provides them. Describe a letter in one sentence.
- Never say how many people apply for a role or how common something is
  (avoid "hundreds of graduates", "thousands of", "most employers").
- Avoid absolute claims about employers, people or official processes, such
  as "all employers", "always", "never", "only", "no exceptions" or
  "automatic rejection".
- Do not add a word count. Do not repeat the chapter title.
""",
                key_points,
                SHORT_CHAPTER_TOKENS,
            ),
        ]

    generated_sections: list[str] = []

    for section_number, (
        section_name,
        section_instructions,
        section_points,
        token_budget,
    ) in enumerate(section_specs, start=1):

        previous_sections = "\n\n".join(generated_sections)
        # A short tail is enough to keep continuity without re-reading
        # thousands of characters on every request.
        previous_excerpt = previous_sections[-1200:]

        if len(section_specs) == 1:
            request_line = "Write the complete chapter described below."
        else:
            request_line = (
                f"Write SECTION {section_number} OF {len(section_specs)} "
                "of the chapter."
            )

        prompt = f"""
You are a professional non-fiction author and publishing editor.

{request_line}

BOOK:
Title: {brief['title']}
Topic: {brief['topic']}
Audience: {brief['audience']}
Country: {brief.get('country', 'Not specified')}
Currency: {brief.get('currency', 'Not specified')}
Reader problem: {brief['reader_problem']}

CHAPTER:
{chapter_title} (chapter {chapter_number} of {total_chapters})

CHAPTER OBJECTIVE:
{chapter_plan['objective']}

COMPLETE CHAPTER PLAN:
{detailed_plan}

OTHER CHAPTERS (do not repeat this material):
{other_chapters or "There are no other chapters."}

IMPORTANT POINTS FOR THIS SECTION:
{json.dumps(section_points, ensure_ascii=False)}

PLANNED EXAMPLE:
{chapter_plan['example']}

{planned_exercise_block}

PLANNED TAKEAWAY:
{chapter_plan['takeaway']}

SECTION NAME:
{section_name}

SECTION INSTRUCTIONS:
{section_instructions}

PREVIOUSLY WRITTEN SECTIONS:
{previous_excerpt or "This is the first section."}

WRITING RULES:

1. Teach the subject, not superficial advice. Explain WHY and HOW, not just WHAT.
2. Be specific and useful. Define unfamiliar terms.
3. Avoid repetition and do not repeat material already covered.
4. Follow the chapter plan.
5. Do not invent statistics, surveys, research, prices, salaries, policies,
   services, apps or resources. Do not attribute claims to named sources.
6. Label hypothetical examples clearly. Never promise guaranteed results.
7. Use the selected country's context. Match the target audience.
8. Do not include internal AI reasoning.
9. Write for a reader, never about this task. Do not mention a brief, plan,
   outline, prompt, excerpt, assignment, course, teacher, facilitator, deadline
   or submission. Do not ask the reader to submit, upload or email anything.
10. Write only the requested part. Do not write another chapter's content.

ADDITIONAL USER REQUIREMENTS:
{requirements or "None"}

FORMAT:

- Use Markdown headings.
- Numbered or bulleted lists for actions.
- Keep paragraphs readable.
- Write only this part. Do not repeat the chapter title.
- Do not add a word count. Complete your sentences.
- No tables and no code blocks.

Return only the finished text.
"""

        part = ask_ai(prompt, temperature=0.4, num_predict=token_budget)
        part = clean_ai_output(part).strip()

        if not part:
            raise RuntimeError(
                f"Chapter {chapter_number}, section {section_number} was empty."
            )

        lower_part = part.lower()
        if "<think" in lower_part or "</think" in lower_part:
            raise RuntimeError(
                f"Chapter {chapter_number}, section {section_number} contains "
                "internal AI text."
            )
        if "as an ai language model" in lower_part:
            raise RuntimeError(
                f"Chapter {chapter_number}, section {section_number} contains "
                "unwanted AI text."
            )

        # Safety net: finish any section that stopped mid-sentence or hit the
        # provider's token limit mid-thought.
        part = _ensure_complete(
            part,
            temperature=0.3,
            num_predict=max(1200, token_budget // 2),
            label=f"chapter {chapter_number} section {section_number}",
        )

        generated_sections.append(part)

    content = "\n\n".join(generated_sections).strip()

    # Remove duplicate chapter headings.
    lines = content.splitlines()
    while lines:
        first_index = next(
            (index for index, line in enumerate(lines) if line.strip()),
            None,
        )
        if first_index is None:
            break

        first_line = lines[first_index].strip()
        first_line = re.sub(r"^#{1,6}\s*", "", first_line)
        first_line = re.sub(r"^\*{1,2}(.+?)\*{1,2}$", r"\1", first_line)
        first_line = re.sub(
            rf"^Chapter\s+{chapter_number}\s*[:.\-]\s*",
            "",
            first_line,
            flags=re.IGNORECASE,
        )

        normalized_line = first_line.rstrip(":").strip().casefold()
        if normalized_line == chapter_title.casefold():
            lines.pop(first_index)
        else:
            break

    content = "\n".join(lines).strip()

    # Remove AI-generated word counts.
    content = re.sub(
        r"(?im)^\s*[\(\[]?\s*word\s+count\s*:?\s*\d+\s*(?:words?)?\s*[\)\]]?\s*$",
        "",
        content,
    ).strip()

    content = _ensure_complete(
        content,
        temperature=0.3,
        num_predict=600 if not is_children_book else 1400,
        label=f"chapter {chapter_number}",
    )

    if not content:
        raise RuntimeError(f"Chapter {chapter_number} was empty.")

    if not is_children_book:
        def short_chapter_problems(value: str) -> int:
            """How far a draft is from a complete 250-300 word chapter."""
            words = count_words(value)
            score = max(0, SHORT_CHAPTER_TARGET_MIN_WORDS - words)
            score += max(0, words - SHORT_CHAPTER_MAX_WORDS)
            if not _split_takeaway(value)[1]:
                score += 60
            has_exercise, exercise_text = extract_exercise_block(value)
            if not has_exercise or len(exercise_text.split()) < 6:
                score += 50
            # A STAR example that stops after Task leaves the reader without
            # the method's payoff; ask for a rewrite as if it were incomplete.
            if _star_example_incomplete(value):
                score += 80
            return score

        # Models often miss the word window or drop the closing takeaway
        # (trying to count words, or writing too much and losing the end).
        # Ask for a rewrite at the right length, at most twice, and keep the
        # rewrite only when it is closer to a complete chapter.
        for _attempt in range(2):
            problems = short_chapter_problems(content)
            if problems == 0:
                break

            word_count = count_words(content)
            rewritten = _rewrite_short_chapter(
                content, chapter_title, word_count, requirements
            )
            if not rewritten:
                break
            if short_chapter_problems(rewritten) < problems:
                content = rewritten

        # Hard ceiling, keeping the closing takeaway.
        content = _trim_to_word_limit(content, SHORT_CHAPTER_MAX_WORDS)

    word_count = count_words(content)
    minimum_words = 100 if is_children_book else SHORT_CHAPTER_MIN_WORDS

    if word_count < minimum_words:
        raise RuntimeError(
            f"Chapter {chapter_number} appears incomplete. "
            f"Only {word_count} words were generated."
        )

    return content


# =========================================================
# PRACTICAL TOOLKIT APPENDIX
# =========================================================

def _resources_for_brief(brief: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return the checked resource list that fits this book, or [].

    Only Pakistan job-search books get the list, because that is the list that
    was verified. Other books get no links rather than unchecked ones.
    """

    if not _is_job_application_book(brief):
        return []
    country = str(brief.get("country", "")).strip().lower()
    if country != "pakistan":
        return []
    return VERIFIED_RESOURCES.get("Pakistan", [])


_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s)\]>]+"
    r"|\b(?:[a-z0-9-]+\.)+(?:com|pk|org|net|edu|gov|io)\b(?:/[^\s)\]>]*)?",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def _strip_links(text: str) -> str:
    """Remove web addresses and emails a model may have written.

    The only links in the PDF are the verified ones, added by the app. A
    generated address is very likely invented, so it becomes a placeholder
    ("[Website]", "[LinkedIn URL]" or "[Email]"). Deleting it outright left
    broken sentences such as "She visits and finds a job ad".
    """

    def replace_url(match: re.Match[str]) -> str:
        if "linkedin.com" in match.group(0).lower():
            return "[LinkedIn URL]"
        return "[Website]"

    text = _EMAIL_RE.sub("[Email]", text)
    text = _URL_RE.sub(replace_url, text)

    # Tidy placeholders that held something removed above:
    # "[Email: [Email]]" -> "[Email]", "[LinkedIn: [LinkedIn URL]]" -> "[LinkedIn URL]".
    text = re.sub(
        r"\[\s*[A-Za-z ]{2,20}\s*:\s*(\[[^\]]{1,30}\])\s*\]", r"\1", text
    )
    text = re.sub(r"\[\s*([A-Za-z ]{2,20})\s*:\s*\]", r"[\1]", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" +([.,;:!?])", r"\1", text)
    text = re.sub(r"\[\s+|\s+\]", lambda m: m.group(0).strip(), text)
    return text


def _toolkit_missing_sections(
    toolkit: str,
    plan: dict[str, Any] | None = None,
) -> list[tuple[str, str]]:
    """Return (key, description) for required sections that are absent."""

    plan = plan or TOOLKIT_PLANS["job"]
    missing: list[tuple[str, str]] = []
    headings = "\n".join(
        line for line in toolkit.splitlines()
        if re.match(r"^\s*#{1,6}\s+", line)
    )
    for key, pattern, description in plan["sections"]:
        if not re.search(pattern, headings, flags=re.IGNORECASE):
            missing.append((key, description))
    return missing


def _toolkit_problems(
    toolkit: str,
    plan: dict[str, Any] | None = None,
) -> int:
    """Lower is better: how far a toolkit draft is from being complete."""

    plan = plan or TOOLKIT_PLANS["job"]
    missing_sections = _toolkit_missing_sections(toolkit, plan)
    problems = len(missing_sections) * 100
    words = count_words(toolkit)
    problems += max(0, TOOLKIT_MIN_WORDS - words)
    problems += max(0, words - TOOLKIT_MAX_WORDS)
    questions = len(re.findall(r"(?m)^\s*\d+[.)]\s+\S", toolkit))
    problems += max(0, int(plan["questions"]) - questions) * 3
    checklist = len(_TOOLKIT_ITEM_RE.findall(toolkit))
    problems += max(0, 10 - checklist) * 3
    problems += 20 if missing_sections else 0
    return problems


def _toolkit_prompt(
    brief: dict[str, Any],
    chapters: list[tuple[str, str]],
    requirements: str,
    plan: dict[str, Any],
) -> str:
    """Build the toolkit writing prompt for a job book or a generic book."""

    chapter_preview = "\n\n".join(
        f"Chapter {index}: {title}\n{text[:700]}"
        for index, (title, text) in enumerate(chapters, start=1)
    )

    if plan is TOOLKIT_PLANS["job"]:
        word_target = (
            "It gives the reader ready-to-use materials to copy, adapt and "
            "practise with. Write about 900 to 1,200 words in total."
        )
        count = int(plan["questions"])
        sections = f"""Use EXACTLY these five second-level Markdown headings (## ...), in this order,
and no other headings:

## Sample CV (fictional example)
A complete, ready-to-adapt CV for a fictional graduate. The first line of the
section must be:
"*(Fictional example. The name, employers and figures are invented to show the
layout. Replace them with your own details.)*"
Include every part a real one-page CV needs: name and contact line, professional
summary, education, projects, internship or work experience, skills, and
extracurricular activities. Use [square brackets] for details the reader must
replace (phone, email, city, university). NEVER name a real university, bank,
company or organisation (not LUMS, NUST, FAST, IBA, HBL, Telenor or any
other): write [University], [Employer], [Company] instead. For the fictional
person use a common made-up name, never a public figure's name.

## Sample Cover Letter (fictional example)
A complete three-paragraph cover letter of about 150-200 words for the same
fictional person applying for a [Role] at [Company]. The first line must say
it is a fictional example. Use [square brackets] for replaceable details. Refer
to "[a recent company project]" rather than inventing company news or
announcements.

## Fill-in Templates
Three or four short reusable templates: for example a CV bullet formula, a
cover-letter opening and closing, a follow-up email after an interview, and a
short networking message. Each is one to three lines with [placeholders].

## Interview Practice Questions
{count} questions a graduate is likely to be asked, numbered 1 to {count}, mixing
behavioural, motivation and role-specific questions. After each question write
one short model answer outline (one or two sentences, or a brief STAR sketch)
the reader can adapt.

## Final Application Checklist
A checklist of 10 to 14 items written as Markdown task boxes, one per line,
like "- [ ] Item". Cover the whole journey: before applying, before sending
the application, before the interview, and after the interview.
"""
    else:
        count = int(plan["questions"])
        word_target = (
            "It gives the reader ready-to-use materials that turn the chapters "
            "into action: checklists, worksheets, worked examples, practice "
            "questions and key terms. Write about 900 to 1,200 words in total."
        )
        sections = f"""Use EXACTLY these five second-level Markdown headings (## ...), in this order,
and no other headings:

## Quick-Start Checklist
A checklist of 10 to 14 items written as Markdown task boxes, one per line,
like "- [ ] Item". It should list the first concrete actions a reader takes,
in the order they should take them.

## Fill-in Templates and Worksheets
Three or four short reusable templates or worksheets the reader can copy for
their own situation, for example a planning sheet, a simple tracking table
written as a list, a message or email they can adapt, and a short review sheet.
Each is a few lines with [square brackets] for details the reader replaces.

## Worked Examples (fictional)
Two or three short worked examples that walk through a realistic situation
step by step. Each starts on its own line with "**Example (fictional):**" and
states that the names and figures are invented. Show the reasoning, not just
the answer, and never present invented results as typical outcomes. Never name
a real company, bank, school, website or organisation; write [Company],
[School] or [Organisation] instead.

## Practice Questions
{count} practice questions, numbered 1 to {count}, that make the reader apply the
chapters to their own situation. After each question write one short model
answer outline (one or two sentences) the reader can adapt.

## Key Terms
A short list of six to ten key terms used in the book, each with a one-sentence
plain-English definition a beginner can follow.
"""

    rules = f"""RULES:
- These are fictional samples: say so where asked. Never present sample
  figures or results as real facts. Never use a real person's name, or a real
  university, bank, company, brand, government department, commission,
  newspaper or organisation (for example LUMS, NUST, FAST, IBA, HBL, Meezan
  Bank, Telenor, Unilever, Daraz, PPSC, FPSC, NTS, The News): write
  [University], [Company], [Bank] or [Organisation] in their place.
- Do not include any real web address, email address, phone number or QR code.
  In the samples write placeholders instead: [Email], [Phone], [Website]. Do
  not describe the menus, tabs or buttons of a specific website.
- Do not claim what an official process always does ("automatic rejection",
  "no exceptions are made") or use sweeping instructions like "never rely on".
- Do not quote statistics, surveys, salary figures or named sources.
- Write for a reader. Never mention a brief, plan, outline, prompt, excerpt,
  assignment, course, facilitator, deadline or submission.
- Use plain prose, headings and lists only. No tables. No code blocks.
- Write in English only. No emojis or non-English scripts.
- Do not repeat chapter sentences word for word. Do not add a word count.
- Keep the samples consistent with each other (same fictional person or
  situation throughout).

ADDITIONAL USER REQUIREMENTS:
{requirements or "None"}

Return only the finished toolkit.
"""

    return f"""You are a professional non-fiction author and publishing editor.

Write the PRACTICAL TOOLKIT appendix for the e-book below. {word_target}

BOOK:
Title: {brief['title']}
Topic: {brief['topic']}
Audience: {brief['audience']}
Country: {brief.get('country', 'Not specified')}
Reader problem: {brief['reader_problem']}

WHAT THE CHAPTERS COVER:
{chapter_preview}

{sections}

{rules}"""


def generate_toolkit(
    brief: dict[str, Any],
    chapters: list[tuple[str, str]],
    requirements: str,
    status: Any = None,
) -> str:
    """Write the practical appendix that makes the book usable at a desk.

    Job-application books get sample CV, cover letter, templates, interview
    questions and a checklist. Every other non-children book gets a toolkit
    shaped around its own topic. The draft is scored and retried until it is
    complete, so a thin or missing section never reaches the PDF.
    """

    plan = _toolkit_plan(brief)
    prompt = _toolkit_prompt(brief, chapters, requirements, plan)

    best = ""
    best_problems = 10 ** 9
    attempt_prompt = prompt

    for attempt in range(1, TOOLKIT_ATTEMPTS + 1):
        try:
            draft = ask_ai(
                attempt_prompt,
                temperature=0.4,
                num_predict=TOOLKIT_TOKENS,
            )
        except RuntimeError as exc:
            if _is_quota_error(exc):
                raise
            if status is not None:
                status.write(f"Toolkit attempt {attempt} failed: {exc}")
            continue

        draft = clean_ai_output(draft).strip()
        if not draft:
            continue

        draft = _ensure_complete(
            draft,
            temperature=0.3,
            num_predict=1400,
            label="practical toolkit",
        )
        draft = _strip_links(draft).strip()
        draft = _trim_to_word_limit(draft, TOOLKIT_MAX_WORDS)

        problems = _toolkit_problems(draft, plan)
        if problems < best_problems:
            best, best_problems = draft, problems
        if problems == 0:
            break

        missing = _toolkit_missing_sections(draft, plan)
        notes: list[str] = []
        if missing:
            notes.append(
                "Your previous attempt was missing these required sections: "
                + "; ".join(description for _, description in missing)
                + ". Include all five headings exactly as specified."
            )
        questions = len(re.findall(r"(?m)^\s*\d+[.)]\s+\S", draft))
        if questions < int(plan["questions"]):
            notes.append(
                f"It had only {questions} numbered questions; write "
                f"{plan['questions']} with a short model answer each."
            )
        if len(_TOOLKIT_ITEM_RE.findall(draft)) < 10:
            notes.append(
                "Its checklist had fewer than 10 task-box items; write 10 to 14."
            )
        if notes:
            attempt_prompt = prompt + "\n\nCORRECTION REQUIRED:\n" + "\n".join(
                f"- {note}" for note in notes
            )

    return best


# =========================================================
# AUTOMATIC MATHEMATICAL CHECKER
# =========================================================

def check_arithmetic(chapters: list[tuple[str, str]]) -> list[dict[str, Any]]:

    issues: list[dict[str, Any]] = []
    number = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    pattern = re.compile(
        rf"(?P<a>{number})\s+(?P<op>[+\-×÷*/])\s+"
        rf"(?P<b>{number})\s*=\s*(?P<c>{number})"
    )

    operations = {
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b,
        "*": lambda a, b: a * b,
        "×": lambda a, b: a * b,
        "/": lambda a, b: a / b,
        "÷": lambda a, b: a / b,
    }

    for chapter_index, (title, content) in enumerate(chapters, start=1):
        for match in pattern.finditer(content):
            try:
                a = Decimal(match.group("a").replace(",", ""))
                b = Decimal(match.group("b").replace(",", ""))
                actual = Decimal(match.group("c").replace(",", ""))
                operator = match.group("op")

                if operator in ["/", "÷"] and b == 0:
                    continue

                expected = operations[operator](a, b)
            except (InvalidOperation, ZeroDivisionError):
                continue

            if abs(expected - actual) > Decimal("0.01"):
                issues.append({
                    "chapter": chapter_index,
                    "chapter_title": title,
                    "severity": "HIGH",
                    "category": "math_error",
                    "quote": match.group(0),
                    "reason": (
                        f"Incorrect calculation. "
                        f"The correct answer is {expected:,.2f}."
                    ),
                    "suggestion": (
                        "Correct the calculation and update the surrounding explanation."
                    ),
                })

    return issues


# =========================================================
# COUNTRY-SPECIFIC CHECKER
# =========================================================

def check_country_references(
    brief: dict[str, Any],
    chapters: list[tuple[str, str]],
) -> list[dict[str, Any]]:

    issues: list[dict[str, Any]] = []
    country = str(brief.get("country", "")).strip().lower()
    all_content = "\n".join(text for _, text in chapters)

    # These names came up in earlier Pakistan-focused drafts. Flag them for
    # verification rather than claiming they are fake.
    questionable_names = ["zomato pay", "paytm", "phonepe", "momo", "zomato"]

    if country == "pakistan":
        for name in questionable_names:
            if name in all_content.lower():
                issues.append({
                    "chapter": 0,
                    "chapter_title": "Multiple chapters",
                    "severity": "MEDIUM",
                    "category": "country_relevance",
                    "quote": name,
                    "reason": (
                        f"The service '{name}' was mentioned in a Pakistan-focused "
                        "book but its local relevance has not been established."
                    ),
                    "suggestion": (
                        "Remove the recommendation or provide a reliable source "
                        "confirming its relevance to Pakistan."
                    ),
                })

    # Flag promises of external resources that may not exist.
    resource_pattern = re.compile(
        r"(?:download|visit|access|go to)\b"
        r".{0,90}\b(?:website|template|spreadsheet|resource)\b",
        re.IGNORECASE,
    )

    for chapter_index, (title, content) in enumerate(chapters, start=1):
        for match in resource_pattern.finditer(content):
            issues.append({
                "chapter": chapter_index,
                "chapter_title": title,
                "severity": "MEDIUM",
                "category": "unprovided_resource",
                "quote": match.group(0),
                "reason": (
                    "The chapter refers to an external resource. "
                    "The factory has not created or verified it."
                ),
                "suggestion": (
                    "Create and supply the resource, or remove the promise "
                    "from the chapter."
                ),
            })

    return issues


# =========================================================
# REPETITION AND TOOLKIT CHECKS
# =========================================================

def _content_sentences(text: str) -> list[str]:
    """Normalised sentences long enough that a repeat is noticeable."""

    cleaned = re.sub(r"[#*_`>\[\]()|]", " ", text)
    sentences: list[str] = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", cleaned):
        words = re.findall(r"[A-Za-z0-9']+", part.lower())
        if len(words) >= 7:
            sentences.append(" ".join(words))
    return sentences


def check_repetition(
    chapters: list[tuple[str, str]],
    toolkit: str = "",
) -> list[dict[str, Any]]:
    """Flag sentences repeated across chapters and phrases repeated inside one."""

    issues: list[dict[str, Any]] = []

    # Whole sentences reused in more than one chapter.
    seen: dict[str, list[tuple[int, str]]] = {}
    for index, (title, text) in enumerate(chapters, start=1):
        for sentence in set(_content_sentences(text)):
            seen.setdefault(sentence, []).append((index, title))

    for sentence, places in seen.items():
        if len(places) < 2:
            continue
        chapter_number, chapter_title = places[1]
        numbers = ", ".join(str(number) for number, _ in places)
        issues.append({
            "chapter": chapter_number,
            "chapter_title": chapter_title,
            "severity": "LOW",
            "category": "repeated_wording",
            "quote": sentence[:160],
            "reason": f"The same sentence appears in chapters {numbers}.",
            "suggestion": "Say it once, in the chapter where it matters most.",
        })

    # The same six-word phrase used twice or more inside one chapter.
    for index, (title, text) in enumerate(chapters, start=1):
        words = re.findall(r"[A-Za-z0-9']+", text.lower())
        counts: dict[str, int] = {}
        for position in range(len(words) - 5):
            phrase = " ".join(words[position:position + 6])
            counts[phrase] = counts.get(phrase, 0) + 1

        duplicated = sorted(
            (phrase for phrase, count in counts.items() if count >= 2),
            key=len,
            reverse=True,
        )
        reported: list[str] = []
        for phrase in duplicated:
            if any(phrase in longer for longer in reported):
                continue
            reported.append(phrase)
        for phrase in reported[:3]:
            issues.append({
                "chapter": index,
                "chapter_title": title,
                "severity": "LOW",
                "category": "repetitive_wording",
                "quote": phrase,
                "reason": "This wording is repeated inside the chapter.",
                "suggestion": "Vary the wording or cut the repeated sentence.",
            })

    # The toolkit quoting a chapter sentence word for word.
    if toolkit:
        chapter_sentences: set[str] = set()
        for _, text in chapters:
            chapter_sentences.update(_content_sentences(text))
        for sentence in _content_sentences(toolkit):
            if sentence in chapter_sentences:
                issues.append({
                    "chapter": 0,
                    "chapter_title": "Practical toolkit",
                    "severity": "LOW",
                    "category": "repeated_wording",
                    "quote": sentence[:160],
                    "reason": (
                        "The toolkit repeats a sentence from a chapter word "
                        "for word."
                    ),
                    "suggestion": (
                        "Rephrase it for the toolkit, or leave the "
                        "explanation in the chapter."
                    ),
                })
                break

    return issues


_TOOLKIT_META_PATTERNS = [
    r"\bthe brief\b",
    r"\bplanned (?:example|excerpt|plan)\b",
    r"\bcourse facilitator\b",
    r"\bfacilitator\b",
    r"\bassignment portal\b",
    r"\bzip file\b",
    r"\bexample\.com\b",
    r"\bthis (?:section|chapter)'s instructions\b",
]


def review_toolkit(
    toolkit: str,
    brief: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Rule-based checks for the practical toolkit appendix."""

    plan = _toolkit_plan(brief)
    issues: list[dict[str, Any]] = []
    title = "Practical toolkit"

    def add(
        severity: str,
        category: str,
        reason: str,
        suggestion: str,
        quote: str = "",
    ) -> None:
        issues.append({
            "chapter": 0,
            "chapter_title": title,
            "severity": severity,
            "category": category,
            "quote": quote,
            "reason": reason,
            "suggestion": suggestion,
        })

    for _, description in _toolkit_missing_sections(toolkit, plan):
        add(
            "MEDIUM",
            "toolkit_missing_section",
            f"The toolkit does not include {description}.",
            "Regenerate the toolkit, or add this section before publishing.",
        )

    words = count_words(toolkit)
    if words < TOOLKIT_MIN_WORDS:
        add(
            "MEDIUM",
            "toolkit_too_short",
            f"The toolkit has only {words} words, so the samples and "
            "templates are probably incomplete.",
            "Regenerate the toolkit so every section is complete.",
        )
    if words > TOOLKIT_MAX_WORDS:
        add(
            "LOW",
            "toolkit_too_long",
            f"The toolkit has {words} words, more than the "
            f"{TOOLKIT_MAX_WORDS}-word target.",
            "Tighten the templates and model answers.",
        )

    links = _URL_RE.findall(toolkit)
    if links:
        add(
            "HIGH",
            "invented_link",
            "The toolkit contains a web address. Generated addresses are "
            "usually invented; only the verified resource list should hold "
            "links.",
            "Remove the address.",
            ", ".join(links[:5]),
        )

    if _EMAIL_RE.search(toolkit):
        add(
            "HIGH",
            "invented_link",
            "The toolkit contains an email address that was not verified.",
            "Replace it with a [placeholder].",
        )

    for pattern in _TOOLKIT_META_PATTERNS:
        match = re.search(pattern, toolkit, flags=re.IGNORECASE)
        if match:
            add(
                "HIGH",
                "meta_language",
                "The toolkit talks about the writing task or an assignment "
                "instead of speaking to the reader.",
                "Remove the sentence containing this phrase.",
                " ".join(toolkit[
                    max(0, match.start() - 40): match.end() + 40
                ].split()),
            )

    if re.search(r"[\u0600-\u06FF\u0750-\u077F]", toolkit):
        add(
            "HIGH",
            "non_english_script",
            "The toolkit contains Arabic/Urdu script, which the PDF's font "
            "cannot draw.",
            "Rewrite that part in English, or remove it.",
        )

    named_orgs = _find_real_organisations(toolkit)
    if named_orgs:
        add(
            "MEDIUM",
            "real_organisation",
            "The toolkit names a real organisation ("
            + ", ".join(named_orgs)
            + "), but the samples are fictional. Invented details attached to "
            "a real university, bank or company could mislead readers.",
            "Replace the name with a [placeholder] such as [University] or "
            "[Company].",
            ", ".join(named_orgs[:4]),
        )

    web_addresses = sorted(set(_URL_RE.findall(toolkit)))
    if web_addresses:
        add(
            "MEDIUM",
            "unverified_website",
            "The toolkit gives a web address that was not verified: "
            + ", ".join(web_addresses[:4])
            + ".",
            "Replace the address with [Website].",
            ", ".join(web_addresses[:4]),
        )

    if "```" in toolkit:
        add(
            "MEDIUM",
            "formatting_glitch",
            "The toolkit contains Markdown code fences.",
            "Remove the code fences; the toolkit should use lists and prose.",
        )

    if toolkit.count("**") % 2 != 0:
        add(
            "MEDIUM",
            "formatting_glitch",
            "A bold Markdown marker (**) is not closed.",
            "Close the bold text or remove the stray **.",
        )

    # Each sample / worked-example heading must say the example is fictional
    # nearby, so invented details are never read as real results.
    lines = toolkit.splitlines()
    sample_heading = re.compile(
        r"^\s*#{1,6}\s+.*(?:sample\s+(?:cv|resume|résumé|cover\s+letter)|"
        r"worked\s+example|\bexamples?\b)",
        flags=re.IGNORECASE,
    )
    for position, line in enumerate(lines):
        if not sample_heading.match(line):
            continue
        following = "\n".join(lines[position + 1:position + 9]).lower()
        if "fictional" in line.lower() or "fictional" in following:
            continue
        add(
            "MEDIUM",
            "unlabelled_example",
            f"'{line.strip('# ').strip()}' does not say that the sample is "
            "fictional.",
            "Add a line saying the sample is fictional and uses invented "
            "details.",
            line.strip("# ").strip()[:120],
        )

    required_questions = int(plan["questions"])
    questions = len(re.findall(r"(?m)^\s*\d+[.)]\s+\S", toolkit))
    if questions < required_questions:
        add(
            "MEDIUM",
            "toolkit_incomplete_questions",
            f"The toolkit has {questions} numbered practice questions; "
            f"{required_questions} were requested.",
            "Add the missing questions with short model answers.",
        )

    checklist = len(_TOOLKIT_ITEM_RE.findall(toolkit))
    if checklist < int(plan["checklist"]):
        add(
            "MEDIUM",
            "toolkit_incomplete_checklist",
            f"The final checklist has {checklist} items; 10 to 14 were "
            "requested.",
            "Add the remaining checklist items.",
        )

    return issues


# =========================================================
# AI QUALITY CHECKER
# =========================================================

def _product_type_for(brief: dict[str, Any]) -> str:
    """Product type used by the reviewer and the scoring report."""

    book_details = " ".join([
        str(brief.get("title", "")),
        str(brief.get("topic", "")),
        str(brief.get("audience", "")),
        " ".join(str(title) for title in brief.get("chapters", [])),
    ]).lower()
    if any(word in book_details for word in [
        "children", "child", "kids", "toddler", "baby", "storybook",
        "picture book", "toy", "2-3 years", "ages 2",
    ]):
        return "Children's Book"
    if any(word in book_details for word in [
        "budget", "money", "finance", "financial", "saving", "debt",
        "investment", "banking",
    ]):
        return "Financial Guide"
    if any(word in book_details for word in [
        "workbook", "worksheet", "exercises", "practice questions", "answer key",
    ]):
        return "Workbook"
    if any(word in book_details for word in [
        "education", "learning", "teaching", "student", "school", "study",
        "science", "mathematics", "history",
    ]):
        return "Educational Book"
    return "General Non-fiction"


def fact_check_issues(report: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Turn source-backed claim verdicts into review issues.

    Only "verified" claims are silent. "unsupported" claims are repairable
    warnings; "contradicted" claims are critical blockers with the source URL
    and evidence kept on the issue. A checker that could not run at all is a
    separate, non-repairable blocker.
    """

    if not report or not report.get("attempted"):
        return []
    issues: list[dict[str, Any]] = []
    if not report.get("available"):
        detail = "; ".join(str(err) for err in report.get("errors", [])[:2])
        issues.append({
            "chapter": 0,
            "chapter_title": "Fact-checking",
            "severity": "HIGH",
            "category": "fact_check_unavailable",
            "quote": "",
            "reason": (
                "The source-backed fact-checker could not run or could not "
                "retrieve any reliable source, so factual accuracy was not "
                "verified." + (f" Details: {detail}" if detail else "")
            ),
            "suggestion": (
                "Check the network connection and rerun the quality review, or "
                "verify every factual claim manually before publishing."
            ),
            "source": "fact_check",
        })

    for claim in report.get("claims", []) or []:
        status = str(claim.get("status", "unsupported"))
        if status == "verified":
            continue
        base = {
            "chapter": int(claim.get("chapter") or 0),
            "chapter_title": str(claim.get("chapter_title", "")),
            "quote": str(claim.get("quote") or claim.get("claim") or "")[:300],
            "claim": str(claim.get("claim", "")),
            "claim_status": status,
            "source": "fact_check",
            "source_url": str(claim.get("source_url", "")),
            "source_title": str(claim.get("source_title", "")),
            "evidence_quote": str(claim.get("evidence_quote", "")),
            "searched_sources": list(claim.get("searched_sources", []) or [])[:4],
            "query": str(claim.get("query", "")),
        }
        if status == "contradicted":
            evidence = (
                f" Source ({claim.get('source_title') or claim.get('source_domain')}): "
                f"\"{claim.get('evidence_quote', '')}\""
            )
            issues.append({
                **base,
                "severity": "HIGH",
                "category": "factual_contradiction",
                "critical": True,
                "reason": (
                    f"A fetched reliable source contradicts this claim: "
                    f"{claim.get('reason', '')}{evidence}"
                ),
                "suggestion": (
                    "Correct this sentence so it agrees with the quoted source, "
                    "or remove the claim. Keep the source URL in the quality "
                    "report and never restore the contradicted wording."
                ),
            })
        else:
            searched = claim.get("searched_sources", []) or []
            issues.append({
                **base,
                "severity": "MEDIUM",
                "category": "factual_unsupported",
                "critical": False,
                "reason": (
                    "No fetched reliable source supported this factual claim"
                    + (f" after checking {len(searched)} candidate source(s)" if searched else "")
                    + ". It is unverified, not necessarily false. "
                    + str(claim.get("reason", ""))
                ),
                "suggestion": (
                    "Remove the unsupported factual detail, turn it into advice "
                    "about what the reader should check, or replace it with a "
                    "fact confirmed by a reliable source."
                ),
            })
    return issues


def review_product(
    brief: dict[str, Any],
    chapters: list[tuple[str, str]],
    toolkit: str = "",
    requirements: str = "",
    ai_review: bool = True,
    fact_report: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run every quality check on the book.

    With ai_review=False only the free, deterministic rule checks run. The
    pipeline uses that fast mode while repairing chapters, then runs the full
    review (rules plus the AI editor) for the final quality gate. fact_report
    is the optional result of FactVerifier.check(); its source-backed verdicts
    become issues here but are never generated by the AI editor itself.
    """

    issues: list[dict[str, Any]] = []

    book_details = " ".join([
        str(brief.get("title", "")),
        str(brief.get("topic", "")),
        str(brief.get("audience", "")),
        " ".join(str(title) for title in brief.get("chapters", [])),
    ]).lower()

    if any(word in book_details for word in [
        "children", "child", "kids", "toddler",
        "baby", "storybook", "picture book",
        "toy", "2-3 years", "ages 2",
    ]):
        product_type = "Children's Book"
        specialist_rules = """
CHILDREN'S BOOK CHECKS:
- Age-appropriate vocabulary and sentence length.
- Safe activities and age-appropriate toys.
- No instructions involving small choking hazards.
- Consistent characters and understandable stories.
- Clear, simple lessons.
- Suitable language for reading aloud.
- No unsupported claims about child development.
"""
    elif any(word in book_details for word in [
        "budget", "money", "finance", "financial",
        "saving", "debt", "investment", "banking",
    ]):
        product_type = "Financial Guide"
        specialist_rules = """
FINANCIAL BOOK CHECKS:
- Correct arithmetic and calculations.
- Consistent income, expenses and balances.
- Supported financial claims and figures.
- Relevant country-specific examples.
- No invented apps, services or financial policies.
- No misleading financial promises.
"""
    elif any(word in book_details for word in [
        "workbook", "worksheet", "exercises",
        "practice questions", "answer key",
    ]):
        product_type = "Workbook"
        specialist_rules = """
WORKBOOK CHECKS:
- Clear exercise instructions.
- Correct questions and answers.
- Appropriate difficulty.
- Useful practice activities.
- Consistent answer keys.
"""
    elif any(word in book_details for word in [
        "education", "learning", "teaching",
        "student", "school", "study",
        "science", "mathematics", "history",
    ]):
        product_type = "Educational Book"
        specialist_rules = """
EDUCATIONAL BOOK CHECKS:
- Accurate explanations.
- Logical learning progression.
- Age and audience suitability.
- Useful examples and exercises.
- No unsupported educational claims.
"""
    else:
        product_type = "General Non-fiction"
        specialist_rules = """
GENERAL BOOK CHECKS:
- Topic relevance.
- Factual consistency.
- Useful examples.
- No unsupported claims.
- No unnecessary repetition.
"""

    if product_type in ["Financial Guide", "Educational Book", "Workbook"]:
        issues.extend(check_arithmetic(chapters))

    if product_type == "Financial Guide":
        issues.extend(check_country_references(brief, chapters))

    # Repetition across chapters, and checks on the toolkit appendix.
    issues.extend(check_repetition(chapters, toolkit))
    if toolkit:
        issues.extend(review_toolkit(toolkit, brief))

    # Plan-vs-output, depth, exercise, structure and readability checks.
    is_children_product = product_type == "Children's Book"
    issues.extend(check_plan_coverage(
        brief,
        chapters,
        toolkit=toolkit,
        requirements=requirements,
        resources=_resources_for_brief(brief),
        is_children=is_children_product,
    ))
    issues.extend(check_content_depth(chapters, is_children=is_children_product))
    issues.extend(check_structure_and_repetition(
        chapters, is_children=is_children_product
    ))
    issues.extend(check_readability(chapters, is_children=is_children_product))
    # Source-backed factual verdicts are separate from the AI editor below.
    issues.extend(fact_check_issues(fact_report))

    # Rule-based chapter completeness checks.
    for index, (chapter_title, chapter_text) in enumerate(chapters, start=1):
        text = chapter_text.strip()
        lower_text = text.lower()
        word_count = count_words(text)
        is_children = product_type == "Children's Book"
        # Short chapters are the default format: one to one-and-a-half pages.
        is_short = (not is_children) and word_count <= SHORT_CHAPTER_MAX_WORDS + 60
        minimum_words = 100 if is_children else SHORT_CHAPTER_MIN_WORDS

        def add_structure_issue(
            category: str,
            reason: str,
            suggestion: str,
            severity: str = "MEDIUM",
        ) -> None:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": severity,
                "category": category,
                "quote": "",
                "reason": reason,
                "suggestion": suggestion,
            })

        if word_count < minimum_words:
            add_structure_issue(
                "chapter_too_short",
                (
                    f"The chapter contains only {word_count} words. "
                    "It may not explain its subject in sufficient depth."
                ),
                (
                    "Expand the explanations, examples and practical guidance "
                    "without adding unnecessary filler."
                ),
            )

        if not is_children and word_count > SHORT_CHAPTER_MAX_WORDS:
            add_structure_issue(
                "chapter_too_long",
                (
                    f"The chapter contains {word_count} words, above the "
                    f"{SHORT_CHAPTER_MAX_WORDS}-word limit for the short format."
                ),
                "Tighten the chapter to 250-300 words.",
            )

        # Text that betrays the prompt or turns the book into an assignment.
        meta_patterns = [
            r"\bthe brief\b",
            r"\bplanned (?:example|excerpt|plan)\b",
            r"\bfrom the (?:planned|provided) excerpt\b",
            r"\bcourse facilitator\b",
            r"\bfacilitator\b",
            r"\bassignment portal\b",
            r"\bsubmit (?:your )?(?:completed )?deliverables?\b",
            r"\bzip file\b",
            r"\bexample\.com\b",
            r"\bthis (?:section|chapter)'s instructions\b",
        ]
        for pattern in meta_patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                issues.append({
                    "chapter": index,
                    "chapter_title": chapter_title,
                    "severity": "HIGH",
                    "category": "meta_language",
                    "quote": " ".join(text[
                        max(0, match.start() - 40): match.end() + 40
                    ].split()),
                    "reason": (
                        "The text talks about the writing task or an assignment "
                        "instead of speaking to the reader."
                    ),
                    "suggestion": (
                        "Remove the sentence containing this phrase and repair "
                        "the surrounding text."
                    ),
                })

        # Non-English scripts cannot be drawn by the PDF's font and are not
        # part of the English book.
        if re.search(r"[\u0600-\u06FF\u0750-\u077F]", text):
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "HIGH",
                "category": "non_english_script",
                "quote": "",
                "reason": (
                    "The chapter contains Arabic/Urdu script. The PDF's font "
                    "cannot draw it, so it would print as empty boxes."
                ),
                "suggestion": (
                    "Rewrite that part in English, or remove it."
                ),
            })

        # Real universities, banks and companies must not appear in examples:
        # the example's details are invented, so naming a real organisation
        # could read as a claim about it.
        named_orgs = _find_real_organisations(text)
        if named_orgs:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "real_organisation",
                "quote": ", ".join(named_orgs[:4]),
                "reason": (
                    "The chapter names a real organisation ("
                    + ", ".join(named_orgs)
                    + ") in an example or sample. The details around it are "
                    "invented, so readers could mistake them for facts about "
                    "that organisation."
                ),
                "suggestion": (
                    "Replace the name with a [placeholder] such as "
                    "[University], [Company] or [Bank]."
                ),
            })

        # Web addresses a model wrote are almost always guessed, and the PDF
        # may only carry the verified resource list.
        web_addresses = sorted(set(_URL_RE.findall(text)))
        if web_addresses:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "unverified_website",
                "quote": ", ".join(web_addresses[:4]),
                "reason": (
                    "The chapter gives a web address or domain that was not "
                    "verified, so readers may be sent to a wrong or invented "
                    "page. Steps that describe a real site's menus or tabs "
                    "cannot be checked either."
                ),
                "suggestion": (
                    "Replace the address with [Website] or say 'official "
                    "government websites' / 'job portals' in general, and do "
                    "not describe menus, tabs or buttons of a specific site."
                ),
            })

        # Claims attributed to a source or salary figures are the easiest thing
        # for a model to invent, so they are flagged for a human to verify.
        claim_match = re.search(
            r"\baccording to\b[^.\n]{0,80}",
            text,
            flags=re.IGNORECASE,
        )
        if claim_match:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "unverified_claim",
                "quote": " ".join(claim_match.group(0).split()),
                "reason": (
                    "This attributes a fact to a named source. If the source "
                    "was not supplied, the claim may be invented."
                ),
                "suggestion": (
                    "Remove the source claim, or check it against the real "
                    "source and cite it properly."
                ),
            })

        # Money figures are allowed inside a clearly labelled fictional
        # example (they are illustrative, like the percentage rule above);
        # anywhere else they read as current prices or salaries.
        money_example = re.search(
            r"(?im)^\s*\**\s*example\b[^\n]*?(?:\([^)]*\))?\s*:",
            text,
        )
        money_example_labelled = bool(
            money_example
            and re.search(
                r"fiction|hypothetical|illustrat|not real|sample only",
                money_example.group(0),
                flags=re.IGNORECASE,
            )
        )
        money_text = (
            text[:money_example.start()]
            if money_example_labelled
            else text
        )
        money = re.findall(
            r"(?:PKR|Rs\.?|USD|\$)\s?[\d,]+(?:\.\d+)?(?:\s?[kK])?",
            money_text,
        )
        if money:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "unverified_price",
                "quote": ", ".join(money[:5]),
                "reason": (
                    "The chapter contains price or salary figures. These change "
                    "over time and must not be presented as current facts."
                ),
                "suggestion": (
                    "Label the figures as hypothetical examples, or remove them."
                ),
            })

        # Percentage figures read as real results unless they sit inside the
        # clearly labelled fictional example. Figures anywhere else in the
        # chapter are flagged, as is an example that is not labelled at all.
        example_line = re.search(
            r"(?im)^\s*\**\s*example\b[^\n]*?(?:\([^)]*\))?\s*:",
            text,
        )
        figure_text = text[:example_line.start()] if example_line else text
        percent_figures = re.findall(r"\d+(?:\.\d+)?\s?%", figure_text)
        example_labelled = bool(
            example_line
            and re.search(
                r"fiction|hypothetical|illustrat|not real|sample only",
                example_line.group(0),
                flags=re.IGNORECASE,
            )
        )
        if percent_figures:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "unlabelled_example",
                "quote": ", ".join(percent_figures[:4]),
                "reason": (
                    "The chapter uses percentage figures outside a clearly "
                    "labelled fictional example. Readers may take invented "
                    "figures as real results."
                ),
                "suggestion": (
                    "Remove the figures, or move them inside the example and "
                    "label the example as fictional."
                ),
            })
        if (
            re.search(r"\d+(?:\.\d+)?\s?%", text)
            and example_line
            and not example_labelled
        ):
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "unlabelled_example",
                "quote": example_line.group(0)[:120],
                "reason": (
                    "The example contains figures but its label does not say "
                    "the example is fictional."
                ),
                "suggestion": (
                    "Label it 'Example (fictional):' or remove the figures."
                ),
            })

        # A STAR example must show all four parts.
        if _star_example_incomplete(text):
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "incomplete_example",
                "quote": "",
                "reason": (
                    "The STAR example stops before the Action or Result step."
                ),
                "suggestion": (
                    "Finish the example with Action and Result, or remove the "
                    "partial example."
                ),
            })

        # Invented brand names written as if they were real services
        # ("PakJob", "CareerPortal"). Real verified names are allowed; names
        # inside [brackets] are understood as placeholders.
        service_names = sorted({
            name for name in re.findall(
                r"(?<!\[)\b([A-Z][A-Za-z]{2,}(?:Jobs?|Portals?|Careers?))\b(?!\])",
                text,
            )
            if name.lower() not in {"jobs", "portal", "career"}
            and not name.lower().startswith(("linkedin", "rozee", "mustakbil"))
        })
        if service_names:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "invented_service_name",
                "quote": ", ".join(service_names[:4]),
                "reason": (
                    "The chapter names what looks like a real job service ("
                    + ", ".join(service_names)
                    + ") that was not verified. Readers may search for a "
                    "service that does not exist."
                ),
                "suggestion": (
                    "Speak about job portals in general terms, or write a "
                    "[bracketed] placeholder such as [Job Portal]."
                ),
            })

        # A "Dear ..." letter that never reaches a sign-off looks half-written.
        has_letter_opening = bool(re.search(
            r"(?im)^\s*\**\s*dear\b[^\n]*(\[|hiring manager|sir|madam)",
            text,
        ))
        has_letter_closing = bool(re.search(
            r"\b(?:sincerely|yours sincerely|yours faithfully|yours truly|"
            r"best regards|kind regards|warm regards|regards)\b",
            text,
            flags=re.IGNORECASE,
        ))
        if has_letter_opening and not has_letter_closing:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "incomplete_letter_template",
                "quote": "",
                "reason": (
                    "The chapter starts a letter or email ('Dear ...') but "
                    "never gives a closing or sign-off, so the template looks "
                    "cut off."
                ),
                "suggestion": (
                    "Add the closing and sign-off with [placeholders], or "
                    "leave letter templates to the Toolkit appendix and "
                    "describe the letter in a sentence."
                ),
            })

        # An example label that got cut short ("Example (fiction-):") looks
        # like a typo in a finished product. When a parenthesised label is
        # present it must be a complete, standard word.
        malformed_labels = sorted({
            match.group(0).strip()
            for match in re.finditer(
                r"(?im)\bexample\s*\(([^)\n]{1,40})\)", text
            )
            if match.group(1).strip().lower().rstrip(".:") not in {
                "fictional", "fiction", "fictional example",
                "hypothetical", "hypothetical example",
                "illustrative", "illustrative example",
                "sample", "sample only", "not real", "not real example",
            }
        })
        if malformed_labels:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "malformed_example_label",
                "quote": ", ".join(malformed_labels[:2])[:120],
                "reason": (
                    "An example label is cut short or incomplete, so it reads "
                    "as a typo or leaves it unclear whether the example is "
                    "fictional."
                ),
                "suggestion": (
                    "Write the label exactly as 'Example (fictional):' and "
                    "keep the example intact."
                ),
            })

        # Vague quantity or majority claims ("hundreds of applicants",
        # "most job opportunities") cannot be checked and read as invented
        # statistics, so the reader is better served by plain wording.
        vague_claims = sorted({
            " ".join(match.group(0).split())
            for match in re.finditer(
                r"(?i)\b(?:hundreds|thousands|millions) of\b"
                r"|\bmost (?:employers|companies|firms|jobs|job opportunities|"
                r"vacancies|applicants|candidates|graduates|roles|interviews|"
                r"organisations|organizations)\b"
                r"|\b(?:the )?majority of (?:employers|companies|firms|jobs|"
                r"applicants|graduates)\b",
                text,
            )
        })
        if vague_claims:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "vague_claim",
                "quote": ", ".join(vague_claims[:4])[:160],
                "reason": (
                    "The chapter makes a sweeping quantity claim that cannot "
                    "be verified and reads like an invented statistic."
                ),
                "suggestion": (
                    "Rewrite without the quantity: say 'many applicants' or "
                    "describe the situation directly, and avoid 'hundreds of', "
                    "'thousands of' and 'most employers'."
                ),
            })

        # Formatting problems that would show up in the PDF.
        if text.count("**") % 2 != 0:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "formatting_glitch",
                "quote": "",
                "reason": "A bold Markdown marker (**) is not closed.",
                "suggestion": "Close the bold text or remove the stray **.",
            })

        heading_lines = [
            line.strip() for line in text.splitlines()
            if re.match(r"^\s*#{1,6}\s+", line)
        ]
        repeated_headings = sorted({
            line for line in heading_lines if heading_lines.count(line) > 1
        })
        for heading in repeated_headings[:2]:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "MEDIUM",
                "category": "formatting_glitch",
                "quote": heading[:120],
                "reason": "The same heading appears more than once in the chapter.",
                "suggestion": "Keep one heading and merge the sections under it.",
            })

        # Check whether the chapter appears to end abruptly.
        last_line = next(
            (line.strip() for line in reversed(text.splitlines()) if line.strip()),
            "",
        )
        last_line = re.sub(r"[*_`~]+$", "", last_line).rstrip()

        if last_line and not re.search(r"""[.!?…]["'’”)\]]*$""", last_line):
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "HIGH",
                "category": "possible_truncation",
                "quote": last_line[-200:],
                "reason": (
                    "The final line does not appear to end with a complete "
                    "sentence. The chapter may have been cut off."
                ),
                "suggestion": (
                    "Check the original generation and complete the final "
                    "sentence, explanation or section."
                ),
            })

        if text.count("```") % 2 != 0:
            add_structure_issue(
                "unfinished_code_block",
                "The chapter contains an unclosed code block.",
                "Close the code block or complete the missing content.",
            )

        # Avoid applying instructional-book requirements to storybooks.
        if product_type != "Children's Book":
            has_example = (
                bool(re.search(
                    r"(?im)^\s*\**\s*example\b[^\n]{0,30}?(?:\([^)]*\))?\s*:",
                    text,
                ))
                or any(term in lower_text for term in [
                    "worked example",
                    "real-world example",
                    "practical example",
                    "template example",
                    "hypothetical example",
                    "fictional example",
                    "for example",
                    "for instance",
                    "case study",
                    "example:",
                ])
            )
            if not has_example:
                add_structure_issue(
                    "missing_worked_example",
                    "No clear worked or practical example was detected.",
                    "Add an example that demonstrates the concept from beginning to end.",
                )

            # A 250-300 word chapter cannot also carry a separate "common
            # mistakes" essay and a full exercise; those checks apply only to
            # the long format.
            if not is_short:
                has_mistakes = any(term in lower_text for term in [
                    "common mistakes",
                    "mistakes to avoid",
                    "mistake",
                    "pitfalls",
                    "what to avoid",
                ])
                if not has_mistakes:
                    add_structure_issue(
                        "missing_common_mistakes",
                        "The chapter does not clearly discuss common mistakes.",
                        "Explain relevant mistakes, why they happen and how to avoid them.",
                    )

                has_exercise = any(term in lower_text for term in [
                    "practical exercise",
                    "exercise:",
                    "your turn",
                    "try it yourself",
                    "practice task",
                    "action task",
                    "worksheet",
                ])
                if not has_exercise:
                    add_structure_issue(
                        "missing_practical_exercise",
                        "No clear practical exercise was detected.",
                        "Add an exercise that requires the reader to apply what the chapter teaches.",
                    )

            has_takeaway = any(term in lower_text for term in [
                "chapter takeaway",
                "key takeaway",
                "key takeaways",
                "in summary",
                "conclusion",
                "next steps",
                "what to do next",
            ])
            if not has_takeaway:
                add_structure_issue(
                    "missing_chapter_takeaway",
                    "No clear chapter conclusion or takeaway was detected.",
                    "Add a short conclusion summarising the lessons and next action.",
                )

            # Numbered list items, including numbered Markdown headings such as
            # "## 1. Build a CV", count as ordered practical steps.
            has_steps = (
                bool(re.search(
                    r"(?im)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:step\s+\d+|\d+[.)])\s+",
                    text,
                ))
                # A short chapter may present its actions as a bulleted list.
                or (is_short and len(re.findall(r"(?m)^\s*[-*\u2013\u2014]\s+\S", text)) >= 2)
                or any(term in lower_text for term in [
                    "step-by-step",
                    "practical steps",
                    "follow these steps",
                ])
            )
            if not has_steps:
                add_structure_issue(
                    "missing_practical_steps",
                    "No clear sequence of practical instructions was detected.",
                    "Explain how the reader can apply the subject through ordered instructions.",
                )

    if product_type == "Children's Book":
        format_note = (
            "This is a children's storybook. Each part is a short, complete "
            "story section in simple language suitable for reading aloud. It "
            "has no toolkit appendix and needs no worksheets or exercises; "
            "judge age-appropriateness, consistency and safety."
        )
    else:
        plan = _toolkit_plan(brief)
        if plan is TOOLKIT_PLANS["job"]:
            toolkit_note = (
                "a sample CV, sample cover letter, fill-in templates, 12 "
                "practice questions and a final checklist"
            )
        else:
            toolkit_note = (
                "a quick-start checklist, fill-in templates, worked examples, "
                "practice questions and key terms"
            )
        format_note = (
            "This is a short-format book. Each chapter is deliberately 250-300 "
            "words, includes one concrete \"Practice exercise\" line, and ends "
            "with a \"Chapter takeaway\" line. Examples are labelled "
            "\"Example (fictional):\" and are meant to be illustrative. A "
            f"separate Practical Toolkit appendix supplies {toolkit_note}; do "
            "not ask the chapter to duplicate those long samples or templates. "
            "Do ask for the chapter's own exercise or answer to be missing, "
            "vague, off-topic or not applied to the chapter. Do not ask for "
            "longer chapters or extra sections; judge how well the chapter "
            "uses its short space."
        )

    # AI review of each chapter (skipped during fast rule-only passes).
    chapters_to_review: list[tuple[int, str, str]] = []
    if ai_review:
        chapters_to_review = [
            (index, title, text)
            for index, (title, text) in enumerate(chapters, start=1)
        ]

    for index, chapter_title, chapter_text in chapters_to_review:
        other_chapters = []
        for other_index, (other_title, other_text) in enumerate(chapters, start=1):
            if other_index != index:
                preview = other_text[:REVIEW_OTHER_PREVIEW]
                other_chapters.append(
                    f"OTHER CHAPTER {other_index}: {other_title}\n{preview}"
                )
        other_content = "\n\n".join(other_chapters)
        # Cap the chapter text sent to the model: oversized requests were
        # rejected by the provider (HTTP 413). The local checks above still
        # read the whole chapter.
        review_chapter_text = chapter_text[:REVIEW_TEXT_LIMIT]

        prompt = f"""
You are a strict professional publishing quality-control editor.

Review this non-fiction e-book chapter carefully.

BOOK TOPIC:
{brief['topic']}

TARGET AUDIENCE:
{brief['audience']}

COUNTRY:
{brief.get('country', 'Not specified')}

CURRENCY:
{brief.get('currency', 'Not specified')}

THE USER'S REQUIREMENTS FOR THIS BOOK (check that the chapter respects them;
report a mismatch as an issue):
{requirements or "None"}

PRODUCT TYPE:
{product_type}

SPECIALIST QUALITY RULES:
{specialist_rules}

CURRENT CHAPTER:
{chapter_title}

CURRENT CHAPTER CONTENT:
{review_chapter_text}

OTHER CHAPTER PREVIEWS:
{other_content or "None"}

FORMAT:
{format_note}

CHECK FOR:

1. Unsupported prices, statistics, percentages and financial claims.
2. Incorrect or misleading financial advice.
3. Unverified apps, websites, companies or services.
4. Recommendations irrelevant to the selected country.
5. Promises of templates, downloads or resources not supplied.
6. Content that does not match the book topic.
7. Repetition with other chapters.
8. Contradictions or confusing explanations.
9. Weak or misleading examples.
10. Claims presented as facts without evidence.
11. Missing explanations that prevent readers from understanding.
12. Advice that is too vague to apply.
13. Missing practical instructions or important steps.
14. Missing examples, exercises or useful conclusions.
15. An ending that appears incomplete or abruptly cut off.
16. Content that repeats ideas without adding value.

VALUE STANDARD:

The reader should gain practical knowledge from this chapter.
Do not reward length alone.
Look for depth, useful detail, clear reasoning and actionable guidance.

IMPORTANT:

You do not have web browsing or external sources.
Do not claim that a service is fake because you do not recognize it.
Mark claims that need evidence as needing a source.
Do not invent problems.
Do not report calculations as wrong unless you can explain why.
Do not flag clearly labelled fictional examples as real facts; figures inside
an "Example (fictional)" are illustrative. Do report an example that stops
half-way (for example a STAR answer without Action or Result). The chapter
text above is complete: never call a sentence "cut off" unless the chapter's
own final line visibly ends mid-word. Use categories from this list:
unsupported_claim, weak_example, weak_example_structure, unverified_services,
missing_explanation, vague_advice, topic_mismatch, repetition, contradiction,
truncated_end, other.
Do not duplicate issues already obvious from the chapter.
Be strict but fair.

Return ONLY valid JSON:

{{
    "issues": [
        {{
            "severity": "HIGH",
            "category": "unsupported_claim",
            "quote": "Exact text from the chapter",
            "reason": "Explain the problem",
            "suggestion": "Explain how to fix it"
        }}
    ]
}}

SEVERITY RULES:

HIGH: A concrete error, misleading advice or serious problem.
MEDIUM: A claim needing verification or a significant weakness.
LOW: A minor writing or presentation improvement.

If there are no problems, return:

{{
    "issues": []
}}
"""

        chapter_issues: list[Any] | None = None
        last_error: Exception | None = None

        # A failed review must never be reported as a passed review; retry a
        # couple of times before giving up on this chapter.
        for _attempt in range(REVIEW_ATTEMPTS):
            try:
                raw = ask_ai(
                    prompt,
                    temperature=0.1,
                    num_predict=REVIEW_TOKENS,
                    response_format="json",
                )
                result = parse_json_object(raw)
                parsed_issues = result.get("issues")

                if not isinstance(parsed_issues, list):
                    raise ValueError(
                        "The AI reviewer returned an invalid issues list."
                    )

                chapter_issues = parsed_issues
                break
            except Exception as exc:
                last_error = exc

        if chapter_issues is None:
            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": "HIGH",
                "category": "review_unavailable",
                "quote": "",
                "reason": (
                    "The AI quality checker could not reliably review this "
                    f"chapter: {last_error}"
                ),
                "suggestion": (
                    "Review this chapter manually before approving the PDF."
                ),
            })
            continue

        for issue in chapter_issues:
            if not isinstance(issue, dict):
                continue

            severity = str(issue.get("severity", "MEDIUM")).upper()
            if severity not in ["HIGH", "MEDIUM", "LOW"]:
                severity = "MEDIUM"

            issues.append({
                "chapter": index,
                "chapter_title": chapter_title,
                "severity": severity,
                "category": str(issue.get("category", "other")),
                "quote": str(issue.get("quote", ""))[:500],
                "reason": str(issue.get("reason", ""))[:1000],
                "suggestion": str(issue.get("suggestion", ""))[:1000],
                # AI opinions are always advisory. Without this mark, an AI
                # issue whose category happens to match a rule-check name
                # (for example "incomplete_example") would become blocking.
                "source": "ai",
            })

    # Remove duplicate issue entries.
    unique_issues: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, str]] = set()

    for issue in issues:
        key = (
            issue["chapter"],
            issue["category"],
            str(issue["quote"]).lower(),
        )
        if key not in seen:
            seen.add(key)
            unique_issues.append(issue)

    return unique_issues


# =========================================================
# AUTOMATIC REPAIR PIPELINE
# =========================================================

def _is_blocking_issue(issue: dict[str, Any]) -> bool:
    """True for issues the pipeline is expected to fix before delivering.

    Only HIGH/MEDIUM issues from the app's own rule checks count; the AI
    editor's opinions stay advisory so the pipeline never loops forever on a
    matter of taste.
    """

    if issue.get("source") == "ai":
        return False

    return (
        str(issue.get("severity", "")).upper() in ("HIGH", "MEDIUM")
        and str(issue.get("category", "")) in AUTO_FIX_CATEGORIES
    )


def _blocking_count(
    issues: list[dict[str, Any]],
    chapter: int | None = None,
) -> int:
    return sum(
        1
        for issue in issues
        if _is_blocking_issue(issue)
        and (chapter is None or issue.get("chapter") == chapter)
    )


def _is_critical_issue(issue: dict[str, Any]) -> bool:
    """True for unresolved critical factual errors (never advisory AI notes)."""

    if issue.get("source") == "ai":
        return False
    return bool(
        issue.get("critical")
        or issue.get("category") == "factual_contradiction"
    )


def _needs_attention(issue: dict[str, Any]) -> bool:
    """Blocking issues, critical factual errors, or a check that could not run."""

    return (
        _is_blocking_issue(issue)
        or _is_critical_issue(issue)
        or issue.get("category") in ("review_unavailable", "fact_check_unavailable")
    )


def repair_chapter(
    brief: dict[str, Any],
    chapter_title: str,
    chapter_text: str,
    chapter_number: int,
    total_chapters: int,
    requirements: str,
    issues: list[dict[str, Any]],
) -> str:
    """Rewrite one chapter so the listed problems are fixed.

    Returns the rewritten chapter, or "" when the model could not produce a
    usable replacement. The caller compares the old and new chapters and keeps
    whichever has fewer blocking problems.
    """

    is_children = _is_children_book(brief)
    problem_lines = []
    for issue in issues:
        line = (
            f"- [{issue.get('severity', 'MEDIUM')}] {issue.get('reason', '')} "
            f"How to fix: {issue.get('suggestion', '')}"
        )
        if issue.get("quote"):
            line += f" Problem text: \"{str(issue['quote'])[:160]}\""
        if issue.get("source") == "fact_check":
            if issue.get("source_url"):
                line += (
                    f" Checked source: {issue.get('source_title') or 'source'} "
                    f"({issue.get('source_url')})"
                )
            if issue.get("evidence_quote"):
                line += f" Source evidence: \"{str(issue['evidence_quote'])[:260]}\""
            if issue.get("category") == "factual_contradiction":
                line += " Do NOT repeat the contradicted statement."
        problem_lines.append(line)
    problems_text = "\n".join(problem_lines)

    plan = None
    plans = brief.get("chapter_plans") or []
    if 1 <= chapter_number <= len(plans) and isinstance(plans[chapter_number - 1], dict):
        plan = plans[chapter_number - 1]
    plan_text = ""
    if plan and not _is_children_book(brief):
        plan_text = (
            "ORIGINAL CHAPTER PLAN (cover its points and use its exercise):\n"
            f"Objective: {plan.get('objective', '')}\n"
            f"Key points: {json.dumps(plan.get('key_points', []), ensure_ascii=False)}\n"
            f"Example: {plan.get('example', '')}\n"
            f"Practical steps: {json.dumps(plan.get('practical_steps', []), ensure_ascii=False)}\n"
            f"Planned exercise: {plan.get('exercise', '')}\n"
        )

    if is_children:
        length_rule = (
            "Keep the same story, characters and gentle lesson, in simple "
            "language suitable for reading aloud. Do not shorten the story."
        )
        shape_rule = (
            "- Keep it as a complete short story with a clear beginning, "
            "problem, solution and reassuring ending."
        )
    else:
        length_rule = (
            "Write 250 to 300 words (about 275 words is ideal). Never write "
            "more than 300 words."
        )
        shape_rule = (
            "- Use a short introduction, three or four numbered or bulleted "
            "points, one short fictional example labelled "
            "\"**Example (fictional):**\", a single line starting with "
            "\"**Practice exercise:**\" that gives ONE concrete task using this "
            "chapter's steps, and a final line that starts with "
            "\"**Chapter takeaway:**\"."
        )

    prompt = f"""You are a professional non-fiction editor repairing one chapter
of a paid e-book. The chapter below was rejected by quality control. Rewrite it
so that every problem listed is fixed while the useful content is kept.

BOOK:
Title: {brief['title']}
Topic: {brief['topic']}
Audience: {brief['audience']}
Country: {brief.get('country', 'Not specified')}
Currency: {brief.get('currency', 'Not specified')}

USER REQUIREMENTS FOR THIS BOOK:
{requirements or "None"}

CHAPTER {chapter_number} OF {total_chapters}: {chapter_title}

{plan_text}
PROBLEMS FOUND IN THE CURRENT CHAPTER:
{problems_text}

CURRENT CHAPTER:
{chapter_text}

LENGTH:
{length_rule}

RULES:
- Fix every problem in the list. Keep the same topic and the same main points,
  with no new subheadings beyond what the points need.
{shape_rule}
- Complete the example. If it uses STAR, give Situation, Task, Action and
  Result. Never say the example person got an interview, job or offer.
- If a factual claim was contradicted, correct it using the source evidence
  given above or remove it. If a claim was unsupported, remove the factual
  detail or turn it into advice about what the reader should check. Never
  invent a replacement fact, statistic, rule or source.
- Include the concrete practice exercise using the planned exercise above.
- Write for a reader. Never mention a brief, plan, outline, prompt, excerpt,
  assignment, course, facilitator, deadline or submission.
- Do not tell the reader to submit, upload or email anything.
- Use plain prose, headings and lists only. No tables. No code blocks.
- Write in English only. No emojis or non-English scripts.
- Do not use percentage figures, money figures or survey results anywhere,
  even inside the fictional example. Describe outcomes in words instead.
- Do not quote statistics, surveys, salary figures or named sources.
  Exception: if the source evidence above gives the exact corrected rule or
  number needed to fix a contradicted claim, state that corrected fact once.
  Do not add any other figure, and do not put a web address in the chapter.
- Do not invent real people, companies, apps, links, emails, phone numbers or
  results. Use [bracketed] placeholders such as [Company], [University],
  [email] and [phone]. Never name a real university, bank, company, government
  department, commission, newspaper, TV channel or organisation (such as LUMS,
  NUST, HBL, Telenor, PPSC, FPSC, NTS or The News); replace the name with a
  [placeholder] such as [University], [Company] or [Department]. Never write
  an invented brand or service name outside brackets (not "PakJob" or
  "CareerLink"); write "job portals" or [Job Portal] instead.
- Never give a web address or domain, and never describe the menus, tabs or
  buttons of a real website (not "click the Current Vacancies tab"). Write
  "official government websites", "job portals" or [Website] instead.
- Do not include letter or email templates ("Dear ...") in the chapter; the
  Toolkit appendix already provides them. Describe a letter in one sentence.
  If a letter already in the chapter is flagged as incomplete, either finish
  it with a closing and sign-off or replace it with a one-sentence summary.
- Never say how many people apply for a role or how common something is
  (avoid "hundreds of graduates", "thousands of", "most employers").
- Avoid absolute claims about people, employers or official processes ("all
  employers", "always", "never", "only", "no exceptions", "automatic
  rejection").
- Do not add a word count. Do not repeat the chapter title on its own line.

Return only the rewritten chapter.
"""

    for _attempt in range(2):
        try:
            raw = ask_ai(
                prompt,
                temperature=0.3,
                num_predict=CHILDREN_STORY_TOKENS if is_children else SHORT_CHAPTER_TOKENS,
            )
        except RuntimeError:
            continue

        text = clean_ai_output(raw).strip()
        if not text:
            continue

        text = _ensure_complete(
            text, temperature=0.3, num_predict=1400, label="chapter"
        )
        text = _strip_links(text).strip()
        if not is_children:
            text = _trim_to_word_limit(text, SHORT_CHAPTER_MAX_WORDS)
        if text:
            return text

    return ""


def produce_product(
    mode: str,
    topic: str,
    audience: str,
    country: str,
    currency: str,
    requirements: str,
    chapter_count: int,
    status: Any = None,
    auto_idea: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Plan, write, build and quality-check a complete product.

    The pipeline does not stop at the first imperfect draft: each chapter is
    checked with the fast rule set and repaired, the practical toolkit is
    retried until complete, and after the full review any blocking issue is
    repaired and the book is reviewed again. Returns the brief, chapters,
    toolkit and the final list of issues.

    In Automatic mode, ``auto_idea`` is the idea the Create page picked for
    this run (from the user's topic hint or the idea bank); when omitted, a
    fresh one is chosen.
    """

    def say(message: str) -> None:
        if status is not None:
            status.write(message)

    # 1. Plan -------------------------------------------------------------
    if mode != "Automatic":
        say("Planning the book...")
    elif auto_idea and auto_idea.get("hint"):
        say(f"Planning a fresh e-book around your topic: {auto_idea['hint']}")
    else:
        say("Choosing a proven product idea and planning the book...")
    brief = create_product_brief(
        mode,
        topic,
        audience,
        country,
        currency,
        requirements,
        chapter_count,
        auto_idea=auto_idea,
    )
    say(f"Selected book: **{brief['title']}**")
    say("Chapter plan:")
    for index, chapter_title in enumerate(brief["chapters"], start=1):
        say(f"{index}. {chapter_title}")

    # 2. Chapters, each linted and repaired before moving on ----------------
    chapters: list[tuple[str, str]] = []
    for index, chapter_title in enumerate(brief["chapters"], start=1):
        say(f"Writing chapter {index}/{chapter_count}: {chapter_title}")
        chapter_text = ""
        last_error: Exception | None = None
        for attempt in range(1, CHAPTER_ATTEMPTS + 1):
            try:
                chapter_text = generate_chapter(
                    brief, chapter_title, index, chapter_count, requirements
                )
                break
            except Exception as exc:
                if _is_quota_error(exc):
                    raise
                last_error = exc
                say(
                    f"Chapter {index} attempt {attempt} failed ({exc}); "
                    "trying again."
                )
        if not chapter_text:
            raise RuntimeError(
                f"Chapter {index} could not be written after "
                f"{CHAPTER_ATTEMPTS} attempts. Reason: {last_error}"
            )

        chapters.append((chapter_title, chapter_text))

        for round_no in range(1, CHAPTER_REPAIR_ROUNDS + 1):
            lint = review_product(
                brief, chapters, requirements=requirements, ai_review=False
            )
            chapter_blocking = [
                issue for issue in lint
                if issue.get("chapter") == index and _is_blocking_issue(issue)
            ]
            if not chapter_blocking:
                break
            say(
                f"Repairing chapter {index} (pass {round_no}): fixing "
                + "; ".join(sorted({str(i['category']) for i in chapter_blocking}))
            )
            repaired = repair_chapter(
                brief, chapter_title, chapter_text, index, chapter_count,
                requirements, chapter_blocking,
            )
            if not repaired:
                break
            candidate = chapters[:-1] + [(chapter_title, repaired)]
            recheck = review_product(
                brief, candidate, requirements=requirements, ai_review=False
            )
            if (
                _blocking_count(recheck, index) < _blocking_count(lint, index)
            ):
                chapters = candidate
                chapter_text = repaired
            else:
                break

    # 3. Practical toolkit (every non-children book) ------------------------
    toolkit = ""
    if not _is_children_book(brief):
        say(
            "Writing the practical toolkit (checklists, templates, worked "
            "examples, practice questions)..."
        )
        toolkit = generate_toolkit(brief, chapters, requirements, status=status)
        if not toolkit:
            say("Toolkit could not be generated on the first try; retrying...")
            toolkit = generate_toolkit(brief, chapters, requirements, status=status)

    # 4. Full review (including source-backed fact-checking), then repairs ---
    fact_verifier = (
        None if _is_children_book(brief) else FactVerifier(ask_ai, status_cb=say)
    )
    fact_report: dict[str, Any] | None = None

    def refresh_fact_report(chapter_list: list[tuple[str, str]]) -> dict[str, Any] | None:
        nonlocal fact_report
        if fact_verifier is not None:
            fact_report = fact_verifier.check(brief, chapter_list)
        return fact_report

    say("Running the full quality review (including source-backed fact-checking)...")
    refresh_fact_report(chapters)
    issues = review_product(
        brief, chapters, toolkit, requirements=requirements, ai_review=True,
        fact_report=fact_report,
    )

    for round_no in range(1, REVIEW_ROUNDS + 1):
        blocking = [issue for issue in issues if _is_blocking_issue(issue)]
        if not blocking:
            break

        say(
            f"Quality pass {round_no}: fixing {len(blocking)} problem(s) and "
            "reviewing again."
        )

        # Toolkit problems: regenerate and keep it only if it is better.
        toolkit_blocking = [
            issue for issue in blocking if issue.get("chapter") == 0
        ]
        if toolkit and toolkit_blocking:
            say("Rewriting the practical toolkit...")
            fresh_toolkit = generate_toolkit(
                brief, chapters, requirements, status=status
            )
            if fresh_toolkit:
                before = len(toolkit_blocking)
                fresh_lint = review_product(
                    brief, chapters, fresh_toolkit,
                    requirements=requirements, ai_review=False,
                    fact_report=fact_report,
                )
                fresh_blocking = [
                    issue for issue in fresh_lint if issue.get("chapter") == 0
                ]
                if len(fresh_blocking) < before:
                    toolkit = fresh_toolkit

        # Chapter problems: rewrite, fact-check again, and keep the new version
        # only when it reduces blocking issues without adding critical errors.
        by_chapter: dict[int, list[dict[str, Any]]] = {}
        for issue in blocking:
            chapter_no = int(issue.get("chapter") or 0)
            if chapter_no >= 1:
                by_chapter.setdefault(chapter_no, []).append(issue)

        for chapter_no, chapter_issues in sorted(by_chapter.items()):
            if chapter_no > len(chapters):
                continue
            title, text = chapters[chapter_no - 1]
            categories = "; ".join(
                sorted({str(issue.get("category")) for issue in chapter_issues})
            )
            say(f"Rewriting chapter {chapter_no} to fix: {categories}")
            repaired = repair_chapter(
                brief, title, text, chapter_no, len(chapters), requirements,
                chapter_issues,
            )
            if not repaired:
                continue
            before = _blocking_count(issues, chapter_no)
            before_critical = sum(
                1 for issue in issues
                if issue.get("chapter") == chapter_no and _is_critical_issue(issue)
            )
            candidate = (
                chapters[: chapter_no - 1]
                + [(title, repaired)]
                + chapters[chapter_no:]
            )
            candidate_fact = (
                fact_verifier.check(brief, candidate) if fact_verifier else fact_report
            )
            recheck = review_product(
                brief, candidate, toolkit,
                requirements=requirements, ai_review=False,
                fact_report=candidate_fact,
            )
            after_critical = sum(
                1 for issue in recheck
                if issue.get("chapter") == chapter_no and _is_critical_issue(issue)
            )
            if (
                _blocking_count(recheck, chapter_no) < before
                and after_critical <= before_critical
            ):
                chapters = candidate
                fact_report = candidate_fact

        refresh_fact_report(chapters)
        issues = review_product(
            brief, chapters, toolkit, requirements=requirements, ai_review=True,
            fact_report=fact_report,
        )

    quality_report = compute_quality_scores(
        issues,
        fact_report,
        chapters,
        product_type=_product_type_for(brief),
    )
    remaining = [issue for issue in issues if _needs_attention(issue)]
    unresolved_critical = [
        issue for issue in issues if _is_critical_issue(issue)
    ]
    if unresolved_critical:
        say(
            f"CRITICAL: {len(unresolved_critical)} contradicted factual claim(s) "
            "remain unresolved. The overall score is capped and the report "
            "requires an explicit acknowledgement before export."
        )
    elif remaining:
        say(
            f"Note: {len(remaining)} problem(s) still need a manual look before "
            "you sell this book."
        )
    else:
        say("Quality gate passed: every automatic check is clean.")

    return {
        "brief": brief,
        "chapters": chapters,
        "toolkit": toolkit,
        "issues": issues,
        "quality_report": quality_report,
        "fact_report": fact_report,
    }


# =========================================================
# PDF FORMATTING
# =========================================================

def escape_xml(value: Any) -> str:
    """Make a value safe for ReportLab XML, and for the PDF's font."""

    return (
        sanitize_for_pdf(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# Characters Helvetica cannot draw come out as black squares in the PDF.
# They are mapped to safe equivalents; anything outside this table that is not
# plain Latin text is dropped.
_PDF_CHAR_REPLACEMENTS = {
    "\u2010": "-",   # hyphen
    "\u2011": "-",   # non-breaking hyphen
    "\u2012": "-",   # figure dash
    "\u2015": "\u2014",  # horizontal bar -> em dash
    "\u00a0": " ",   # no-break space
    "\u2007": " ",   # figure space
    "\u2008": " ",   # punctuation space
    "\u2009": " ",   # thin space
    "\u200a": " ",   # hair space
    "\u202f": " ",   # narrow no-break space
    "\u2022": "-",   # bullet (Helvetica renders it as a square)
    "\ufe0f": "",    # emoji variation selector
    "\u20e3": "",    # combining enclosing keycap
}

# Verified to render with Helvetica (WinAnsi) in the PDF:
# curly quotes, dashes, ellipsis, arrows, maths signs, check mark, currency.
_PDF_SAFE_EXTRA = set(
    "\u2018\u2019\u201c\u201d\u2013\u2014\u2026\u2192\u2248\u2265\u2264"
    "\u00b7\u2713\u00d7\u2020\u2032\u2033\u00ae\u2122\u00a9\u00b0\u00b1"
    "\u20ac\u00a3\u00a5\u00e9"
)


def sanitize_for_pdf(value: Any) -> str:
    """Make text drawable by the PDF's Helvetica font (no black squares)."""

    text = str(value or "")

    # Emoji keycap numbers such as "1️⃣" read as "1." instead of squares.
    text = re.sub(r"(?<=\d)\ufe0f?\u20e3", u"", text)

    out: list[str] = []
    for ch in text:
        if ch in _PDF_CHAR_REPLACEMENTS:
            out.append(_PDF_CHAR_REPLACEMENTS[ch])
            continue
        code = ord(ch)
        if (
            code < 128                                 # ASCII
            or 0x00C0 <= code <= 0x00FF                 # accented Latin
            or ch in _PDF_SAFE_EXTRA
        ):
            out.append(ch)
        # Everything else (Urdu/Arabic, emojis, exotic symbols) is dropped.
    return "".join(out).replace("\n \n", "\n\n")


def inline_format(value: str) -> str:
    """Convert a small subset of Markdown inline formatting to ReportLab XML."""

    value = escape_xml(value)

    value = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', value)
    value = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", value)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<i>\1</i>", value)

    return value


def _is_table_separator(line: str) -> bool:
    stripped = line.strip().strip("|").strip()
    if not stripped:
        return False
    cells = [cell.strip() for cell in stripped.split("|")]
    return all(re.fullmatch(r":?-{2,}:?", cell) for cell in cells)


def _build_pdf_table(
    lines: list[str],
    styles: dict[str, ParagraphStyle],
    doc_width: float,
) -> Table | None:

    rows: list[list[str]] = []

    for raw in lines:
        stripped = raw.strip()
        if not stripped.startswith("|"):
            continue
        if _is_table_separator(stripped):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        rows.append(cells)

    if not rows:
        return None

    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]

    data = []
    for row_index, row in enumerate(rows):
        style = styles["table_header"] if row_index == 0 else styles["table_cell"]
        data.append([Paragraph(inline_format(cell), style) for cell in row])

    table = Table(
        data,
        colWidths=[doc_width / width] * width,
        repeatRows=1,
        hAlign="LEFT",
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF1FB")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C9D6E8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFF")]),
    ]))
    return table


def build_pdf_styles() -> dict[str, ParagraphStyle]:

    sample = getSampleStyleSheet()
    ink = colors.HexColor("#12213A")
    muted = colors.HexColor("#54657E")
    accent = colors.HexColor("#1D4ED8")

    return {
        "title": ParagraphStyle(
            "BookTitle", parent=sample["Title"],
            fontName="Helvetica-Bold", fontSize=30, leading=36,
            alignment=TA_CENTER, textColor=ink, spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "BookSubtitle", parent=sample["Normal"],
            fontName="Helvetica", fontSize=14, leading=20,
            alignment=TA_CENTER, textColor=muted,
        ),
        "meta": ParagraphStyle(
            "BookMeta", parent=sample["Normal"],
            fontName="Helvetica", fontSize=11, leading=17,
            alignment=TA_CENTER, textColor=muted,
        ),
        "heading": ParagraphStyle(
            "Heading", parent=sample["Heading2"],
            fontName="Helvetica-Bold", fontSize=16, leading=20.5,
            textColor=ink, spaceBefore=8, spaceAfter=6,
        ),
        "subheading": ParagraphStyle(
            "Subheading", parent=sample["Heading3"],
            fontName="Helvetica-Bold", fontSize=12, leading=16,
            textColor=accent, spaceBefore=6, spaceAfter=3,
        ),
        "chapter_kicker": ParagraphStyle(
            "ChapterKicker", parent=sample["Normal"],
            fontName="Helvetica-Bold", fontSize=9, leading=12,
            textColor=accent, spaceAfter=2,
        ),
        "body": ParagraphStyle(
            "Body", parent=sample["BodyText"],
            fontName="Helvetica", fontSize=10.5, leading=15.2,
            textColor=colors.HexColor("#1F2A3A"), spaceAfter=5.5,
            alignment=TA_JUSTIFY,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=sample["BodyText"],
            fontName="Helvetica", fontSize=10.5, leading=15.2,
            textColor=colors.HexColor("#1F2A3A"),
            leftIndent=16, bulletIndent=4, spaceAfter=2.5,
        ),
        "toc": ParagraphStyle(
            "Toc", parent=sample["Normal"],
            fontName="Helvetica", fontSize=11, leading=19,
            textColor=colors.HexColor("#1F2A3A"), leftIndent=10,
        ),
        "table_header": ParagraphStyle(
            "TableHeader", parent=sample["Normal"],
            fontName="Helvetica-Bold", fontSize=9.5, leading=13,
            textColor=accent,
        ),
        "table_cell": ParagraphStyle(
            "TableCell", parent=sample["Normal"],
            fontName="Helvetica", fontSize=9.5, leading=13,
            textColor=colors.HexColor("#1F2A3A"),
        ),
        "code": ParagraphStyle(
            "Code", parent=sample["Normal"],
            fontName="Courier", fontSize=8.5, leading=12,
            textColor=colors.HexColor("#1F2A3A"),
        ),
        "checkitem": ParagraphStyle(
            "CheckItem", parent=sample["BodyText"],
            fontName="Helvetica", fontSize=10.5, leading=15.2,
            textColor=colors.HexColor("#1F2A3A"), spaceAfter=0,
        ),
        "resource": ParagraphStyle(
            "Resource", parent=sample["BodyText"],
            fontName="Helvetica", fontSize=10, leading=14.5,
            textColor=colors.HexColor("#1F2A3A"),
            leftIndent=14, bulletIndent=2, spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "Small", parent=sample["Normal"],
            fontName="Helvetica-Oblique", fontSize=8.8, leading=12.5,
            textColor=muted, spaceBefore=4,
        ),
    }


def markdown_to_pdf_flowables(
    text: str,
    styles: dict[str, ParagraphStyle],
    doc_width: float,
) -> list[Any]:

    items: list[Any] = []
    lines = text.splitlines()
    total = len(lines)
    index = 0

    while index < total:
        raw = lines[index]
        line = raw.strip()
        # Some models repeat the heading marker: "## 5. ## 5. Title".
        line = re.sub(r"^(#{1,6})\s+(?:#{1,6}\s+)+", r"\1 ", line)

        if not line:
            items.append(Spacer(1, 2))
            index += 1
            continue

        # Table block.
        if (
            line.startswith("|")
            and index + 1 < total
            and _is_table_separator(lines[index + 1].strip())
        ):
            table_lines = []
            while index < total and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            table = _build_pdf_table(table_lines, styles, doc_width)
            if table is not None:
                items.append(table)
                items.append(Spacer(1, 8))
            continue

        # Code block: draw the contents in a monospace font and never print
        # the literal fence lines, whether or not the block is closed.
        if line.startswith("```"):
            code_lines: list[str] = []
            index += 1
            while index < total and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index].rstrip())
                index += 1
            index += 1  # move past the closing fence if it exists
            code = "\n".join(code_lines).strip("\n")
            if code:
                block = XPreformatted(
                    escape_xml(sanitize_for_pdf(code)), styles["code"]
                )
                box = Table([[block]], colWidths=[doc_width])
                box.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F3F5F9")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE6F5")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]))
                items.append(box)
                items.append(Spacer(1, 6))
            continue

        # Headings.
        heading_match = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading_match:
            level = len(heading_match.group(1))
            title = inline_format(heading_match.group(2))
            style = styles["heading"] if level <= 2 else styles["subheading"]
            items.append(Paragraph(title, style))
            index += 1
            continue

        # Horizontal rule.
        if re.fullmatch(r"[-*_]{3,}", line):
            items.append(HRFlowable(
                width="100%", thickness=0.6,
                color=colors.HexColor("#DCE6F5"),
                spaceBefore=4, spaceAfter=8,
            ))
            index += 1
            continue

        # Checklist: "- [ ] Do this" draws a real tick box the reader can
        # mark on paper. Handled before normal bullets.
        task_match = re.match(r"^[-*+]\s+\[([ xX]?)\]\s+(.*)$", line)
        if task_match:
            rows: list[list[Any]] = []
            while index < total:
                current = re.match(
                    r"^[-*+]\s+\[([ xX]?)\]\s+(.*)$", lines[index].strip()
                )
                if not current:
                    break
                checked = current.group(1).lower() == "x"
                if checked:
                    marker: Any = Paragraph(
                        "&#10003;",
                        ParagraphStyle(
                            "Tick", parent=styles["checkitem"],
                            textColor=colors.HexColor("#1D4ED8"),
                        ),
                    )
                else:
                    box = Table([[""]], colWidths=[7], rowHeights=[7])
                    box.setStyle(TableStyle([
                        ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#1D4ED8")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 0),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                        ("TOPPADDING", (0, 0), (-1, -1), 0),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                    ]))
                    marker = box
                rows.append([
                    marker,
                    Paragraph(inline_format(current.group(2)), styles["checkitem"]),
                ])
                index += 1

            checklist = Table(rows, colWidths=[18, doc_width - 18])
            checklist.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (0, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (1, 0), (1, -1), 0),
                ("BOTTOMPADDING", (1, 0), (1, -1), 2),
            ]))
            items.append(checklist)
            items.append(Spacer(1, 4))
            continue

        # Bullet list.
        bullet_match = re.match(r"^[-*+]\s+(.*)$", line)
        if bullet_match:
            items.append(Paragraph(
                "&ndash;&nbsp;&nbsp;" + inline_format(bullet_match.group(1)),
                styles["bullet"],
            ))
            index += 1
            continue

        # Numbered list.
        number_match = re.match(r"^(\d+)[.)]\s+(.*)$", line)
        if number_match:
            items.append(Paragraph(
                f"{number_match.group(1)}.&nbsp;&nbsp;"
                + inline_format(number_match.group(2)),
                styles["bullet"],
            ))
            index += 1
            continue

        # Block quote.
        if line.startswith(">"):
            items.append(Paragraph(
                "<i>" + inline_format(line.lstrip(">").strip()) + "</i>",
                styles["body"],
            ))
            index += 1
            continue

        # A line that is only bold text works as a small label heading,
        # for example "**Example**" or "**Key Skills**".
        label_match = re.match(r"^(?:\*\*|__)([^*_]+?)(?:\*\*|__):?$", line)
        if label_match:
            items.append(Paragraph(
                inline_format(label_match.group(1)), styles["subheading"]
            ))
            index += 1
            continue

        items.append(Paragraph(inline_format(line), styles["body"]))
        index += 1

    return items


def _draw_footer(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#DCE6F5"))
    canvas.setLineWidth(0.5)
    canvas.line(
        doc.leftMargin,
        0.62 * inch,
        A4[0] - doc.rightMargin,
        0.62 * inch,
    )
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#8A97A8"))
    canvas.drawString(doc.leftMargin, 0.45 * inch, BRAND_NAME)
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


# =========================================================
# CREATE PDF
# =========================================================

PDF_META_PREFIX = "DPF-META:"


def product_metadata(
    brief: dict[str, Any],
    chapters: list[tuple[str, str]],
    toolkit: str = "",
) -> dict[str, Any]:
    """Library metadata stored inside the PDF (no companion text file)."""

    toolkit_sections = [
        re.sub(r"^#{1,6}\s+", "", line).strip()
        for line in toolkit.splitlines()
        if re.match(r"^\s*#{1,6}\s+\S", line)
    ]
    return {
        "version": 1,
        "title": str(brief.get("title", "")).strip(),
        "subtitle": str(brief.get("subtitle", "")).strip(),
        "audience": str(brief.get("audience", "")).strip(),
        "chapters": [str(title).strip() for title, _ in chapters],
        "has_toolkit": bool(toolkit.strip()),
        "toolkit_title": str(_toolkit_plan(brief).get("title", "")) if toolkit.strip() else "",
        "toolkit_sections": toolkit_sections,
        "generated": datetime.now().strftime("%Y-%m-%d"),
    }


def _pdf_metadata_token(metadata: dict[str, Any]) -> str:
    raw = json.dumps(metadata, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return PDF_META_PREFIX + base64.urlsafe_b64encode(raw).decode("ascii")


def _read_embedded_metadata(pdf_path: Path) -> dict[str, Any]:
    """Read the product metadata stored in the PDF's /Keywords field."""

    try:
        data = pdf_path.read_bytes()
    except OSError:
        return {}
    match = re.search(
        rb"/Keywords\s*\(" + re.escape(PDF_META_PREFIX.encode("ascii"))
        + rb"([A-Za-z0-9_\-=]+)\)",
        data,
    )
    if not match:
        return {}
    try:
        decoded = base64.urlsafe_b64decode(match.group(1)).decode("utf-8")
        metadata = json.loads(decoded)
    except Exception:
        return {}
    if not isinstance(metadata, dict) or not isinstance(metadata.get("title"), str):
        return {}
    chapters = metadata.get("chapters")
    metadata["chapters"] = (
        [str(item).strip() for item in chapters if str(item).strip()]
        if isinstance(chapters, list) else []
    )
    sections = metadata.get("toolkit_sections")
    metadata["toolkit_sections"] = (
        [str(item).strip() for item in sections if str(item).strip()]
        if isinstance(sections, list) else []
    )
    metadata["has_toolkit"] = bool(metadata.get("has_toolkit"))
    metadata["subtitle"] = str(metadata.get("subtitle", "")).strip()
    return metadata


def _read_legacy_pdf_metadata(pdf_path: Path) -> dict[str, Any]:
    """Best-effort cover/contents extraction for PDFs saved before embedding."""

    if PdfReader is None:
        return {}
    try:
        reader = PdfReader(str(pdf_path))
        page_count = min(60, len(reader.pages))
        pages = [reader.pages[index].extract_text() or "" for index in range(page_count)]
    except Exception:
        return {}
    if not pages:
        return {}

    def clean_lines(text: str) -> list[str]:
        return [
            " ".join(line.split())
            for line in text.splitlines()
            if line.strip()
            and not re.fullmatch(r"Page\s+\d+", line.strip(), flags=re.IGNORECASE)
            # Older PDFs carry the previous name in the cover footer.
            and line.strip() not in (BRAND_NAME, "Digital Product Factory")
        ]

    cover = clean_lines(pages[0])
    prepared_at = next(
        (i for i, line in enumerate(cover) if line.lower() == "prepared for"),
        None,
    )
    cover_block = cover[:prepared_at] if prepared_at is not None else cover[:4]
    title = ""
    subtitle = ""
    if len(cover_block) >= 2:
        title = " ".join(cover_block[:-1]).strip()
        subtitle = cover_block[-1].strip()
    elif cover_block:
        title = cover_block[0].strip()

    chapters: list[str] = []
    has_toolkit = False
    toolkit_title = ""
    for page_index, page_text in enumerate(pages[1:], start=2):
        lines = clean_lines(page_text)
        # Only the contents page (near the front) lists the chapters.
        if page_index <= 4 and "Contents" in lines:
            position = lines.index("Contents") + 1
            for line in lines[position:]:
                match = re.match(r"^(\d+)\.\s+(.+)$", line)
                if match:
                    chapters.append(match.group(2).strip())
                    continue
                if chapters:
                    break
        for line in lines:
            if re.search(r"\btoolkit\b", line, flags=re.IGNORECASE) and len(line) <= 80:
                if not has_toolkit:
                    has_toolkit = True
                    toolkit_title = line
                break

    if not title:
        return {}
    return {
        "version": 0,
        "title": title,
        "subtitle": subtitle,
        "chapters": chapters,
        "has_toolkit": has_toolkit,
        "toolkit_title": toolkit_title,
        "toolkit_sections": [],
    }


def _read_pdf_metadata(pdf_path: Path) -> dict[str, Any]:
    """Embedded metadata first, then a best-effort legacy PDF extraction."""

    embedded = _read_embedded_metadata(pdf_path)
    if embedded:
        return embedded
    return _read_legacy_pdf_metadata(pdf_path)


def create_pdf(
    brief: dict[str, Any],
    chapters: list[tuple[str, str]],
    output_path: Path,
    toolkit: str = "",
    resources: list[tuple[str, str, str]] | None = None,
) -> None:

    styles = build_pdf_styles()
    metadata = product_metadata(brief, chapters, toolkit)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=0.85 * inch,
        leftMargin=0.85 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.8 * inch,
        title=sanitize_for_pdf(str(brief.get("title", "E-book"))),
        author=BRAND_NAME,
        subject=f"{BRAND_NAME} e-book",
        keywords=_pdf_metadata_token(metadata),
    )

    story: list[Any] = []

    # Cover.
    band = Table([[""]], colWidths=[doc.width], rowHeights=[10])
    band.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1D4ED8")),
    ]))
    story.append(band)
    story.append(Spacer(1, 1.1 * inch))
    story.append(Paragraph(escape_xml(brief["title"]), styles["title"]))
    story.append(Spacer(1, 0.18 * inch))
    story.append(HRFlowable(
        width="30%", thickness=3,
        color=colors.HexColor("#06B6D4"),
        hAlign="CENTER", spaceBefore=0, spaceAfter=0,
    ))
    story.append(Spacer(1, 0.28 * inch))
    story.append(Paragraph(escape_xml(brief["subtitle"]), styles["subtitle"]))
    story.append(Spacer(1, 0.6 * inch))
    story.append(Paragraph(
        f"<b>Prepared for</b><br/>{escape_xml(brief['audience'])}",
        styles["meta"],
    ))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(
        f"<b>Generated</b><br/>{datetime.now():%d %B %Y}",
        styles["meta"],
    ))
    story.append(PageBreak())

    # About page.
    story.append(Paragraph("About this book", styles["heading"]))
    story.append(Paragraph(escape_xml(brief["promise"]), styles["body"]))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("Who it is for", styles["subheading"]))
    story.append(Paragraph(escape_xml(brief["audience"]), styles["body"]))
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("The problem it solves", styles["subheading"]))
    story.append(Paragraph(escape_xml(brief["reader_problem"]), styles["body"]))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Contents", styles["heading"]))
    for index, (chapter_title, _) in enumerate(chapters, start=1):
        story.append(Paragraph(
            f"{index}.&nbsp;&nbsp;{escape_xml(chapter_title)}",
            styles["toc"],
        ))

    # Chapters.
    for index, (chapter_title, chapter_text) in enumerate(chapters, start=1):
        story.append(PageBreak())
        story.append(Paragraph(f"Chapter {index}", styles["chapter_kicker"]))
        story.append(Paragraph(escape_xml(chapter_title), styles["heading"]))
        story.append(HRFlowable(
            width="100%", thickness=0.8,
            color=colors.HexColor("#DCE6F5"),
            spaceBefore=2, spaceAfter=6,
        ))
        story.extend(markdown_to_pdf_flowables(chapter_text, styles, doc.width))

    # Practical toolkit appendix: checklists, templates, examples, questions.
    if toolkit.strip():
        plan = _toolkit_plan(brief)
        if plan is TOOLKIT_PLANS["job"]:
            toolkit_intro = (
                "Use these samples, templates, practice questions and checklist "
                "alongside the chapters. Everything in the samples is fictional: "
                "replace the [bracketed] details with your own."
            )
        else:
            toolkit_intro = (
                "Use this checklist, these templates, worked examples and "
                "practice questions alongside the chapters. Everything in the "
                "examples is fictional: replace the [bracketed] details with "
                "your own."
            )
        story.append(PageBreak())
        story.append(Paragraph("Toolkit", styles["chapter_kicker"]))
        story.append(Paragraph(str(plan["title"]), styles["heading"]))
        story.append(HRFlowable(
            width="100%", thickness=0.8,
            color=colors.HexColor("#DCE6F5"),
            spaceBefore=2, spaceAfter=6,
        ))
        story.append(Paragraph(toolkit_intro, styles["body"]))
        story.extend(markdown_to_pdf_flowables(toolkit, styles, doc.width))

    # Verified resources (only for books the list was checked for).
    if resources:
        story.append(Spacer(1, 10))
        story.append(HRFlowable(
            width="100%", thickness=0.8,
            color=colors.HexColor("#DCE6F5"),
            spaceBefore=2, spaceAfter=8,
        ))
        story.append(Paragraph("Verified resources", styles["subheading"]))
        story.append(Paragraph(
            "These websites were opened and checked when this edition was "
            "generated. Confirm current details on each site; listings and "
            "policies change.",
            styles["body"],
        ))
        for name, url, description in resources:
            story.append(Paragraph(
                "&ndash;&nbsp;&nbsp;<b>" + escape_xml(name) + "</b> &mdash; "
                + escape_xml(description) + " "
                + '<font color="#1D4ED8">' + escape_xml(url) + "</font>",
                styles["resource"],
            ))
        story.append(Paragraph(
            "No other websites are recommended or endorsed by this book.",
            styles["small"],
        ))

    doc.build(story, onLaterPages=_draw_footer)


# =========================================================
# SAVE PRODUCT
# =========================================================

def save_product(
    brief: dict[str, Any],
    chapters: list[tuple[str, str]],
    toolkit: str = "",
) -> Path:

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = clean_filename(str(brief["title"]))
    base = f"{filename}_{timestamp}"

    output_path = PRODUCTS_DIR / f"{base}.pdf"
    counter = 2
    while output_path.exists():
        output_path = PRODUCTS_DIR / f"{base}_{counter}.pdf"
        counter += 1

    create_pdf(
        brief,
        chapters,
        output_path,
        toolkit=toolkit,
        resources=_resources_for_brief(brief),
    )

    return output_path


# =========================================================
# QUALITY REPORT DISPLAY
# =========================================================

def show_quality_report(
    issues: list[dict[str, Any]],
    quality_report: dict[str, Any] | None = None,
) -> None:
    """Show scores, source-backed claim verdicts and issue details."""

    st.subheader("Quality control report")

    if quality_report:
        scores = quality_report.get("scores", {})
        overall = quality_report.get("overall")
        critical_count = int(quality_report.get("critical_count", 0))
        fact = quality_report.get("fact_check", {})

        if critical_count:
            st.error(
                f"CRITICAL FACTUAL ERROR: {critical_count} claim(s) are "
                "contradicted by a fetched source. The overall score is capped "
                f"at {quality_report.get('overall')}/100 and the book must not be "
                "published without manual correction."
            )
        elif not fact.get("available") and fact.get("attempted"):
            st.warning(
                "Source-backed fact-checking could not be completed, so accuracy "
                "was not scored."
            )

        metric_cols = st.columns(4)
        metric_cols[0].metric("Overall", f"{overall}/100" if overall is not None else "—")
        metric_cols[1].metric("Fact-checked claims", fact.get("claim_count", 0))
        metric_cols[2].metric("Verified", fact.get("verified", 0))
        metric_cols[3].metric("Contradicted", fact.get("contradicted", 0))

        score_names = list(scores.keys())
        for row_start in range(0, len(score_names), 3):
            cols = st.columns(3)
            for offset, name in enumerate(score_names[row_start:row_start + 3]):
                value = scores.get(name)
                cols[offset].metric(name, f"{value}/100" if value is not None else "Not checked")

        if quality_report.get("cap_reason"):
            st.caption(quality_report["cap_reason"])

        claims = quality_report.get("claims", []) or []
        with st.expander(
            f"Fact-check evidence ({len(claims)} claim(s) checked against fetched sources)",
            expanded=bool(quality_report.get("critical_errors")),
        ):
            st.caption(
                "Verified and contradicted claims require an exact quotation from a "
                "fetched official or reference source. Unsupported means no fetched "
                "source established the claim; it does not by itself prove it false."
            )
            if claims:
                # Summary table: only the columns that fit comfortably. The
                # source and evidence for every claim follow in full below,
                # so nothing important is cut off in a narrow cell.
                st.dataframe(
                    [
                        {
                            "Chapter": claim.get("chapter_title", ""),
                            "Claim": claim.get("claim", ""),
                            "Status": str(claim.get("status", "")).upper(),
                        }
                        for claim in claims
                    ],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Chapter": st.column_config.TextColumn(width="medium"),
                        "Claim": st.column_config.TextColumn(width="large"),
                        "Status": st.column_config.TextColumn(width="small"),
                    },
                )
                for claim in claims:
                    st.markdown(
                        f"**{md_inline(str(claim.get('status', '')).upper())} — "
                        f"{md_inline(claim.get('chapter_title', ''))}:** "
                        f"{md_inline(claim.get('claim', ''))}"
                    )
                    if claim.get("reason"):
                        st.markdown(f"**Reason:** {md_inline(claim['reason'])}")
                    if claim.get("source_url"):
                        st.markdown(
                            f"**Source:** {md_inline(claim.get('source_title', ''))} — "
                            f"{claim['source_url']}"
                        )
                    if claim.get("evidence_quote"):
                        st.markdown(
                            f"**Evidence:** \"{md_inline(claim['evidence_quote'])}\""
                        )
            else:
                st.info(
                    "No externally verifiable factual claims were detected. This is "
                    "not proof that every sentence is correct."
                )

        with st.expander("How the six scores are calculated", expanded=False):
            for name, note in (quality_report.get("score_notes") or {}).items():
                weight = (quality_report.get("weights") or {}).get(name)
                weight_text = (
                    f"{weight:.0%}" if isinstance(weight, (int, float)) else "n/a"
                )
                st.markdown(
                    f"**{md_inline(name)}** (weight {weight_text}): "
                    f"{md_inline(note)}"
                )
            st.caption(
                "Rule checks drive Practical usefulness, Content depth, Originality "
                "and repetition, Completeness and Readability. The AI editor's "
                "comments stay advisory and never count as factual proof."
            )

    high_count = sum(1 for issue in issues if issue["severity"] == "HIGH")
    medium_count = sum(1 for issue in issues if issue["severity"] == "MEDIUM")
    low_count = sum(1 for issue in issues if issue["severity"] == "LOW")

    col1, col2, col3 = st.columns(3)
    col1.metric("High severity", high_count)
    col2.metric("Medium severity", medium_count)
    col3.metric("Low severity", low_count)

    if not issues:
        st.success("The checker did not detect any problems.")
        st.info(
            "Verified claims were checked against fetched sources; unverified "
            "topics still deserve a manual look before publishing."
        )
        return

    severity_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    ordered = sorted(
        issues,
        key=lambda issue: severity_order.get(issue["severity"], 3),
    )

    for index, issue in enumerate(ordered, start=1):
        severity = issue.get("severity", "LOW")
        label = str(issue.get("category", "issue")).replace("_", " ").title()
        severity_class = {"HIGH": "high", "MEDIUM": "medium"}.get(severity, "low")

        # Dark, high-contrast heading bar: severity badge + issue name.
        st.markdown(
            f'<div class="dpf-issue-head dpf-issue-{severity_class}">'
            f'<span class="dpf-issue-tag">{escape_html(severity)}</span>'
            f'<span class="dpf-issue-name">{escape_html(label)}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"**Chapter:** {md_inline(issue.get('chapter_title', ''))}"
        )

        if issue.get("quote"):
            st.markdown(
                f"**Problematic text:** {md_inline(issue['quote'])}"
            )

        st.markdown(f"**Reason:** {md_inline(issue.get('reason', ''))}")

        if issue.get("source_url"):
            st.markdown(
                f"**Checked source:** {md_inline(issue.get('source_title', ''))} — "
                f"{issue['source_url']}"
            )
        if issue.get("evidence_quote"):
            st.markdown(
                f"**Source evidence:** \"{md_inline(issue['evidence_quote'])}\""
            )

        st.markdown(
            f"**Suggested fix:** {md_inline(issue.get('suggestion', ''))}"
        )

        if index < len(ordered):
            st.divider()


# =========================================================
# PENDING PRODUCT AND APPROVAL
# =========================================================

def _render_completed_download() -> None:

    completed_pdf = st.session_state.get("completed_pdf")
    if not completed_pdf:
        return

    pdf_path = Path(completed_pdf)
    if not pdf_path.exists():
        return

    st.divider()
    st.success("Your PDF is ready.")
    st.subheader(st.session_state.get("completed_title", "Your e-book"))

    with open(pdf_path, "rb") as pdf_file:
        st.download_button(
            "Download e-book PDF",
            data=pdf_file.read(),
            file_name=pdf_path.name,
            mime="application/pdf",
            use_container_width=True,
        )


def show_pending_product() -> None:

    pending = st.session_state.get("pending_product")

    if not pending:
        _render_completed_download()
        return

    brief = pending["brief"]
    chapters = pending["chapters"]
    issues = pending["issues"]
    toolkit = pending.get("toolkit", "")
    quality_report = pending.get("quality_report")

    st.divider()
    st.markdown(
        '<div class="dpf-section-title">Review your e-book</div>',
        unsafe_allow_html=True,
    )

    st.subheader(brief["title"])
    st.caption(brief["subtitle"])

    st.markdown(
        "".join([
            f'<span class="dpf-chip">Topic: {escape_html(brief["topic"])}</span>',
            f'<span class="dpf-chip">Audience: {escape_html(brief["audience"])}</span>',
            f'<span class="dpf-chip">{len(chapters)} chapters</span>',
        ]),
        unsafe_allow_html=True,
    )

    show_quality_report(issues, quality_report)

    with st.expander("Preview generated chapters", expanded=False):
        for index, (title, content) in enumerate(chapters, start=1):
            st.markdown(f"### Chapter {index}: {title}")
            st.markdown(content)
            st.divider()

    if toolkit:
        with st.expander("Preview practical toolkit appendix", expanded=False):
            st.markdown(toolkit)

    critical_remaining = [
        issue for issue in issues if _is_critical_issue(issue)
    ]
    has_critical = bool(critical_remaining) or bool(
        quality_report and quality_report.get("critical_count")
    )

    st.warning(
        "Review flagged issues and the fact-check evidence before approving this "
        "PDF. The AI checker can miss factual errors; only verified claims have a "
        "fetched source."
    )

    approved = st.checkbox(
        "I have reviewed the report and approve this PDF for export.",
        key="approve_quality_report",
    )

    critical_acknowledged = True
    if has_critical:
        st.error(
            f"{len(critical_remaining) or (quality_report or {}).get('critical_count', 0)} "
            "critical factual error(s) remain unresolved. Automatic repair could "
            "not remove or correct them."
        )
        critical_acknowledged = st.checkbox(
            "I understand this book still contains contradicted factual claims. "
            "It needs manual correction before publishing, and I will not sell "
            "it as factually verified in its current form.",
            key="acknowledge_critical_errors",
        )

    if st.button(
        "Export anyway (unresolved critical errors)" if has_critical
        else "Approve and export PDF",
        type="primary",
        disabled=(
            not approved
            or not critical_acknowledged
            or bool(st.session_state.get("completed_pdf"))
        ),
        use_container_width=True,
    ):
        try:
            with st.spinner("Creating your final PDF..."):
                pdf_path = save_product(brief, chapters, toolkit)

            st.session_state["completed_pdf"] = str(pdf_path)
            st.session_state["completed_title"] = brief["title"]

            st.success("Your e-book PDF has been exported.")
        except Exception as exc:
            st.error(f"PDF export failed: {exc}")

    _render_completed_download()


# =========================================================
# HOMEPAGE SECTIONS
# =========================================================

def render_hero() -> None:
    st.markdown(
        f"""
<div class="dpf-hero">
    <div class="dpf-badge">AI-powered · Groq cloud API</div>
    <h1>{BRAND_NAME}</h1>
    <p>Turn an idea into a finished, sell-ready e-book &mdash; planned, written,
    quality-checked and exported to PDF.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def render_feature_cards() -> None:
    cards = [
        (
            '<svg viewBox="0 0 24 24" fill="none" stroke="#0A0A0A" stroke-width="1.8" '
            'stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/>'
            '<path d="M15.5 8.5l-2 5-5 2 2-5z"/></svg>',
            "Plan like an editor",
            "A structured brief: title, promise, audience and a detailed plan "
            "for every chapter.",
        ),
        (
            '<svg viewBox="0 0 24 24" fill="none" stroke="#0A0A0A" stroke-width="1.8" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h4L19 9l-4-4L4 16z"/>'
            '<path d="M13.5 6.5l4 4"/></svg>',
            "Write in sections",
            "Long chapters are written in parts and stitched together, so the "
            "model never cuts off mid-sentence.",
        ),
        (
            '<svg viewBox="0 0 24 24" fill="none" stroke="#0A0A0A" stroke-width="1.8" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l7 3v6c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6z"/>'
            '<path d="M9 12l2 2 4-4"/></svg>',
            "Check before export",
            "Arithmetic, structure and an AI editor review flag problems "
            "before you approve the PDF.",
        ),
    ]

    columns = st.columns(3, gap="medium")
    for column, (icon, title, text) in zip(columns, cards):
        with column:
            st.markdown(
                f'<div class="dpf-card"><div class="dpf-icon-tile">{icon}</div>'
                f"<h3>{title}</h3><p>{text}</p></div>",
                unsafe_allow_html=True,
            )


def render_stats() -> None:
    pdf_files = list(PRODUCTS_DIR.glob("*.pdf"))
    total_mb = sum(path.stat().st_size for path in pdf_files) / (1024 * 1024)
    provider = PROVIDER_LABELS[active_provider()]
    model = active_model_name()

    st.markdown(
        f"""
<div class="dpf-stats">
    <div class="dpf-stat">
        <span class="dpf-stat-value">{len(pdf_files)}</span>
        <span class="dpf-stat-label">E-books exported</span>
    </div>
    <div class="dpf-stat">
        <span class="dpf-stat-value">{total_mb:.1f} MB</span>
        <span class="dpf-stat-label">Library size</span>
    </div>
    <div class="dpf-stat">
        <span class="dpf-stat-value small">{escape_html(provider)}</span>
        <span class="dpf-stat-label">AI provider</span>
    </div>
    <div class="dpf-stat">
        <span class="dpf-stat-value small">{escape_html(model)}</span>
        <span class="dpf-stat-label">Active model</span>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


def pretty_pdf_title(stem: str) -> str:
    cleaned = re.sub(r"_\d{8}_\d{6}$", "", stem)
    return cleaned.replace("_", " ").strip() or stem


# =========================================================
# TOP NAVIGATION
# =========================================================

def show_top_nav() -> str:
    """Draw the top bar (brand and AI engine) and the main menu.

    Returns the name of the page the visitor picked. The menu is a horizontal
    radio styled as large pill tabs by the .st-key-top_nav rules in
    inject_css(); there is no sidebar.
    """

    provider = PROVIDER_LABELS[active_provider()]
    model = active_model_name()
    brand_sub = "AI product creation" if PUBLIC_MODE else "Local AI product creation"

    st.markdown(
        f"""
<div class="dpf-top">
    <div>
        <div class="dpf-top-brand-name">{BRAND_NAME}</div>
        <div class="dpf-top-brand-sub">{brand_sub}</div>
    </div>
    <div class="dpf-top-engine" title="Change the AI engine in Settings">
        <span class="dpf-top-dot"></span>
        <span><strong>{escape_html(provider)}</strong> &middot; {escape_html(model)}</span>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )
    if PUBLIC_MODE:
        if public_shared_key_active():
            st.caption("Public version — ready to use with the site's shared Groq key.")
        else:
            st.caption(
                "Public version — product creation is temporarily unavailable."
            )

    pages = {
        "Create Product": "Create Product",
        "Product Library": "Product Library",
        "Settings": "Settings",
    }

    with st.container(key="top_nav"):
        choice = st.radio(
            "Navigation",
            list(pages.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )
    return pages[choice]


# =========================================================
# MAIN PRODUCT PAGE
# =========================================================

CREATE_FORM_KEYS = [
    "create_mode",
    "create_category",
    "create_chapters",
    "create_auto_hint",
    "create_topic",
    "create_audience",
    "create_country",
    "create_currency",
    "create_requirements",
]


def _reset_create_form() -> None:
    """Clear the Create page inputs (used as a button callback)."""

    for key in CREATE_FORM_KEYS:
        st.session_state.pop(key, None)
    # Start Automatic mode over with a fresh idea and a fresh rotation.
    st.session_state.pop("auto_idea_current", None)
    st.session_state.pop("auto_ideas_used", None)


def _form_section(number: str, title: str, hint: str) -> None:
    st.markdown(
        f"""
<div class="dpf-form-section">
    <span class="dpf-form-step">{escape_html(number)}</span>
    <div>
        <div class="dpf-form-step-title">{escape_html(title)}</div>
        <div class="dpf-form-step-hint">{escape_html(hint)}</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


def _render_live_preview(
    mode: str,
    category: str,
    chapter_count: int,
    topic: str,
    audience: str,
    country: str,
    currency: str,
    requirements: str,
    estimate_label: str,
    auto_idea: dict[str, str],
) -> None:
    """The preview card shown beside the form on desktop."""

    if mode == "Automatic":
        hint_text = str(auto_idea.get("hint", "")).strip()
        chapter_text = f"{chapter_count} chapters, planned automatically"
        context = f"{country} · {currency}" if country or currency else "—"
        if hint_text:
            cover_title = hint_text
            desc = "A fresh e-book built around your topic."
            extra = "Your topic"
            hint = (
                "Automatic mode will plan and write a fresh e-book around "
                "your topic."
            )
        else:
            cover_title = auto_idea["topic"]
            desc = auto_idea["audience"]
            extra = "Chosen for you"
            hint = (
                "Automatic mode picked this fresh, unused idea and will build "
                "the full e-book around it."
            )
        ready = True
    else:
        cover_title = topic.strip() or "Your e-book title"
        desc = audience.strip() or "Your target audience appears here."
        chapter_text = f"{chapter_count} chapter{'s' if chapter_count != 1 else ''}"
        context = (
            f"{country.strip() or '—'} · {currency.strip() or '—'}"
        )
        extra = "Included" if requirements.strip() else "None yet"
        ready = bool(topic.strip() and audience.strip())
        hint = (
            "Everything looks complete. Press Create e-book when ready."
            if ready
            else "Add an e-book topic and a target audience to complete the preview."
        )

    st.markdown(
        f"""
<div class="dpf-preview-head">
    <span class="dpf-preview-label">Live preview</span>
    <span class="dpf-preview-badge">{escape_html(mode)}</span>
</div>
<div class="dpf-cover dpf-preview-cover" aria-hidden="true">
    <div class="dpf-cover-top">
        <span class="dpf-cover-tag">E-book</span>
        <span class="dpf-cover-tag">{escape_html(category)}</span>
    </div>
    <div class="dpf-cover-title">{escape_html(cover_title)}</div>
    <div class="dpf-cover-foot">{BRAND_NAME}</div>
</div>
<div class="dpf-preview-title">{escape_html(cover_title)}</div>
<div class="dpf-preview-desc">{escape_html(desc)}</div>
<div class="dpf-preview-meta">
    <div><span>Category</span><b>{escape_html(category)}</b></div>
    <div><span>Length</span><b>{escape_html(chapter_text)}</b></div>
    <div><span>Est. time</span><b>{escape_html(estimate_label)}</b></div>
    <div><span>Context</span><b>{escape_html(context)}</b></div>
    <div><span>Extra instructions</span><b>{escape_html(extra)}</b></div>
</div>
<div class="dpf-preview-hint{' ok' if ready else ''}">{escape_html(hint)}</div>
""",
        unsafe_allow_html=True,
    )


def home_page() -> None:

    render_hero()

    st.markdown(
        '<div class="dpf-section-title">Create a new e-book</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="dpf-section-sub">Pick a mode, set the details, and watch the '
        "preview update. The factory plans, writes and quality-checks the rest."
        "</div>",
        unsafe_allow_html=True,
    )

    create_col, preview_col = st.columns([3, 2], gap="large")

    with create_col:
        with st.container(border=True, key="create_form_card"):
            _form_section(
                "1",
                "Creation mode",
                "Automatic picks a proven idea. Manual writes exactly what you describe.",
            )
            mode = st.radio(
                "Creation mode",
                ["Automatic", "Manual"],
                horizontal=True,
                key="create_mode",
                label_visibility="collapsed",
                help=(
                    "Automatic picks a proven, practical product idea for you. "
                    "Manual lets you set the topic and audience yourself."
                ),
            )
            if mode == "Automatic":
                st.caption(
                    "Automatic picks a fresh idea (or builds around the topic "
                    "you type below), then plans, writes, builds the toolkit "
                    "and repairs problems automatically until the book passes "
                    "the checks."
                )
            else:
                st.caption(
                    "Manual writes the book you describe. Every requirement you "
                    "type is passed to the AI, and the draft is checked and "
                    "repaired before you see the report."
                )

            st.markdown('<div class="dpf-form-rule"></div>', unsafe_allow_html=True)

            _form_section(
                "2",
                "Book details",
                "Choose the format and how many chapters to write.",
            )
            top_left, top_right = st.columns([2, 1])

            with top_left:
                category = st.selectbox(
                    "Category",
                    CATEGORIES,
                    key="create_category",
                    help="Only E-book is available today. More formats are coming.",
                )

            with top_right:
                chapter_count = st.slider(
                    "Chapters", 1, 6, 3, key="create_chapters"
                )

            # Rough wall-clock estimate from measured speeds on a CPU/integrated
            # GPU laptop. The point is to set expectations, not to be exact.
            _hours = chapter_count * 15 / 60
            if _hours < 1:
                _label = f"about {chapter_count * 15} minutes"
            else:
                _label = f"about {_hours:.1f} hours"

            st.caption(
                f"{chapter_count} chapter{'s' if chapter_count != 1 else ''} will take "
                f"{_label} on a local model running without a dedicated graphics "
                "card. The app keeps working in the background — you can leave it "
                "on another browser tab. Choosing fewer chapters is the fastest "
                "way to finish sooner."
            )

            topic = ""
            audience = ""
            country = "Pakistan"
            currency = "PKR"
            requirements = ""
            auto_hint = ""

            if mode == "Automatic":
                st.markdown('<div class="dpf-form-rule"></div>', unsafe_allow_html=True)
                _form_section(
                    "3",
                    "Topic (optional)",
                    "Type what you want the e-book to cover, or leave it empty and Automatic picks a fresh idea for you.",
                )
                auto_hint = st.text_input(
                    "Topic or interest (optional)",
                    key="create_auto_hint",
                    placeholder="e.g. Saving money on groceries, Excel for teachers...",
                    help=(
                        "A few words about what you want the e-book to be about. "
                        "Leave it empty to get a fresh idea from the idea bank "
                        "instead."
                    ),
                )

            if mode == "Manual":
                st.markdown('<div class="dpf-form-rule"></div>', unsafe_allow_html=True)
                _form_section(
                    "3",
                    "Your brief",
                    "Every detail you type here is passed to the AI. Fields marked * are required.",
                )
                topic = st.text_input(
                    "E-book topic *",
                    key="create_topic",
                    placeholder="How to Build Your First Freelance Portfolio",
                )
                audience = st.text_input(
                    "Target audience *",
                    key="create_audience",
                    placeholder="Beginners and university students in Pakistan",
                )
                country_col, currency_col = st.columns(2)

                with country_col:
                    country = st.text_input(
                        "Country or context",
                        key="create_country",
                        value="Pakistan",
                    )

                with currency_col:
                    currency = st.text_input(
                        "Currency, if relevant",
                        key="create_currency",
                        value="PKR",
                    )

                requirements = st.text_area(
                    "Additional requirements",
                    key="create_requirements",
                    placeholder=(
                        "Describe the content, tone, examples, topics to "
                        "include or avoid, and other instructions..."
                    ),
                    height=140,
                )
                if topic and not topic.strip():
                    st.caption("Topic cannot be only spaces.")
                if audience and not audience.strip():
                    st.caption("Audience cannot be only spaces.")

            st.markdown('<div class="dpf-form-rule"></div>', unsafe_allow_html=True)

            button_col, reset_col = st.columns([4, 1], gap="small")
            with button_col:
                submitted = st.button(
                    "Create e-book",
                    type="primary",
                    key="create_submit",
                    use_container_width=True,
                )
            with reset_col:
                st.button(
                    "Reset",
                    key="create_reset",
                    on_click=_reset_create_form,
                    use_container_width=True,
                )

            if submitted:
                if category != "E-book":
                    st.error("Only the E-book category is available right now.")
                elif mode == "Manual" and not topic.strip():
                    st.error("Please enter an e-book topic to continue.")
                elif mode == "Manual" and not audience.strip():
                    st.error("Please enter a target audience to continue.")

    # The idea for this Automatic run: the user's own topic hint, or a fresh
    # idea from the bank, kept stable in the session until it is used so the
    # preview and the book that gets written are the same idea.
    auto_idea: dict[str, str] = {}
    if mode == "Automatic":
        auto_idea = _current_automatic_idea(auto_hint.strip())

    with preview_col:
        with st.container(border=True, key="preview_card"):
            _render_live_preview(
                mode=mode,
                category=category,
                chapter_count=chapter_count,
                topic=topic,
                audience=audience,
                country=country,
                currency=currency,
                requirements=requirements,
                estimate_label=_label,
                auto_idea=auto_idea,
            )

    ready_to_create = submitted and category == "E-book" and (
        mode == "Automatic" or (topic.strip() and audience.strip())
    )
    if ready_to_create and PUBLIC_MODE and not _public_shared_key():
        # The key lives only in the server's environment configuration and a
        # visitor never supplies one, so fail clearly before starting.
        st.error(SERVER_KEY_MISSING_MESSAGE)
        ready_to_create = False
    if ready_to_create:
        st.session_state["pending_product"] = None
        st.session_state["completed_pdf"] = None
        st.session_state["completed_title"] = None
        st.session_state["approve_quality_report"] = False
        st.session_state["acknowledge_critical_errors"] = False

        auto_idea_for_run: dict[str, Any] | None = None
        if mode == "Automatic":
            auto_idea_for_run = dict(auto_idea)
            # This idea is now being used: remember it so the next Automatic
            # preview picks a different fresh one instead of repeating it.
            _remember_automatic_idea(auto_idea.get("key", ""))
            st.session_state.pop("auto_idea_current", None)

        with st.status("Preparing your e-book...", expanded=True) as status:
            progress = st.progress(0, text="Planning the book...")

            try:
                result = produce_product(
                    mode,
                    topic.strip(),
                    audience.strip(),
                    country.strip(),
                    currency.strip(),
                    requirements.strip(),
                    chapter_count,
                    status=status,
                    auto_idea=auto_idea_for_run,
                )
                brief = result["brief"]
                chapters = result["chapters"]
                toolkit = result["toolkit"]
                issues = result["issues"]
                quality_report = result.get("quality_report")
                fact_report = result.get("fact_report")

                progress.progress(1.0, text="Quality report ready")

                blocking_left = sum(
                    1 for issue in issues if _needs_attention(issue)
                )
                critical_left = sum(1 for issue in issues if _is_critical_issue(issue))
                if critical_left:
                    status.update(
                        label=(
                            f"CRITICAL: {critical_left} contradicted factual "
                            "claim(s) remain unresolved. The report needs manual "
                            "correction before publishing."
                        ),
                        state="error",
                        expanded=False,
                    )
                elif blocking_left:
                    status.update(
                        label=(
                            "Draft ready, but some automatic checks still "
                            "need attention. See the report below."
                        ),
                        state="complete",
                        expanded=False,
                    )
                else:
                    status.update(
                        label=(
                            "E-book generated and passed automatic quality "
                            "checks. Review the report below."
                        ),
                        state="complete",
                        expanded=False,
                    )

                st.session_state["pending_product"] = {
                    "brief": brief,
                    "chapters": chapters,
                    "issues": issues,
                    "toolkit": toolkit,
                    "quality_report": quality_report,
                    "fact_report": fact_report,
                }

            except Exception as exc:
                status.update(
                    label="E-book creation failed.",
                    state="error",
                    expanded=True,
                )
                st.error(str(exc))
                st.warning(
                    "No finished PDF was saved for this failed attempt."
                )

    # Display pending products after every Streamlit rerun.
    show_pending_product()

    st.markdown(
        '<div class="dpf-section-title" style="margin-top:34px;">Why the factory '
        "works</div>",
        unsafe_allow_html=True,
    )
    render_feature_cards()
    render_stats()


# =========================================================
# PRODUCT LIBRARY
# =========================================================

# Product categories used by the library filter pills. Matched in order
# against the book's title and subtitle; anything unmatched is "General".
LIBRARY_CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Children", ("toddler", "toy", "storybook", "children", "kids", "bumpy", "little explorers")),
    ("Office", ("excel", "spreadsheet", "office", "email", "workplace")),
    ("Career", ("job", "cv", "resume", "cover letter", "interview", "freelanc", "portfolio", "career")),
    ("Money", ("budget", "money", "financ", "saving", "salary", "home", "buying", "car")),
]


def _clean_library_text(raw: str) -> str:
    """Tidy a metadata line read from a companion text file."""

    text = raw.replace("\ufffd?", "-").replace("\ufffd", "")
    text = re.sub(r"[ \t]{2,}", " ", text).strip()
    return text.strip("\"' ").strip()


def _read_product_text(pdf_path: Path) -> str:
    """Return the companion .txt written next to a PDF, if there is one."""

    txt_path = pdf_path.with_suffix(".txt")
    if not txt_path.exists():
        return ""
    try:
        raw = txt_path.read_bytes()
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace")
    if "\ufffd" in text:
        # Older text dumps were written in the Windows code page.
        text = raw.decode("cp1252", errors="replace")
    return text


def _pdf_page_count(pdf_path: Path) -> int | None:
    """Count PDF pages without a PDF library.

    Every page object in a simple, uncompressed PDF written by the app
    contains "/Type /Page". This is only used as a display figure.
    """

    try:
        data = pdf_path.read_bytes()
    except OSError:
        return None
    count = len(re.findall(rb"/Type\s*/Page(?![s\w])", data))
    return count or None


def _library_category(title: str, subtitle: str) -> str:
    haystack = f"{title} {subtitle}".lower()
    for label, keywords in LIBRARY_CATEGORY_RULES:
        if any(keyword in haystack for keyword in keywords):
            return label
    return "General"


def library_item(pdf_path: Path) -> dict[str, Any]:
    """Collect everything the library cards and detail view show for a PDF."""

    # Preferred source: metadata embedded in the PDF at save time. Older PDFs
    # without it are read through a legacy companion .txt (if one exists) or
    # through their own cover/contents pages. No new .txt files are created.
    metadata = _read_pdf_metadata(pdf_path)
    title = str(metadata.get("title", "")).strip()
    subtitle = str(metadata.get("subtitle", "")).strip()
    chapters = list(metadata.get("chapters", []))
    has_toolkit = bool(metadata.get("has_toolkit"))
    toolkit_title = str(metadata.get("toolkit_title", ""))
    toolkit_sections = list(metadata.get("toolkit_sections", []))

    if not metadata:
        text = _read_product_text(pdf_path)
        for line in text.splitlines()[:6]:
            if line.startswith("TITLE:"):
                title = _clean_library_text(line[6:])
            elif line.startswith("SUBTITLE:"):
                subtitle = _clean_library_text(line[9:])
        for line in text.splitlines():
            if line.startswith("# "):
                heading = line[2:].strip()
                if "toolkit" in heading.lower():
                    has_toolkit = True
                    toolkit_title = heading
                elif heading and heading.lower() != title.lower():
                    chapters.append(heading)
    if not title:
        title = pretty_pdf_title(pdf_path.stem)

    stat = pdf_path.stat()
    return {
        "path": pdf_path,
        "name": pdf_path.name,
        "title": title,
        "subtitle": subtitle,
        "chapters": chapters,
        "has_toolkit": has_toolkit,
        "toolkit_title": toolkit_title,
        "toolkit_sections": toolkit_sections,
        "category": _library_category(title, subtitle),
        "pages": _pdf_page_count(pdf_path),
        "size_kb": stat.st_size / 1024,
        "modified": datetime.fromtimestamp(stat.st_mtime),
    }


def _cover_html(item: dict[str, Any], large: bool = False) -> str:
    """A typographic book-cover preview built from HTML and CSS.

    No image files are stored, so the cover is drawn in the browser: black
    cover, white title, thin rule. It is decorative, so it is hidden from
    screen readers; the same title is written beside it as real text.
    """

    title = escape_html(item["title"])
    cls = "dpf-cover dpf-cover-lg" if large else "dpf-cover"
    return f"""
<div class="{cls}" aria-hidden="true">
    <div class="dpf-cover-top">
        <span class="dpf-cover-tag">E-book</span>
        <span class="dpf-cover-tag">{escape_html(item['category'])}</span>
    </div>
    <div class="dpf-cover-title">{title}</div>
    <div class="dpf-cover-foot">{BRAND_NAME}</div>
</div>
"""


def _library_meta_line(item: dict[str, Any]) -> str:
    parts = ["PDF"]
    if item["pages"]:
        parts.append(f"{item['pages']} pages")
    parts.append(f"{item['size_kb']:.0f} KB")
    parts.append(f"{item['modified']:%d %b %Y}")
    return " · ".join(parts)


def _render_library_detail(item: dict[str, Any]) -> None:
    """A single product's detail view with a large cover and download."""

    st.markdown(
        '<div class="dpf-detail-bar">'
        '<span class="dpf-lib-eyebrow">Product details</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown(_cover_html(item, large=True), unsafe_allow_html=True)
    with right:
        st.markdown(
            f"""
<div class="dpf-detail-body">
    <span class="dpf-detail-chip">{escape_html(item['category'])}</span>
    <h2 class="dpf-detail-title">{escape_html(item['title'])}</h2>
    {f'<p class="dpf-detail-desc">{escape_html(item["subtitle"])}</p>' if item['subtitle'] else ''}
    <div class="dpf-detail-meta">
        <div><span>Format</span><b>PDF</b></div>
        <div><span>Pages</span><b>{item['pages'] or '—'}</b></div>
        <div><span>File size</span><b>{item['size_kb']:.0f} KB</b></div>
        <div><span>Exported</span><b>{item['modified']:%d %b %Y}</b></div>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

        if item["chapters"] or item["has_toolkit"]:
            lines = "".join(
                f"<li>{escape_html(chapter)}</li>"
                for chapter in item["chapters"]
            )
            if item["has_toolkit"]:
                lines += "<li>Practical Toolkit appendix</li>"
            st.markdown(
                f'<div class="dpf-detail-inside"><div class="dpf-detail-inside-title">'
                f"What's inside</div><ul>{lines}</ul></div>",
                unsafe_allow_html=True,
            )

        with open(item["path"], "rb") as pdf_file:
            st.download_button(
                "Download PDF",
                data=pdf_file.read(),
                file_name=item["name"],
                mime="application/pdf",
                key=f"detail_download_{item['name']}",
                type="primary",
                use_container_width=True,
            )
        st.caption(f"Saved as {item['name']}")


def _render_library_card(item: dict[str, Any], index: int) -> None:
    """One product card in the library grid."""

    with st.container(border=True, key=f"lib_card_{index}"):
        st.markdown(_cover_html(item), unsafe_allow_html=True)
        st.markdown(
            f"""
<div class="dpf-prod-body">
    <div class="dpf-prod-cat">{escape_html(item['category'])}</div>
    <div class="dpf-prod-title">{escape_html(item['title'])}</div>
    {f'<div class="dpf-prod-desc">{escape_html(item["subtitle"])}</div>' if item['subtitle'] else ''}
    <div class="dpf-prod-meta">{escape_html(_library_meta_line(item))}</div>
</div>
""",
            unsafe_allow_html=True,
        )

        with open(item["path"], "rb") as pdf_file:
            st.download_button(
                "Download PDF",
                data=pdf_file.read(),
                file_name=item["name"],
                mime="application/pdf",
                key=f"download_{item['name']}",
                type="primary",
                use_container_width=True,
            )
        if st.button(
            "View details",
            key=f"details_{index}_{item['name']}",
            use_container_width=True,
        ):
            st.session_state["library_detail"] = item["name"]
            st.rerun()


def library_page() -> None:
    """The digital library: search, filter, sort, preview, download."""

    pdf_files = sorted(
        PRODUCTS_DIR.glob("*.pdf"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    items = [library_item(path) for path in pdf_files]
    total_mb = sum(item["size_kb"] for item in items) / 1024

    st.markdown(
        f"""
<div class="dpf-lib-head">
    <div class="dpf-lib-eyebrow">Digital library</div>
    <h1 class="dpf-lib-title">Product Library</h1>
    <p class="dpf-lib-sub">Every exported e-book, ready to browse and download.
    {len(items)} title{'s' if len(items) != 1 else ''} · {total_mb:.1f} MB in total.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    if not items:
        st.markdown(
            """
<div class="dpf-empty">
    <div class="dpf-empty-title">Your library is empty</div>
    <p>No e-books have been created yet. Open <b>Create Product</b> in the
    sidebar to make your first one &mdash; it will appear here as soon as it is
    exported.</p>
</div>
""",
            unsafe_allow_html=True,
        )
        return

    # ---- Detail view ------------------------------------------------------
    detail_name = st.session_state.get("library_detail")
    if detail_name:
        detail_item = next(
            (item for item in items if item["name"] == detail_name), None
        )
        if detail_item is not None:
            if st.button("← Back to library", key="library_back"):
                st.session_state.pop("library_detail", None)
                st.rerun()
            _render_library_detail(detail_item)
            return
        st.session_state.pop("library_detail", None)

    # ---- Search, category filters and sort --------------------------------
    search = st.text_input(
        "Search the library",
        placeholder="Search by title, topic or keyword…",
        label_visibility="collapsed",
        key="library_search",
    )

    order = ["Children", "Office", "Career", "Money", "General"]
    present = {item["category"] for item in items}
    categories = ["All"] + [c for c in order if c in present]
    categories += sorted(present - set(order))

    filter_col, sort_col = st.columns([3, 2], gap="medium")
    with filter_col:
        category = st.pills(
            "Category",
            categories,
            default="All",
            label_visibility="collapsed",
            key="library_category",
        )
    with sort_col:
        sort_by = st.segmented_control(
            "Sort",
            ["Newest", "Oldest", "A–Z"],
            default="Newest",
            label_visibility="collapsed",
            key="library_sort",
        )
    category = category or "All"
    sort_by = sort_by or "Newest"

    query = search.strip().lower()
    shown = [
        item for item in items
        if (category == "All" or item["category"] == category)
        and (
            not query
            or query in item["title"].lower()
            or query in item["subtitle"].lower()
            or query in item["category"].lower()
        )
    ]
    if sort_by == "Oldest":
        shown.sort(key=lambda item: item["modified"])
    elif sort_by == "A–Z":
        shown.sort(key=lambda item: item["title"].lower())

    st.markdown(
        f'<div class="dpf-lib-count">Showing <b>{len(shown)}</b> of '
        f"{len(items)} e-book{'s' if len(items) != 1 else ''}</div>",
        unsafe_allow_html=True,
    )

    if not shown:
        st.markdown(
            """
<div class="dpf-empty">
    <div class="dpf-empty-title">No matching e-books</div>
    <p>Try a different search word or choose <b>All</b> in the category
    filters.</p>
</div>
""",
            unsafe_allow_html=True,
        )
        return

    # ---- Product grid -----------------------------------------------------
    per_row = 3
    for row_start in range(0, len(shown), per_row):
        row_items = shown[row_start:row_start + per_row]
        columns = st.columns(per_row, gap="medium")
        for offset, column in enumerate(columns):
            item_index = row_start + offset
            if offset >= len(row_items):
                continue
            with column:
                _render_library_card(row_items[offset], item_index)


# =========================================================
# SETTINGS PAGE
# =========================================================

def _settings_groq_models() -> list[str]:
    """Groq models available to this account, cached for ten minutes.

    Returns an empty list when the key is missing or the list cannot be
    fetched; the Settings page then falls back to a plain text field.
    """

    cache = st.session_state.get("groq_models_cache")
    now = time.time()
    if isinstance(cache, dict) and now - float(cache.get("at", 0)) < 600:
        return list(cache.get("models", []))

    if not groq_api_key():
        return []

    try:
        # Only chat models can write a book; leave out audio and guard models.
        models = [
            name for name in list_groq_models()
            if not any(skip in name for skip in ("whisper", "guard", "orpheus"))
        ]
    except Exception:
        models = []
    st.session_state["groq_models_cache"] = {"at": now, "models": models}
    return models


def settings_page() -> None:

    st.title("Settings")

    config = current_config()

    st.write(f"**Product folder:** `{PRODUCTS_DIR}`")
    if PUBLIC_MODE:
        st.caption(
            "This is the public version of the app. Your settings and the "
            "books you generate stay in this browser session only. Nothing "
            "is saved on the server disk or shown to other visitors."
        )
        if _public_shared_key():
            st.caption(
                "This site provides its own Groq key, so you can create "
                "e-books without entering one. The key stays on the server "
                "and is never shown."
            )
        else:
            st.caption(
                "This site's Groq key is not configured on the server yet. "
                "Product creation will work as soon as the site owner adds "
                "it — visitors do not need to provide a key."
            )
    else:
        st.caption(
            "Settings are saved in config.json next to app.py. The Groq API key "
            "is never saved there: it is read from the GROQ_API_KEY line in the "
            ".env file next to app.py (which is listed in .gitignore)."
        )

    provider_order = (
        [PROVIDER_GROQ] if PUBLIC_MODE
        else [PROVIDER_GROQ, PROVIDER_OLLAMA, PROVIDER_CUSTOM]
    )
    current_provider = config_value(config, "provider")
    provider_index = (
        provider_order.index(current_provider)
        if current_provider in provider_order
        else 0
    )

    key_ok, key_message = groq_key_status()
    groq_models = _settings_groq_models()
    current_groq_model = config_value(config, "groq_model") or GROQ_DEFAULT_MODEL
    current_effort = config_value(config, "groq_reasoning_effort") or "low"
    # Local-only widget values; in public mode these keep the current values
    # so the save block below can reuse one code path.
    ollama_url = config_value(config, "ollama_url")
    ollama_model = config_value(config, "ollama_model")
    api_base_url = config_value(config, "api_base_url")
    api_model = config_value(config, "api_model")
    api_key = ""
    api_json_mode = bool(config.get("api_json_mode", True))

    with st.container(border=True):
        with st.form("settings_form"):
            if PUBLIC_MODE:
                st.subheader("AI provider: Groq (cloud API)")
                st.caption(
                    "The public version uses Groq only. The site's key is "
                    "configured on the server and is never shown to visitors."
                )
            else:
                provider = st.radio(
                    "AI provider",
                    options=provider_order,
                    format_func=lambda value: PROVIDER_LABELS[value],
                    index=provider_index,
                    horizontal=True,
                )

                st.divider()
                st.subheader("Groq (cloud API)")
                st.caption(
                    "The default provider. Requests go through the official groq "
                    "Python SDK using the key in your .env file."
                )
            if key_ok:
                st.success(key_message)
            else:
                st.warning(key_message)

            if groq_models:
                model_choices = list(groq_models)
                if current_groq_model not in model_choices:
                    model_choices.insert(0, current_groq_model)
                groq_model = st.selectbox(
                    (
                        "Groq model (available to this site)"
                        if PUBLIC_MODE
                        else "Groq model (available to your account)"
                    ),
                    model_choices,
                    index=model_choices.index(current_groq_model),
                    help=(
                        "Read live from the site's Groq key. Models marked "
                        "whisper, guard or orpheus are not chat models."
                        if PUBLIC_MODE
                        else "Read live from your Groq account. Models marked "
                        "whisper, guard or orpheus are not chat models."
                    ),
                )
            else:
                groq_model = st.text_input(
                    "Groq model",
                    value=current_groq_model,
                    help=(
                        "The account's model list could not be loaded (no key "
                        "or offline). For example openai/gpt-oss-120b."
                    ),
                )

            groq_effort = st.selectbox(
                "Reasoning effort (gpt-oss models)",
                GROQ_REASONING_EFFORTS,
                index=(
                    GROQ_REASONING_EFFORTS.index(current_effort)
                    if current_effort in GROQ_REASONING_EFFORTS
                    else 0
                ),
                help=(
                    "How much hidden reasoning gpt-oss models do before "
                    "answering. Low is fastest and leaves more of the token "
                    "budget for the visible text. Ignored by other models."
                ),
            )

            groq_json_mode = st.checkbox(
                "Ask Groq for JSON mode",
                value=bool(config.get("groq_json_mode", True)),
                help=(
                    "Used for the planning steps. If a model rejects JSON "
                    "mode the app retries without it and still extracts JSON."
                ),
            )

            # Local-only providers. A public website offers Groq only, so the
            # server can never be pointed at localhost or an arbitrary URL.
            if not PUBLIC_MODE:
                st.divider()
                st.subheader("Ollama (local)")
                st.caption("Optional alternative provider. Not used unless selected above.")

                ollama_url = st.text_input(
                    "Ollama endpoint",
                    value=config_value(config, "ollama_url"),
                    help=(
                        "The full generate URL, for example "
                        "http://localhost:11434/api/generate"
                    ),
                )

                ollama_model = st.text_input(
                    "Ollama model",
                    value=config_value(config, "ollama_model"),
                    help="Must be a model you have already pulled with 'ollama pull'.",
                )

                st.divider()
                st.subheader("Custom API (OpenAI-compatible)")
                st.caption(
                    "Optional alternative provider: OpenAI, OpenRouter, Together, "
                    "Mistral, LM Studio, llama.cpp and similar services. Groq "
                    "does not need this section; use the Groq section above."
                )

                api_base_url = st.text_input(
                    "API base URL",
                    value=config_value(config, "api_base_url"),
                    help=(
                        "For example https://api.openai.com/v1 or "
                        "http://localhost:1234/v1 for LM Studio. "
                        "/chat/completions is added automatically."
                    ),
                )

                api_model = st.text_input(
                    "API model name",
                    value=config_value(config, "api_model"),
                    help=(
                        "For example gpt-4o-mini, llama-3.3-70b-versatile "
                        "or a local model name."
                    ),
                )

                has_saved_api_key = bool(config_value(config, "api_key"))
                api_key = st.text_input(
                    "API key (custom API only)",
                    value="",
                    type="password",
                    help=(
                        "Leave empty to keep the saved key "
                        + ("(a key is saved). " if has_saved_api_key else "(none saved). ")
                        + "A key typed here is stored in plain text in config.json. "
                        "It is not used for Groq."
                    ),
                )

                api_json_mode = st.checkbox(
                    "Ask the custom API for JSON mode",
                    value=bool(config.get("api_json_mode", True)),
                    help=(
                        "Turn this off if your provider rejects JSON mode. "
                        "The app will still extract JSON from the reply."
                    ),
                )

            saved = st.form_submit_button(
                "Save settings",
                type="primary",
                use_container_width=True,
            )

    if saved:
        new_config = dict(config)
        if PUBLIC_MODE:
            # Session-only settings: nothing is written to the server disk and
            # the provider stays Groq. The key is never part of the settings;
            # it stays in the server's environment configuration.
            new_config.update({
                "provider": PROVIDER_GROQ,
                "groq_model": groq_model.strip() or GROQ_DEFAULT_MODEL,
                "groq_reasoning_effort": groq_effort,
                "groq_json_mode": bool(groq_json_mode),
                "api_key": "",
            })
            st.session_state["config"] = new_config
            st.session_state.pop("connection_result", None)
            st.session_state["settings_saved"] = True
            # The sidebar is drawn before this page, so rerun to refresh it.
            st.rerun()
        else:
            new_config.update({
                "provider": provider,
                "groq_model": groq_model.strip() or GROQ_DEFAULT_MODEL,
                "groq_reasoning_effort": groq_effort,
                "groq_json_mode": bool(groq_json_mode),
                "ollama_url": ollama_url.strip(),
                "ollama_model": ollama_model.strip(),
                "api_base_url": api_base_url.strip(),
                "api_model": api_model.strip(),
                # A blank field keeps whatever custom-API key was saved before.
                "api_key": api_key.strip() or config_value(config, "api_key"),
                "api_json_mode": bool(api_json_mode),
            })

            try:
                save_config(new_config)
                st.session_state["config"] = new_config
                st.session_state.pop("connection_result", None)
                st.session_state["settings_saved"] = True
                # The sidebar is drawn before this page, so rerun to refresh it.
                st.rerun()
            except Exception as exc:
                st.error(f"Could not save settings: {exc}")

    if st.session_state.pop("settings_saved", False):
        st.success("Settings saved.")

    if PUBLIC_MODE:
        if st.button("Reset settings to defaults"):
            st.session_state["config"] = dict(DEFAULT_CONFIG)
            st.session_state.pop("connection_result", None)
            st.rerun()
    elif st.button("Reset settings to defaults"):
        save_config(dict(DEFAULT_CONFIG))
        st.session_state["config"] = dict(DEFAULT_CONFIG)
        st.session_state.pop("connection_result", None)
        st.rerun()

    st.divider()
    st.subheader("Connection test")
    active = active_provider()
    active_config = current_config()
    st.write(f"Testing: **{PROVIDER_LABELS[active]}**")

    if active == PROVIDER_GROQ:
        st.write("Endpoint: `https://api.groq.com` via the official groq SDK")
        st.write(f"Model: `{config_value(active_config, 'groq_model') or GROQ_DEFAULT_MODEL}`")
        if PUBLIC_MODE:
            if _public_shared_key():
                st.write("API key: configured on the server (hidden)")
            else:
                st.write("API key: **not configured**")
        else:
            st.write("API key: " + ("loaded from .env" if key_ok else "**not set**"))
        if not key_ok:
            st.warning(key_message)
    elif active == PROVIDER_CUSTOM:
        st.write(
            f"Endpoint: `{build_preview_url(config_value(active_config, 'api_base_url'))}`"
        )
        st.write(f"Model: `{config_value(active_config, 'api_model') or 'not set'}`")
    else:
        st.write(f"Endpoint: `{config_value(active_config, 'ollama_url')}`")
        st.write(f"Model: `{config_value(active_config, 'ollama_model')}`")

    if st.button("Test connection", use_container_width=True):
        with st.spinner("Testing the connection..."):
            connected, message = check_ai_connection()
        st.session_state["connection_result"] = (connected, message)

    result = st.session_state.get("connection_result")
    if result:
        connected, message = result
        if connected:
            st.success(message)
        else:
            st.error(message)

    if PUBLIC_MODE:
        st.caption(
            "This public copy uses the site's own Groq key, kept on the "
            "server and never written to a file, shown on screen, sent to the "
            "browser or used anywhere except Groq's API. No visitor ever "
            "needs a key of their own."
        )
    else:
        st.caption(
            "Groq needs a key in .env (GROQ_API_KEY=...). The Groq key is never "
            "written to config.json, shown on screen or sent anywhere except "
            "Groq's API."
        )


# =========================================================
# APP ENTRY POINT
# =========================================================

def main() -> None:

    inject_css()
    page = show_top_nav()

    if page == "Create Product":
        home_page()
    elif page == "Product Library":
        library_page()
    else:
        settings_page()


if __name__ == "__main__":
    main()
