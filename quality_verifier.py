"""Source-backed fact verification for Digital Product Factory.

The verifier has four separate steps so an AI answer is never treated as proof:

1. Extract externally checkable claims from a chapter.
2. Search the public web and fetch reliable candidate pages (official first,
   reference works second).
3. Ask the AI to compare each claim with the fetched passages ONLY. It must
   return a status plus an exact quote and the id of the source it used.
4. Check the returned quote against the fetched source text. If it is not
   really there, the claim is downgraded to "unsupported".

A claim can therefore only be "verified" or "contradicted" when a fetched,
reliable source contains the quoted evidence. Search snippets are never used as
proof, and nothing is marked verified when the web lookup failed.
"""

from __future__ import annotations

import hashlib
import html
import io
import ipaddress
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Callable

try:  # PDFs are common for government instructions. pypdf is optional.
    from pypdf import PdfReader
except Exception:  # pragma: no cover - only hit when dependency is missing
    PdfReader = None  # type: ignore[assignment]


SEARCH_URL = "https://html.duckduckgo.com/html/"
SEARCH_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
SEARCH_TIMEOUT = 15
FETCH_TIMEOUT = 15
FETCH_MAX_BYTES = 6_000_000
MAX_RESULTS = 10
MAX_CLAIMS_PER_CHAPTER = 4
MAX_CLAIMS_PER_BOOK = 16
MAX_SOURCES_PER_CLAIM = 3
MAX_EVIDENCE_CHARS = 1500
MAX_PDF_PAGES = 30

# Official / primary sources are preferred. Reference works are accepted when
# no official page answers the question. Everything else is ignored as proof.
OFFICIAL_HOST_SUFFIXES = (
    "who.int",
    "un.org",
    "unicef.org",
    "undp.org",
    "unesco.org",
    "ilo.org",
    "worldbank.org",
    "imf.org",
    "oecd.org",
    "europa.eu",
    "adb.org",
)
REFERENCE_HOSTS = (
    "wikipedia.org",
    "britannica.com",
    "reuters.com",
    "bbc.com",
    "bbc.co.uk",
    "dawn.com",
    "tribune.com.pk",
    "nation.com.pk",
    "businessrecorder.com",
)

_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am",
    "an", "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours", "yourself", "yourselves",
}

_CLAIM_SIGNAL_RE = re.compile(
    r"\b(?:always|never|every|all|most|usually|typically|generally|must|"
    r"requires?|required|only|fees?|deadline|eligib\w*|age\s+limit|"
    r"exams?|examinations?|tests?|syllabus|apply|applies|application|"
    r"applications|publish(?:es|ed)?|issues?|issued|valid|law|rule|rules|"
    r"policy|policies|government|commission|portal|bank|tax|salary|price|"
    r"automatically|disqualif\w*|reject\w*)\b|\d",
    re.IGNORECASE,
)

_ADVICE_START_RE = re.compile(
    r"^(?:you\s+(?:should|can|may|need\s+to|must\s+not)\b|"
    r"(?:bookmark|create|keep|set|use|start|prepare|spend|write|draft|make|"
    r"check|double[- ]check|download|highlight|mark|gather|schedule|"
    r"complete|update|apply\s+(?:early|now|online)|choose|pick|select)\b)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Source classification and fetching
# ---------------------------------------------------------------------------

def source_tier(url: str) -> str:
    """Return "official", "reference" or "other" for a source URL."""

    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower().strip(".")
    except ValueError:
        return "other"
    if not host:
        return "other"

    if re.search(r"(?:^|\.)(?:gov|mil)\.[a-z]{2,}(?:\.[a-z]{2,})?$", host):
        return "official"
    if re.search(r"(?:^|\.)(?:edu|ac)\.[a-z]{2,}(?:\.[a-z]{2,})?$", host):
        return "official"
    if host.endswith(OFFICIAL_HOST_SUFFIXES):
        return "official"
    if host == "gov" or host.endswith(".gov"):
        return "official"
    if any(host == ref or host.endswith("." + ref) for ref in REFERENCE_HOSTS):
        return "reference"
    return "other"


def _is_fetchable_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    if parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (address.is_private or address.is_loopback or address.is_reserved)


class _VisibleTextParser(HTMLParser):
    """Small dependency-free visible-text extractor."""

    _BLOCKS = {
        "p", "div", "section", "article", "main", "header", "footer", "li",
        "ul", "ol", "table", "tr", "h1", "h2", "h3", "h4", "h5", "h6",
        "br", "hr", "blockquote", "pre", "aside", "nav",
    }
    _SKIP = {"script", "style", "noscript", "svg", "template", "canvas"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        if tag in self._BLOCKS and self._skip_depth == 0:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
        if tag in self._BLOCKS and self._skip_depth == 0:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if not self._skip_depth:
            self.parts.append(data)


def _html_to_text(raw: str) -> tuple[str, str]:
    parser = _VisibleTextParser()
    try:
        parser.feed(raw)
        parser.close()
    except Exception:
        # Malformed HTML: fall back to a conservative tag strip.
        text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
        text = re.sub(r"<[^>]+>", " ", text)
        return _tidy_text(html.unescape(text)), ""
    title = " ".join("".join(parser.title_parts).split())
    return _tidy_text("".join(parser.parts)), title


def _tidy_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _decode_bytes(data: bytes, content_type: str) -> str:
    match = re.search(r"charset=([\w\-]+)", content_type or "", re.IGNORECASE)
    candidates = [match.group(1)] if match else []
    candidates += ["utf-8", "cp1252", "latin-1"]
    for encoding in candidates:
        try:
            return data.decode(encoding, errors="replace")
        except LookupError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf_text(data: bytes) -> tuple[str, str]:
    if PdfReader is None:
        return "", ""
    try:
        reader = PdfReader(io.BytesIO(data))
        parts: list[str] = []
        for page in reader.pages[:MAX_PDF_PAGES]:
            try:
                parts.append(page.extract_text() or "")
            except Exception:
                continue
        meta_title = ""
        try:
            metadata = reader.metadata
            if metadata and metadata.title:
                meta_title = str(metadata.title)
        except Exception:
            pass
        return _tidy_text("\n".join(parts)), meta_title
    except Exception:
        return "", ""


def fetch_source(url: str, timeout: float = FETCH_TIMEOUT) -> dict[str, Any]:
    """Download a public page or PDF and return its visible text."""

    if not _is_fetchable_url(url):
        raise ValueError("Not a fetchable public URL.")
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": SEARCH_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.8",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        final_url = response.geturl() or url
        content_type = response.headers.get("Content-Type", "")
        data = response.read(FETCH_MAX_BYTES + 1)
    if len(data) > FETCH_MAX_BYTES:
        data = data[:FETCH_MAX_BYTES]

    looks_pdf = (
        data[:5] == b"%PDF-"
        or "application/pdf" in content_type.lower()
        or urllib.parse.urlparse(final_url).path.lower().endswith(".pdf")
    )
    if looks_pdf:
        text, title = _extract_pdf_text(data)
        if not text.strip():
            raise ValueError("The PDF had no extractable text.")
        return {
            "url": final_url,
            "requested_url": url,
            "title": title or urllib.parse.unquote(
                final_url.rsplit("/", 1)[-1].replace("_", " ")
            ),
            "text": text,
            "content_type": "application/pdf",
        }

    raw = _decode_bytes(data, content_type)
    text, title = _html_to_text(raw)
    if not text.strip():
        raise ValueError("The page had no visible text.")
    return {
        "url": final_url,
        "requested_url": url,
        "title": title or final_url,
        "text": text,
        "content_type": content_type or "text/html",
    }


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def _decode_search_link(href: str) -> str:
    href = html.unescape(href).strip()
    if href.startswith("//"):
        href = "https:" + href
    if "duckduckgo.com/l/" in href:
        query = urllib.parse.urlparse(href).query
        target = urllib.parse.parse_qs(query).get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)
    return href


def _strip_tags(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def parse_search_results(page: str, limit: int = MAX_RESULTS) -> list[dict[str, str]]:
    """Parse DuckDuckGo HTML results into title/url/snippet records."""

    results: list[dict[str, str]] = []
    seen: set[str] = set()
    matches = list(re.finditer(r'<a\b[^>]*class="result__a"[^>]*>.*?</a>', page, re.S | re.I))
    for index, match in enumerate(matches):
        anchor = match.group(0)
        href_match = re.search(r'\bhref="([^"]+)"', anchor, re.I)
        if not href_match:
            continue
        url = _decode_search_link(href_match.group(1))
        title = _strip_tags(anchor)
        if not _is_fetchable_url(url) or url in seen:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(page)
        tail = page[match.end(): min(end, match.end() + 4000)]
        snippet_match = re.search(
            r'<(?:a|div)\b[^>]*class="result__snippet"[^>]*>(.*?)</(?:a|div)>',
            tail,
            re.S | re.I,
        )
        snippet = _strip_tags(snippet_match.group(1)) if snippet_match else ""
        seen.add(url)
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= limit:
            break
    return results


SEARCH_LITE_URL = "https://lite.duckduckgo.com/lite/"
WIKIPEDIA_SEARCH_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_USER_AGENT = (
    "DigitalProductFactoryFactChecker/1.0 (source-backed e-book fact checking)"
)
SEARCH_COOLDOWN = 90.0
_challenged_until: dict[str, float] = {}


class SearchBlockedError(RuntimeError):
    """Every search engine was blocked, challenged or unreachable."""


class SearchChallengeError(SearchBlockedError):
    """One engine returned a bot-challenge page instead of results."""


def _fetch_search_page(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
    request = urllib.request.Request(
        url,
        headers=headers or {
            "User-Agent": SEARCH_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.8",
        },
    )
    with urllib.request.urlopen(request, timeout=SEARCH_TIMEOUT) as response:
        status = getattr(response, "status", None) or response.getcode() or 200
        page = response.read(2_000_000).decode("utf-8", errors="replace")
    return int(status), page


def _looks_like_search_challenge(status: int, page: str, parsed_count: int) -> bool:
    """True when a search page is a bot challenge rather than real results."""

    if status in (202, 403, 429, 503):
        return True
    if parsed_count > 0:
        return False
    head = page[:8000].lower()
    markers = (
        "bots use duckduckgo too",
        "anomaly-modal",
        "challenge to confirm",
        "unusual traffic",
        "verify you are human",
        "captcha",
    )
    return any(marker in head for marker in markers)


def parse_lite_results(page: str, limit: int = MAX_RESULTS) -> list[dict[str, str]]:
    """Parse DuckDuckGo Lite results into title/url/snippet records."""

    results: list[dict[str, str]] = []
    seen: set[str] = set()
    matches = list(re.finditer(
        r"<a\b[^>]*class=['\"]result-link['\"][^>]*>.*?</a>",
        page,
        re.S | re.I,
    ))
    for index, match in enumerate(matches):
        anchor = match.group(0)
        href_match = re.search(r'\bhref=["\']([^"\']+)["\']', anchor, re.I)
        if not href_match:
            continue
        url = _decode_search_link(href_match.group(1))
        title = _strip_tags(anchor)
        if not _is_fetchable_url(url) or url in seen:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(page)
        tail = page[match.end(): min(end, match.end() + 3000)]
        snippet_match = re.search(
            r"class=['\"]result-snippet['\"][^>]*>(.*?)</t[dh]>",
            tail,
            re.S | re.I,
        )
        snippet = _strip_tags(snippet_match.group(1)) if snippet_match else ""
        seen.add(url)
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= limit:
            break
    return results


def _wikipedia_search(query: str, limit: int) -> list[dict[str, str]]:
    """Reference-work fallback through Wikipedia's public search API."""

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "format": "json",
        "srlimit": str(min(limit, 10)),
    }
    url = WIKIPEDIA_SEARCH_URL + "?" + urllib.parse.urlencode(params)
    _, raw = _fetch_search_page(
        url,
        headers={"User-Agent": WIKIPEDIA_USER_AGENT, "Accept": "application/json"},
    )
    data = json.loads(raw)
    hits = data.get("query", {}).get("search", []) if isinstance(data, dict) else []
    results: list[dict[str, str]] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        title = str(hit.get("title", "")).strip()
        if not title:
            continue
        results.append({
            "title": title,
            "url": "https://en.wikipedia.org/wiki/"
                   + urllib.parse.quote(title.replace(" ", "_")),
            "snippet": _strip_tags(str(hit.get("snippet", ""))),
            "engine": "wikipedia",
        })
        if len(results) >= limit:
            break
    return results


def web_search(query: str, limit: int = MAX_RESULTS) -> list[dict[str, str]]:
    """Search the public web through a small chain of engines.

    DuckDuckGo HTML first, DuckDuckGo Lite second, Wikipedia's search API as a
    reference fallback. A blocked or challenged engine is reported as an error
    rather than as an empty result, so the fact-checker can say it could not
    search instead of pretending claims were unsupported. An engine that has
    just challenged us is skipped for a short cooldown.
    """

    query = " ".join(str(query).split())[:400]
    if not query:
        return []
    now = time.monotonic()
    errors: list[str] = []

    engines = [
        ("duckduckgo", SEARCH_URL, parse_search_results),
        ("duckduckgo-lite", SEARCH_LITE_URL, parse_lite_results),
    ]
    for name, base_url, parser in engines:
        if now < _challenged_until.get(name, 0.0):
            errors.append(f"{name}: skipped after a recent bot challenge")
            continue
        try:
            url = base_url + "?" + urllib.parse.urlencode({"q": query})
            status, page = _fetch_search_page(url)
            results = parser(page, limit=limit)
            if _looks_like_search_challenge(status, page, len(results)):
                raise SearchChallengeError(
                    f"returned HTTP {status} bot challenge instead of results"
                )
            return results
        except Exception as exc:
            if isinstance(exc, SearchChallengeError):
                _challenged_until[name] = now + SEARCH_COOLDOWN
            errors.append(f"{name}: {str(exc)[:160]}")

    # Reference fallback: Wikipedia's API (reliable, no scraping challenge).
    try:
        results = _wikipedia_search(query, limit=limit)
        if results:
            return results
        errors.append("wikipedia: no matching articles")
    except Exception as exc:
        errors.append(f"wikipedia: {str(exc)[:160]}")

    raise SearchBlockedError(
        "No search engine could be used (" + "; ".join(errors[:3]) + ")"
    )


# ---------------------------------------------------------------------------
# Evidence excerpts and quote validation
# ---------------------------------------------------------------------------

def _content_terms(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if len(word) >= 3 and word not in _STOPWORDS]


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [" ".join(part.split()) for part in parts if part.strip()]


def _relevant_excerpt(text: str, query: str, claim: str, max_chars: int = MAX_EVIDENCE_CHARS) -> str:
    """Return the passage of a source that best matches the query and claim."""

    sentences = _split_sentences(text)
    if not sentences:
        return ""
    terms = set(_content_terms(query + " " + claim))
    scored: list[tuple[float, int, str]] = []
    for index, sentence in enumerate(sentences):
        words = _content_terms(sentence)
        if not words:
            continue
        overlap = sum(1 for word in words if word in terms)
        score = overlap / (len(words) ** 0.5)
        scored.append((score, index, sentence))

    best_score, best_index, _ = max(scored, key=lambda item: (item[0], -item[1]))
    if best_score <= 0:
        chosen = sentences[:8]
    else:
        # Include one sentence before and after the best match for context.
        chosen = sentences[max(0, best_index - 1): best_index + 3]
    excerpt = " ".join(chosen)
    if len(excerpt) > max_chars:
        excerpt = excerpt[:max_chars].rsplit(" ", 1)[0] + "..."
    return excerpt


def _normalise_for_quote(text: str) -> str:
    # Footnote/citation markers such as "[c]" or "[12]" sit inside Wikipedia
    # sentences without changing their meaning; ignore them on both sides.
    cleaned = re.sub(r"\[[^\[\]]{1,20}\]", " ", str(text).lower())
    return " ".join(re.findall(r"[a-z0-9]+", cleaned))


def quote_found_in_source(quote: str, source_text: str) -> bool:
    """True when at least three consecutive words of quote occur in source."""

    normal_quote = _normalise_for_quote(quote)
    normal_source = _normalise_for_quote(source_text)
    quote_words = normal_quote.split()
    if len(quote_words) < 3 or len(quote_words) > 120:
        return False
    return f" {normal_quote} " in f" {normal_source} "


# ---------------------------------------------------------------------------
# Claim extraction
# ---------------------------------------------------------------------------

_CLAIM_PROMPT = """You extract factual claims from one chapter of a practical e-book so
they can be checked against real sources.

BOOK TOPIC: {topic}
TARGET AUDIENCE: {audience}
COUNTRY: {country}
CHAPTER: {chapter_title}

Extract at most {limit} claims that an external source could confirm or refute:
rules, official procedures, eligibility, fees, deadlines, exam or interview
formats, statistics, dates, or statements about what an organisation, website,
bank, government body or process does, requires or publishes.

Do NOT extract:
- advice, opinions or motivational statements ("save every month", "be clear");
- predictions or promises about the reader's results;
- anything inside a clearly labelled fictional example;
- claims that only talk about the chapter itself.

A COUNTRY-CONTEXT guide is not a citable source. For every claim give:
- "claim": one short sentence in your own words;
- "quote": the exact sentence from the chapter (copy it word for word);
- "query": 4 to 10 search keywords that would find an official or reference
  source (keep names, numbers, grades and dates; no site: operator).

Return ONLY valid JSON:
{{"claims": [{{"claim": "...", "quote": "...", "query": "..."}}]}}

CHAPTER TEXT:
{chapter_text}
"""


def _fallback_claim_candidates(text: str) -> list[dict[str, str]]:
    """Deterministic candidates used if the model extracts too few claims.

    These are deliberately conservative: a sentence needs a factual signal and
    must not look like direct advice or sit inside a fictional example.
    """

    candidates: list[dict[str, str]] = []
    example_active = False
    exercise_active = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        lower = line.lower()
        if re.match(r"^[*_#\s]*example\b", lower):
            example_active = True
            exercise_active = False
            continue
        if re.match(r"^[*_#\s]*(?:chapter\s+)?takeaway\b", lower):
            example_active = False
            exercise_active = False
            continue
        if re.match(r"^[*_#\s]*(?:practice\s+)?exercise\b", lower):
            example_active = False
            exercise_active = True
            continue
        if example_active or exercise_active:
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", line)
        for sentence in _split_sentences(line):
            clean = sentence.strip("*_ ")
            words = re.findall(r"[A-Za-z0-9']+", clean)
            if not (8 <= len(words) <= 45) or clean.endswith("?"):
                continue
            if _ADVICE_START_RE.match(clean) or clean.count("[") >= 2:
                continue
            if not _CLAIM_SIGNAL_RE.search(clean):
                continue
            query_terms: list[str] = []
            for term in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", clean):
                if term.lower() not in _STOPWORDS and term.lower() not in query_terms:
                    query_terms.append(term.lower())
                if len(query_terms) >= 9:
                    break
            candidates.append({
                "claim": clean,
                "quote": clean,
                "query": " ".join(query_terms),
                "extractor": "rule",
            })
            if len(candidates) >= 6:
                return candidates
    return candidates


def _norm_claim_key(value: str) -> str:
    return _normalise_for_quote(value)[:300]


def _sentence_in_text(quote: str, text: str) -> bool:
    quote_words = _normalise_for_quote(quote).split()
    if len(quote_words) < 4:
        return False
    return f" {' '.join(quote_words)} " in f" {_normalise_for_quote(text)} "


def _valid_extracted_claims(
    parsed: Any,
    text: str,
    limit: int,
) -> list[dict[str, str]]:
    raw_claims = parsed.get("claims") if isinstance(parsed, dict) else None
    if not isinstance(raw_claims, list):
        return []
    claims: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        claim = " ".join(str(item.get("claim", "")).split())
        quote = " ".join(str(item.get("quote", "")).split())
        query = " ".join(str(item.get("query", "")).split())
        if len(claim.split()) < 4 or not query:
            continue
        # The quote must really come from the chapter, so the model cannot
        # smuggle in a claim the book never made.
        if quote and not _sentence_in_text(quote, text):
            quote = ""
        key = _norm_claim_key(claim)
        if not key or key in seen:
            continue
        seen.add(key)
        claims.append({
            "claim": claim,
            "quote": quote,
            "query": query[:240],
            "extractor": "ai",
        })
        if len(claims) >= limit:
            break
    return claims


# ---------------------------------------------------------------------------
# Adjudication against fetched evidence
# ---------------------------------------------------------------------------

_ADJUDICATE_PROMPT = """You are checking factual claims against SOURCE EXCERPTS that
were downloaded from real web pages. The excerpts below are your ONLY evidence.

For each claim, choose exactly one status:
- "verified": a source explicitly supports the claim (or a close paraphrase of it);
- "contradicted": a source explicitly states something different (different rule,
  number, grade, date, eligibility condition or procedure);
- "unsupported": the excerpts do not establish the claim either way.

Rules:
1. Never use your own background knowledge. If the excerpts do not contain the
   answer, return "unsupported".
2. For "verified" or "contradicted", copy an exact supporting quotation (up to
   50 words) from ONE source and give that source's id. Each source heading says
   which claim it was retrieved for; only use a source listed for that same
   claim. The quote must appear word for word in the excerpt. A search-result
   snippet is not a source.
3. A source about a different country, exam, organisation or year does not
   verify the claim. Check that the source is relevant. The book is written for
   BOOK COUNTRY (below): if a source is clearly about another country's
   institutions (for example another country's police, army, civil service or
   agencies), it must NOT verify or contradict a claim about recruitment rules,
   procedures or institutions in BOOK COUNTRY. When relevance is doubtful,
   return "unsupported".
4. Absence of a rule from one page is not proof that the claim is false. It is
   "unsupported" unless the source explicitly says the opposite.
5. Do not flag generic advice; these claims were already selected as checkable.

BOOK COUNTRY: {country}

SOURCES:
{sources_block}

CLAIMS:
{claims_block}

Return ONLY valid JSON:
{{"verdicts": [
  {{"claim_id": "C1", "status": "verified|contradicted|unsupported",
    "source_id": "S1", "evidence_quote": "exact words from S1",
    "reason": "one sentence explaining the match or gap"}}
]}}
"""


def _build_sources_block(claim_sources: list[list[dict[str, Any]]]) -> tuple[str, dict[str, dict[str, Any]], dict[str, str]]:
    """Assign S ids to fetched sources and map claim ids to source ids."""

    block_parts: list[str] = []
    sources_by_id: dict[str, dict[str, Any]] = {}
    claim_source_ids: dict[str, str] = {}
    next_id = 1
    for claim_index, sources in enumerate(claim_sources, start=1):
        claim_id = f"C{claim_index}"
        ids: list[str] = []
        for source in sources:
            source_id = f"S{next_id}"
            next_id += 1
            sources_by_id[source_id] = source
            ids.append(source_id)
            block_parts.append(
                f"[{source_id}] (retrieved for {claim_id}) "
                f"{source.get('title') or source.get('domain', 'Source')}\n"
                f"URL: {source['url']}\n"
                f"TYPE: {source.get('tier', 'official')}\n"
                f"EXCERPT: {source.get('excerpt', '')}\n"
            )
        if ids:
            claim_source_ids[claim_id] = ids
    return "\n".join(block_parts), sources_by_id, claim_source_ids


# ---------------------------------------------------------------------------
# Deterministic country guard
# ---------------------------------------------------------------------------
# The adjudication prompt tells the model to reject a source that is about a
# different country. Weaker selectable models do not always follow that
# instruction, so a clear-cut mismatch is downgraded here as well: a source
# that never mentions the book's country and names another country repeatedly
# (or in its title) cannot verify or contradict a claim in this book.
# Matching is prefix-based ("India" also counts "Indian").

_COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "Pakistan": ("Pakistan",),
    "India": ("India",),
    "Bangladesh": ("Bangladesh",),
    "Afghanistan": ("Afghanistan",),
    "Iran": ("Iran",),
    "China": ("China",),
    "United States": ("United States", "USA", "U.S.A.", "U.S.", "America"),
    "United Kingdom": ("United Kingdom", "UK", "U.K.", "Britain", "British"),
    "Canada": ("Canada",),
    "Australia": ("Australia",),
    "New Zealand": ("New Zealand",),
    "Saudi Arabia": ("Saudi Arabia",),
    "United Arab Emirates": ("United Arab Emirates", "UAE", "U.A.E.", "Emirati"),
    "Qatar": ("Qatar",),
    "Kuwait": ("Kuwait",),
    "Oman": ("Oman",),
    "Bahrain": ("Bahrain",),
    "Iraq": ("Iraq",),
    "Turkey": ("Turkey",),
    "Sri Lanka": ("Sri Lanka",),
    "Nepal": ("Nepal",),
    "Indonesia": ("Indonesia",),
    "Malaysia": ("Malaysia",),
    "Singapore": ("Singapore",),
    "Philippines": ("Philippines",),
    "Vietnam": ("Vietnam",),
    "Thailand": ("Thailand",),
    "Japan": ("Japan",),
    "South Korea": ("South Korea",),
    "Germany": ("Germany",),
    "France": ("France",),
    "Italy": ("Italy",),
    "Spain": ("Spain",),
    "Portugal": ("Portugal",),
    "Netherlands": ("Netherlands",),
    "Belgium": ("Belgium",),
    "Switzerland": ("Switzerland",),
    "Austria": ("Austria",),
    "Sweden": ("Sweden",),
    "Norway": ("Norway",),
    "Denmark": ("Denmark",),
    "Poland": ("Poland",),
    "Greece": ("Greece",),
    "Ireland": ("Ireland",),
    "Russia": ("Russia",),
    "Ukraine": ("Ukraine",),
    "South Africa": ("South Africa",),
    "Nigeria": ("Nigeria",),
    "Kenya": ("Kenya",),
    "Ghana": ("Ghana",),
    "Egypt": ("Egypt",),
    "Morocco": ("Morocco",),
    "Algeria": ("Algeria",),
    "Ethiopia": ("Ethiopia",),
    "Tanzania": ("Tanzania",),
    "Uganda": ("Uganda",),
    "Zimbabwe": ("Zimbabwe",),
    "Brazil": ("Brazil",),
    "Mexico": ("Mexico",),
    "Argentina": ("Argentina",),
    "Chile": ("Chile",),
    "Colombia": ("Colombia",),
    "Peru": ("Peru",),
}

_COUNTRY_REGEX: dict[str, re.Pattern[str]] = {
    name: re.compile(
        r"\b(?:"
        + "|".join(re.escape(alias) for alias in sorted(aliases, key=len, reverse=True))
        + ")",
        re.IGNORECASE,
    )
    for name, aliases in _COUNTRY_ALIASES.items()
}


def _country_pattern(country: str) -> re.Pattern[str] | None:
    """Regex for the book's country, or None when no country is set."""

    key = " ".join(str(country or "").split()).lower()
    if not key or key in {"not specified", "none", "n/a"}:
        return None
    for canonical, pattern in _COUNTRY_REGEX.items():
        if key == canonical.lower() or any(
            key == alias.lower() for alias in _COUNTRY_ALIASES[canonical]
        ):
            return pattern
    # A country outside the list still gets a simple mention check.
    return re.compile(r"\b" + re.escape(" ".join(str(country).split())), re.IGNORECASE)


def _foreign_country_mismatch(source: dict[str, Any], country: str) -> str:
    """Return the other country's name when the source is clearly about it."""

    book_pattern = _country_pattern(country)
    if book_pattern is None:
        return ""
    title = str(source.get("title") or "")
    haystack = f"{title}\n{source.get('text') or ''}"
    if book_pattern.search(haystack):
        return ""
    best_name, best_count, best_in_title = "", 0, False
    for name, pattern in _COUNTRY_REGEX.items():
        if pattern.pattern == book_pattern.pattern:
            continue
        count = len(pattern.findall(haystack))
        if not count:
            continue
        in_title = bool(pattern.search(title))
        if (count, in_title) > (best_count, best_in_title):
            best_name, best_count, best_in_title = name, count, in_title
    if best_name and (best_count >= 2 or best_in_title):
        return best_name
    return ""


def _validated_verdict(
    verdict: Any,
    claim_id: str,
    allowed_source_ids: list[str],
    sources_by_id: dict[str, dict[str, Any]],
    country: str = "",
) -> dict[str, Any]:
    if not isinstance(verdict, dict):
        return {"status": "unsupported", "reason": "No verdict was returned."}
    status = str(verdict.get("status", "unsupported")).strip().lower()
    if status not in ("verified", "contradicted", "unsupported"):
        status = "unsupported"
    reason = " ".join(str(verdict.get("reason", "")).split())[:500]
    source_id = str(verdict.get("source_id", "")).strip().upper()
    quote = " ".join(str(verdict.get("evidence_quote", "")).split())[:700]

    if status == "unsupported":
        return {"status": "unsupported", "reason": reason or "No source established the claim."}

    source = sources_by_id.get(source_id)
    if source is None or source_id not in allowed_source_ids:
        return {
            "status": "unsupported",
            "reason": (
                "The checker cited a source that was not retrieved for this claim, "
                "so the claim is not verified."
            ),
        }
    if not quote_found_in_source(quote, source.get("text", "")):
        return {
            "status": "unsupported",
            "reason": (
                "The checker's quotation could not be found in the fetched source, "
                "so the claim is not verified."
            ),
            "searched_source": source.get("url", ""),
        }
    other_country = _foreign_country_mismatch(source, country)
    if other_country:
        return {
            "status": "unsupported",
            "reason": (
                f"The source is about {other_country}, not {country}, so it "
                "cannot verify or contradict a claim in this book."
            ),
            "searched_source": source.get("url", ""),
        }
    return {
        "status": status,
        "reason": reason or (
            "The quoted source passage supports the claim."
            if status == "verified"
            else "The quoted source passage contradicts the claim."
        ),
        "source_id": source_id,
        "source_url": source.get("url", ""),
        "source_title": source.get("title", ""),
        "source_domain": source.get("domain", ""),
        "source_tier": source.get("tier", ""),
        "evidence_quote": quote,
        "source_text": source.get("text", ""),
    }


def wikipedia_search(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Public reference-search fallback (Wikipedia API)."""

    return _wikipedia_search(query, limit)


# ---------------------------------------------------------------------------
# Main verifier
# ---------------------------------------------------------------------------

class FactVerifier:
    """Cache-aware source-backed fact checker.

    Parameters are injectable so tests (and offline runs) can supply fake
    search/fetch/AI functions without touching the network.
    """

    def __init__(
        self,
        ask_ai: Callable[..., str],
        search_fn: Callable[[str], list[dict[str, str]]] | None = None,
        fetch_fn: Callable[[str], dict[str, Any]] | None = None,
        reference_fn: Callable[..., list[dict[str, str]]] | None = None,
        status_cb: Callable[[str], None] | None = None,
        max_claims_per_chapter: int = MAX_CLAIMS_PER_CHAPTER,
        max_claims_per_book: int = MAX_CLAIMS_PER_BOOK,
    ) -> None:
        self.ask_ai = ask_ai
        self.search_fn = search_fn or web_search
        self.fetch_fn = fetch_fn or fetch_source
        self.reference_fn = reference_fn or wikipedia_search
        self.status_cb = status_cb
        self.max_claims_per_chapter = max_claims_per_chapter
        self.max_claims_per_book = max_claims_per_book
        self._cache: dict[str, list[dict[str, Any]]] = {}
        self._last_result: dict[str, Any] = {}

    def _say(self, message: str) -> None:
        if self.status_cb is not None:
            try:
                self.status_cb(message)
            except Exception:
                pass

    def _extract_claims(
        self,
        brief: dict[str, Any],
        chapter_title: str,
        chapter_text: str,
        limit: int,
    ) -> tuple[list[dict[str, str]], str]:
        prompt = _CLAIM_PROMPT.format(
            topic=brief.get("topic", ""),
            audience=brief.get("audience", ""),
            country=brief.get("country", "Not specified"),
            chapter_title=chapter_title,
            limit=limit,
            chapter_text=chapter_text[:6000],
        )
        ai_error = ""
        claims: list[dict[str, str]] = []
        try:
            raw = self.ask_ai(
                prompt,
                temperature=0.0,
                num_predict=900,
                response_format="json",
            )
            parsed = json.loads(self._clean_json(raw))
            claims = _valid_extracted_claims(parsed, chapter_text, limit)
        except Exception as exc:
            ai_error = str(exc)[:300]

        if len(claims) < limit:
            existing = {_norm_claim_key(item["claim"]) for item in claims}
            existing_quotes = {
                _norm_claim_key(item.get("quote", "")) for item in claims if item.get("quote")
            }
            for item in _fallback_claim_candidates(chapter_text):
                if len(claims) >= limit:
                    break
                key = _norm_claim_key(item["claim"])
                quote_key = _norm_claim_key(item.get("quote", ""))
                if key in existing or (quote_key and quote_key in existing_quotes):
                    continue
                claims.append(item)
                existing.add(key)
                if quote_key:
                    existing_quotes.add(quote_key)
        return claims, ai_error

    @staticmethod
    def _clean_json(raw: str) -> str:
        text = str(raw).strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start:end + 1]
        return text

    def _candidate_sources(self, claim: dict[str, str]) -> tuple[list[dict[str, Any]], str]:
        """Fetch reliable candidate sources for a claim.

        Returns (sources, search_error). A source record is only returned if
        the page was actually downloaded and contained extractable text.
        """

        queries = [claim["query"]]
        search_error = ""
        search_results: list[dict[str, str]] = []
        try:
            search_results = self.search_fn(queries[0]) or []
        except Exception as exc:
            search_error = str(exc)[:300]

        trusted = [r for r in search_results if source_tier(r.get("url", "")) != "other"]
        if not trusted and not search_error:
            # Try an official-site search once when the first query only
            # returned blogs and commercial exam-prep sites.
            try:
                second = self.search_fn(claim["query"] + " site:gov")
                search_results += second or []
            except Exception as exc:
                search_error = str(exc)[:300]
            trusted = [r for r in search_results if source_tier(r.get("url", "")) != "other"]
        if not trusted and not search_error:
            # Reference works (Wikipedia) are accepted when no official page
            # was found, for example for general facts and definitions.
            try:
                reference_results = self.reference_fn(claim["query"], limit=5) or []
                for item in reference_results:
                    item.setdefault("engine", "wikipedia")
                search_results += reference_results
            except Exception as exc:
                search_error = str(exc)[:300]
            trusted = [r for r in search_results if source_tier(r.get("url", "")) != "other"]

        terms = set(_content_terms(claim["query"] + " " + claim["claim"]))
        ranked: list[tuple[int, float, dict[str, str]]] = []
        for result in trusted:
            url = result.get("url", "")
            if not _is_fetchable_url(url):
                continue
            tier = source_tier(url)
            tier_rank = 0 if tier == "official" else 1
            haystack = _content_terms(
                result.get("title", "") + " " + result.get("snippet", "") + " " + url
            )
            relevance = sum(1 for word in set(haystack) if word in terms)
            # Prefer official domains, then results that mention our terms.
            ranked.append((tier_rank, -relevance, result))
        ranked.sort(key=lambda item: (item[0], item[1]))

        sources: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for _, _, result in ranked:
            if len(sources) >= MAX_SOURCES_PER_CLAIM:
                break
            url = result["url"]
            if url in seen_urls:
                continue
            seen_urls.add(url)
            try:
                fetched = self.fetch_fn(url)
            except Exception:
                continue
            text = str(fetched.get("text", ""))
            if len(text) < 250:
                continue
            final_url = str(fetched.get("url") or url)
            tier = source_tier(final_url)
            if tier == "other":
                tier = source_tier(url)
            if tier == "other":
                continue
            excerpt = _relevant_excerpt(text, claim["query"], claim["claim"])
            if len(excerpt) < 120:
                continue
            sources.append({
                "url": final_url,
                "domain": urllib.parse.urlparse(final_url).hostname or "",
                "title": fetched.get("title") or result.get("title") or final_url,
                "tier": tier,
                "excerpt": excerpt,
                "text": text,
            })
        return sources, search_error

    def _verify_chapter(
        self,
        brief: dict[str, Any],
        chapter_number: int,
        chapter_title: str,
        chapter_text: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        claims, extract_error = self._extract_claims(
            brief, chapter_title, chapter_text, limit
        )
        meta: dict[str, Any] = {
            "extract_error": extract_error,
            "claims_extracted": len(claims),
            "search_errors": [],
            "sources_retrieved": 0,
        }
        if not claims:
            return [], meta

        all_sources: list[list[dict[str, Any]]] = []
        search_errors: list[str] = []
        for claim in claims:
            sources, search_error = self._candidate_sources(claim)
            all_sources.append(sources)
            if search_error:
                search_errors.append(search_error)
        meta["search_errors"] = search_errors
        meta["sources_retrieved"] = sum(1 for group in all_sources for _ in group)

        sources_block, sources_by_id, claim_source_ids = _build_sources_block(all_sources)

        verdicts_by_id: dict[str, dict[str, Any]] = {}
        adjudication_error = ""
        if sources_by_id:
            claims_block = "\n".join(
                f"[C{index}] CLAIM: {claim['claim']}\n"
                f"CHAPTER QUOTE: {claim.get('quote') or claim['claim']}"
                for index, claim in enumerate(claims, start=1)
            )
            prompt = _ADJUDICATE_PROMPT.format(
                sources_block=sources_block,
                claims_block=claims_block,
                country=str(brief.get("country", "") or "not specified"),
            )
            try:
                raw = self.ask_ai(
                    prompt,
                    temperature=0.0,
                    num_predict=1600,
                    response_format="json",
                )
                parsed = json.loads(self._clean_json(raw))
                raw_verdicts = parsed.get("verdicts") if isinstance(parsed, dict) else None
                if not isinstance(raw_verdicts, list):
                    raise ValueError("The checker returned no verdict list.")
                for item in raw_verdicts:
                    if isinstance(item, dict):
                        claim_id = str(item.get("claim_id", "")).strip().upper()
                        if claim_id:
                            verdicts_by_id[claim_id] = item
            except Exception as exc:
                adjudication_error = str(exc)[:300]

        records: list[dict[str, Any]] = []
        for index, claim in enumerate(claims, start=1):
            claim_id = f"C{index}"
            sources = all_sources[index - 1]
            searched_urls = [source["url"] for source in sources]
            if not sources:
                verdict = {
                    "status": "unsupported",
                    "reason": (
                        "No reliable source could be retrieved for this claim, "
                        "so it has not been verified."
                    ),
                }
            elif claim_id not in verdicts_by_id:
                verdict = {
                    "status": "unsupported",
                    "reason": (
                        "Source material was retrieved, but the comparison "
                        "against it could not be completed."
                        + (f" ({adjudication_error})" if adjudication_error else "")
                    ),
                }
            else:
                verdict = _validated_verdict(
                    verdicts_by_id[claim_id],
                    claim_id,
                    claim_source_ids.get(claim_id, []),
                    sources_by_id,
                    country=str(brief.get("country", "") or ""),
                )
            record = {
                "chapter": chapter_number,
                "chapter_title": chapter_title,
                "claim": claim["claim"],
                "quote": claim.get("quote", ""),
                "query": claim["query"],
                "extractor": claim.get("extractor", "ai"),
                "status": verdict["status"],
                "reason": verdict.get("reason", ""),
                "source_url": verdict.get("source_url", ""),
                "source_title": verdict.get("source_title", ""),
                "source_domain": verdict.get("source_domain", ""),
                "source_tier": verdict.get("source_tier", ""),
                "evidence_quote": verdict.get("evidence_quote", ""),
                "searched_sources": searched_urls,
                "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            records.append(record)
        return records, meta

    def check(
        self,
        brief: dict[str, Any],
        chapters: list[tuple[str, str]],
    ) -> dict[str, Any]:
        """Verify factual claims in every chapter.

        Returns a JSON-serialisable report with claim records and availability
        flags. Cached results are reused while a chapter's text is unchanged,
        so a repair round only re-checks repaired chapters.
        """

        claims: list[dict[str, Any]] = []
        errors: list[str] = []
        search_errors: list[str] = []
        per_chapter_meta: list[dict[str, Any]] = []
        remaining = self.max_claims_per_book
        cache_hits = 0

        for chapter_number, (chapter_title, chapter_text) in enumerate(chapters, start=1):
            if remaining <= 0:
                break
            digest = hashlib.sha1(chapter_text.encode("utf-8", errors="replace")).hexdigest()
            cache_key = f"{chapter_number}:{digest}:{min(self.max_claims_per_chapter, remaining)}"
            if cache_key in self._cache:
                chapter_records = self._cache[cache_key]
                cache_hits += 1
            else:
                self._say(
                    f"Fact-checking chapter {chapter_number}: searching reliable sources..."
                )
                limit = min(self.max_claims_per_chapter, remaining)
                chapter_records, meta = self._verify_chapter(
                    brief, chapter_number, chapter_title, chapter_text, limit
                )
                for message in [meta.get("extract_error", "")] + list(meta.get("search_errors", [])):
                    if message and message not in errors:
                        errors.append(message)
                search_errors.extend(meta.get("search_errors", []))
                per_chapter_meta.append({"chapter": chapter_number, **meta})
                self._cache[cache_key] = chapter_records
            # Records are immutable dictionaries; copy so callers cannot alter
            # the cache when they add UI data.
            claims.extend(dict(record) for record in chapter_records)
            remaining -= len(chapter_records)

        total_claims = len(claims)
        any_search_error = len(search_errors) > 0
        # Extraction failed for a chapter when the model call failed AND the
        # conservative fallback could not produce even one candidate claim.
        extraction_failed = any(
            meta.get("extract_error") and int(meta.get("claims_extracted", 0)) == 0
            for meta in per_chapter_meta
        )
        # If claims were found but every web search failed, no factual
        # verification happened at all. A chapter with genuinely no checkable
        # claims stays "available" (there was nothing external to verify).
        searched_ok = any(c.get("searched_sources") for c in claims)
        all_searches_failed = total_claims > 0 and not searched_ok and any_search_error
        available = not extraction_failed and not all_searches_failed

        result = {
            "attempted": True,
            "available": bool(available),
            "method": "Fetched public web sources; AI only compares claims with quoted evidence.",
            "claims": claims,
            "claim_count": total_claims,
            "verified": sum(1 for c in claims if c["status"] == "verified"),
            "unsupported": sum(1 for c in claims if c["status"] == "unsupported"),
            "contradicted": sum(1 for c in claims if c["status"] == "contradicted"),
            "errors": errors[:8],
            "chapter_meta": per_chapter_meta,
            "cache_hits": cache_hits,
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._last_result = result
        return result


__all__ = [
    "FactVerifier",
    "SearchBlockedError",
    "fetch_source",
    "parse_lite_results",
    "parse_search_results",
    "quote_found_in_source",
    "source_tier",
    "web_search",
    "wikipedia_search",
]
