"""Text cleaning, hashing, truncation, and deterministic heuristic utilities."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata

from bs4 import BeautifulSoup, FeatureNotFound

_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?:\r?\n)+|(?<=[.!?])\s+")

_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bequal\s+(?:employment\s+)?opportunity\b",
        r"\beeo\b",
        r"\baffirmative\s+action\b",
        r"\bprotected\s+veteran",
        r"\bwithout\s+regard\s+to\s+(?:race|color|religion|sex|gender|national\s+origin|age|disability)\b",
        r"\breasonable\s+accommodation",
        r"\baccommodations?\s+for\s+(?:applicants|individuals)\s+with\s+disabilities\b",
        r"\be-?verify\b",
        r"\bbackground\s+(?:check|investigation|screening)\b",
        r"\bdrug\s+(?:test|screen)",
        r"\bat-?will\s+(?:employer|employment)\b",
        r"\bprivacy\s+(?:policy|notice|statement)\b",
        r"\b(?:gdpr|ccpa|cpra)\b",
        r"\bpersonal\s+(?:data|information)\s+(?:will\s+be|is)\s+(?:processed|collected|stored)\b",
        r"\bdoes\s+not\s+constitute\s+a\s+(?:contract|promise|offer)\b",
        r"\breserves?\s+the\s+right\s+to\s+(?:modify|change|amend|withdraw)\b",
        r"\bno\s+(?:unsolicited|third-?party)\s+(?:resumes|agencies|recruiters)\b",
        r"\bstaffing\s+agenc(?:y|ies)\b",
        r"\bemployment\s+is\s+contingent\s+upon\b",
        r"\bthank\s+you\s+for\s+(?:your\s+interest|applying)\b",
        r"\ball\s+qualified\s+applicants\s+will\s+receive\s+consideration\b",
    )
)

_EVERGREEN_TITLE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bgeneral\s+(?:application|interest|inquiry|consideration|pool)\b",
        r"\btalent\s+(?:community|pool|network)\b",
        r"\bfuture\s+(?:opportunities|roles|openings|positions|consideration)\b",
        r"\b(?:various|multiple|diverse)\s+(?:roles|positions|openings|opportunities|locations)\b",
        r"\bopen\s+application\b",
        r"\balways\s+hiring\b",
        r"\bdon'?t\s+see\s+(?:your|a)\s+(?:role|fit|position)\b",
        r"\bcreate\s+your\s+own\s+role\b",
        r"\bjoin\s+our\s+(?:team|company)\b",
        r"\brolling\s+(?:application|basis|hiring)\b",
        r"\bevergreen\b",
        r"\bexpression\s+of\s+interest\b",
        r"\bspeculative\s+application\b",
        r"\bpipeline\s+(?:role|requisition|opening|position)\b",
    )
)

_SPECIFIC_ROLE_WORDS = frozenset(
    {
        "engineer",
        "engineering",
        "developer",
        "programmer",
        "architect",
        "scientist",
        "analyst",
        "researcher",
        "designer",
        "ux",
        "ui",
        "manager",
        "director",
        "vp",
        "president",
        "head",
        "lead",
        "principal",
        "staff",
        "accountant",
        "controller",
        "auditor",
        "counsel",
        "attorney",
        "lawyer",
        "paralegal",
        "recruiter",
        "nurse",
        "physician",
        "pharmacist",
        "therapist",
        "technician",
        "mechanic",
        "electrician",
        "machinist",
        "administrator",
        "admin",
        "coordinator",
        "strategist",
        "consultant",
        "producer",
        "editor",
        "writer",
        "copywriter",
        "journalist",
        "marketer",
        "seller",
        "account",
        "executive",
        "bdr",
        "sdr",
        "pm",
        "sre",
        "devops",
        "qa",
        "security",
        "data",
        "ml",
        "ai",
        "backend",
        "frontend",
        "fullstack",
        "mobile",
        "ios",
        "android",
        "cloud",
        "platform",
        "infrastructure",
        "embedded",
        "firmware",
        "hardware",
        "finance",
        "financial",
        "treasury",
        "tax",
        "hr",
        "payroll",
        "legal",
        "compliance",
        "operations",
        "logistics",
        "supply",
        "procurement",
        "clinical",
        "biology",
        "chemist",
        "support",
        "solutions",
        "product",
        "sales",
        "marketing",
        "clerk",
        "cashier",
        "driver",
        "barista",
        "server",
        "chef",
        "warehouse",
        "operator",
        "intern",
        "internship",
    }
)

_GENERIC_ROLE_WORDS = frozenset(
    {
        "associate",
        "specialist",
        "representative",
        "generalist",
        "member",
        "professional",
        "expert",
        "partner",
        "team",
        "person",
        "worker",
        "staff",
        "assistant",
        "agent",
        "opportunity",
        "position",
        "role",
        "job",
        "opening",
        "hiring",
        "candidate",
        "applicant",
    }
)

_HYPE_TITLE_RE = re.compile(
    r"(?:!{2,}|\$\d+|urgent(?:ly)?|immediate\s+start|hiring\s+now|no\s+experience|easy\s+money|"
    r"make\s+money|work\s+from\s+home\s+today|earn\s+up\s+to)",
    re.IGNORECASE,
)

_NON_WORD_RE = re.compile(r"[^\w\s]+")
_HTML_TAG_HINT_RE = re.compile(r"</?[a-zA-Z][^>]*>")


def normalize_whitespace(text: str) -> str:
    """Normalize unicode (NFKC), collapse runs of whitespace, and strip."""
    normalized = unicodedata.normalize("NFKC", text)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def _parse_soup(raw: str) -> BeautifulSoup:
    """Parse HTML with lxml and fall back cleanly to html.parser."""
    try:
        return BeautifulSoup(raw, "lxml")
    except FeatureNotFound:
        return BeautifulSoup(raw, "html.parser")


def strip_html(raw: str | None) -> str:
    """Strip HTML tags (including double-escaped entities) into clean normalized text."""
    if not raw:
        return ""

    # Unescape nested/double-escaped entities (common in Greenhouse payloads).
    unescaped = raw
    for _ in range(3):
        candidate = html.unescape(unescaped)
        if candidate == unescaped:
            break
        unescaped = candidate

    if "<" not in unescaped and "&" not in unescaped:
        return normalize_whitespace(unescaped)

    # Guard against plain math text like "a < b" being mis-read when no HTML tags exist.
    if not _HTML_TAG_HINT_RE.search(unescaped):
        return normalize_whitespace(unescaped)

    soup = _parse_soup(unescaped)
    for tag in soup.find_all(["script", "style", "noscript", "template"]):
        tag.decompose()

    for br in soup.find_all("br"):
        br.replace_with(" ")

    text = soup.get_text(separator=" ")
    return normalize_whitespace(text)


def compute_content_hash(title: str, description_text: str) -> str:
    """Return deterministic SHA-256 hex digest of normalized title + description."""
    norm_title = normalize_whitespace(title).lower()
    norm_desc = normalize_whitespace(description_text).lower()
    payload = f"{norm_title}\n{norm_desc}".encode()
    return hashlib.sha256(payload).hexdigest()


def head_tail_truncate(text: str, head_words: int = 256, tail_words: int = 256) -> str:
    """Preserve the first ``head_words`` and last ``tail_words`` words of text."""
    if head_words < 0 or tail_words < 0:
        raise ValueError("head_words and tail_words must be >= 0")

    normalized = normalize_whitespace(text)
    if not normalized or (head_words == 0 and tail_words == 0):
        return ""

    words = normalized.split(" ")
    if len(words) <= head_words + tail_words:
        return " ".join(words)

    if head_words == 0:
        return " ".join(words[-tail_words:])
    if tail_words == 0:
        return " ".join(words[:head_words])

    head = " ".join(words[:head_words])
    tail = " ".join(words[-tail_words:])
    return f"{head} ... {tail}"


def extract_boilerplate_ratio(text: str) -> float:
    """Estimate fraction of sentences/paragraphs matching generic HR/EEO/legal boilerplate."""
    if not text or not text.strip():
        return 0.0

    chunks = [normalize_whitespace(chunk) for chunk in _SENTENCE_SPLIT_RE.split(text)]
    chunks = [c for c in chunks if c]
    if not chunks:
        return 0.0

    matched = sum(
        1 for chunk in chunks if any(pattern.search(chunk) for pattern in _BOILERPLATE_PATTERNS)
    )
    return min(1.0, max(0.0, matched / len(chunks)))


def compute_title_vagueness(title: str) -> float:
    """Heuristic vagueness/evergreen score in [0.0, 1.0] for a job posting title."""
    cleaned = normalize_whitespace(title)
    if not cleaned:
        return 1.0

    lowered = cleaned.lower()
    if lowered in {"tbd", "n/a", "na", "none", "open", "other", "misc", "general"}:
        return 1.0

    score = 0.0

    if any(pattern.search(cleaned) for pattern in _EVERGREEN_TITLE_PATTERNS):
        score = max(score, 0.90)

    tokens = [tok for tok in _NON_WORD_RE.sub(" ", lowered).split() if tok]
    if not tokens:
        return 1.0

    specific_hits = sum(1 for tok in tokens if tok in _SPECIFIC_ROLE_WORDS)
    generic_hits = sum(1 for tok in tokens if tok in _GENERIC_ROLE_WORDS)

    if len(tokens) == 1:
        score += 0.45 if specific_hits == 0 else 0.25
    elif len(tokens) == 2 and specific_hits == 0:
        score += 0.30
    elif specific_hits == 0:
        score += 0.40

    if generic_hits > 0 and specific_hits == 0:
        score += 0.25

    if _HYPE_TITLE_RE.search(cleaned):
        score += 0.25

    alpha_chars = [ch for ch in cleaned if ch.isalpha()]
    if len(alpha_chars) >= 8 and all(ch.isupper() for ch in alpha_chars):
        score += 0.15

    return round(min(1.0, max(0.0, score)), 4)
