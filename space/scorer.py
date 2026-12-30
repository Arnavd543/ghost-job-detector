"""Exact Python port of the extension's feature extraction and late-fusion meta-scorer.

Parity references:
- extension/src/meta_scorer.ts
- extension/src/extractors/features.ts
- extension/src/extractors/utils.ts
"""

from __future__ import annotations

import copy
import html
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from functools import cmp_to_key
from pathlib import Path
from typing import Any

import numpy as np

NEUTRAL_DAYS_OPEN_LOG = 2.5

DEFAULT_META_MODEL: dict[str, Any] = {
    "version": "1.0.0",
    "model_name": "ghost-job-detector-v1",
    "is_placeholder": True,
    "max_length": 512,
    "head_tokens": 256,
    "tail_tokens": 256,
    "temperature": {"scam": 1.0, "ghost": 1.0},
    "scam_head": {
        "intercept": -1.6,
        "weights": {
            "text_scam_logit": 1.0,
            "has_compensation": -0.2,
            "description_len_log": -0.1,
            "has_company_logo": -0.1,
            "remote_flag": 0.1,
            "urgent_language_score": 1.8,
            "free_email_domain": 1.4,
        },
        "platt_a": 1.0,
        "platt_b": 0.0,
    },
    "ghost_head": {
        "intercept": -1.2,
        "weights": {
            "text_ghost_logit": 1.0,
            "days_open_log": 0.65,
            "repost_signal": 1.1,
            "ats_missing": 1.5,
            "has_compensation": -0.4,
            "boilerplate_ratio": 0.7,
            "description_len_log": -0.1,
        },
        "platt_a": 1.0,
        "platt_b": 0.0,
    },
    "feature_stats": {
        "days_open_log": {"mean": 2.5, "std": 1.2},
        "description_len_log": {"mean": 7.0, "std": 0.9},
        "boilerplate_ratio": {"mean": 0.25, "std": 0.2},
    },
    "thresholds": {"low": 0.35, "high": 0.65},
}

_NEUTRAL_ZERO_FLAGS = frozenset(
    {
        "repost_signal",
        "ats_missing",
        "free_email_domain",
        "urgent_language_score",
        "has_compensation",
        "has_company_logo",
        "remote_flag",
    }
)

# 19 urgency / scam regexes matching extension/src/extractors/features.ts verbatim.
URGENCY_SCAM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bwire\s+transfer\b", re.IGNORECASE),
    re.compile(r"\bwestern\s+union\b", re.IGNORECASE),
    re.compile(r"\btelegram\b", re.IGNORECASE),
    re.compile(r"\bwhatsapp\b", re.IGNORECASE),
    re.compile(r"\bprocessing\s+fee\b", re.IGNORECASE),
    re.compile(r"\bregistration\s+fee\b", re.IGNORECASE),
    re.compile(r"\bupfront\s+(?:fee|payment|deposit|cost)\b", re.IGNORECASE),
    re.compile(r"\bguaranteed\s+(?:income|pay|earnings|profit)\b", re.IGNORECASE),
    re.compile(r"\bno\s+experience\s+(?:required|needed|necessary)\b", re.IGNORECASE),
    re.compile(r"\bapply\s+immediately\b", re.IGNORECASE),
    re.compile(r"\burgent(?:ly)?\s+(?:hiring|need|opening)\b", re.IGNORECASE),
    re.compile(
        r"\bearn\s+\$?\d{2,4}(?:,\d{3})?\s*(?:/|\s+per\s+|\s+a\s+)(?:day|week)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bcheck\s+cashing\b", re.IGNORECASE),
    re.compile(
        r"\b(?:cashier'?s?\s+check|buy\s+gift\s+cards|mystery\s+shopper)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:crypto(?:currency)?|bitcoin|usdt)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:ssn|social\s+security\s+number|bank\s+(?:account\s+)?details|routing\s+number)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:quick|easy|fast)\s+(?:money|cash)\b", re.IGNORECASE),
    re.compile(r"\bact\s+now\b", re.IGNORECASE),
    re.compile(r"\blimited\s+spots?\s+(?:left|available)\b", re.IGNORECASE),
)

FREE_EMAIL_DOMAIN_REGEX = re.compile(
    r"[a-z0-9._%+-]+@(?:gmail|yahoo|hotmail|outlook|protonmail|proton|icloud|aol|live|gmx)\.com\b",
    re.IGNORECASE,
)

# 10 boilerplate regexes matching extension/src/extractors/features.ts verbatim.
BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bequal\s+opportunity\s+employer\b", re.IGNORECASE),
    re.compile(r"\bfast-paced\s+environment\b", re.IGNORECASE),
    re.compile(r"\bwear\s+many\s+hats\b", re.IGNORECASE),
    re.compile(r"\bself-starter\b", re.IGNORECASE),
    re.compile(r"\brockstar\b|\bninja\b|\bguru\b", re.IGNORECASE),
    re.compile(
        r"\bcompetitive\s+(?:salary|compensation)\s+and\s+benefits\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bother\s+duties\s+as\s+assigned\b", re.IGNORECASE),
    re.compile(r"\bpassionate\s+about\s+what\s+we\s+do\b", re.IGNORECASE),
    re.compile(r"\bcontinuous\s+pipeline\b|\bevergreen\b|\btalent\s+pool\b", re.IGNORECASE),
    re.compile(r"\bwe\s+accept\s+applications\s+on\s+an\s+ongoing\s+basis\b", re.IGNORECASE),
)

_NUM_GUARD = r"(?!\d|\.\d|\s*[MBmb]\b|\s*(?:million|billion)\b)"
_COMP_RANGE_SEP = r"\s*(?:[-–—]|\bto\b)\s*"
_COMP_NUM_K = rf"\d{{1,3}}(?:,\d{{3}})*(?:\.\d{{2}})?(?:\s?k)?{_NUM_GUARD}"
_COMP_UNIT_SUFFIX = (
    r"(?:(?:\s*/\s*|\s+per\s+|\s+)"
    r"(?:yr|year|annually|annual|hr|hour|hourly|mo|month|week|wk|day)\b)?"
)

COMPENSATION_REGEX = re.compile(
    rf"(\$\s?{_COMP_NUM_K}(?:{_COMP_RANGE_SEP}\$?\s?{_COMP_NUM_K})?{_COMP_UNIT_SUFFIX}"
    rf"|\b\d{{1,3}}\s?k{_NUM_GUARD}{_COMP_RANGE_SEP}\$?\d{{1,3}}\s?k{_NUM_GUARD}"
    rf"|(?:€|£)\s?{_COMP_NUM_K}(?:{_COMP_RANGE_SEP}(?:€|£)?\s?{_COMP_NUM_K})?{_COMP_UNIT_SUFFIX})",
    re.IGNORECASE,
)

SALARY_KEYWORDS_REGEX = re.compile(
    r"\b(?:base salary|compensation range|pay range|salary range|hourly rate|annual salary)"
    r"\s*[:\-]?\s*([^\n]{3,80})",
    re.IGNORECASE,
)

COMPENSATION_UNIT_CHECK_REGEX = re.compile(
    r"(?:\d\s?k\b|\b(?:k|hr|hour|hourly|yr|year|annually|annual|mo|month|week|wk|day)\b)",
    re.IGNORECASE,
)

_RELATIVE_KEYWORD_RE = re.compile(
    r"(?:^|\b(?:posted|reposted|active|listed|updated|published)\b[\s:,-]*)"
    r"\b(today|just now|yesterday)\b",
    re.IGNORECASE,
)
_RELATIVE_VERB_RE = re.compile(
    r"\b(?:posted|reposted|active|listed|updated|published)\b"
    r"(?:\s+(?:for|about|over|more\s+than|nearly|almost|since|on))?"
    r"\s*(\d+(?:\.\d+)?)\+?\s*(minute|min|hour|hr|day|week|wk|month|mo|year|yr)s?\b",
    re.IGNORECASE,
)
_RELATIVE_AGO_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\+?\s*(minute|min|hour|hr|day|week|wk|month|mo|year|yr)s?\s+ago\b",
    re.IGNORECASE,
)
_LEADING_POSTING_VERB_RE = re.compile(
    r"^(?:posted|reposted|active|listed|updated|published)(?:\s+on)?\s+",
    re.IGNORECASE,
)
_UNIT_TO_DAYS: dict[str, float] = {
    "minute": 1.0 / 1440.0,
    "min": 1.0 / 1440.0,
    "hour": 1.0 / 24.0,
    "hr": 1.0 / 24.0,
    "day": 1.0,
    "week": 7.0,
    "wk": 7.0,
    "month": 30.0,
    "mo": 30.0,
    "year": 365.0,
    "yr": 365.0,
}
_DATE_FORMATS: tuple[str, ...] = (
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%d %b %Y",
    "%d %B %Y",
)

_REMOTE_REGEX = re.compile(
    r"\b(?:remote|work from home|wfh|fully distributed|anywhere in the (?:us|world)|telecommute)\b",
    re.IGNORECASE,
)

_REPOST_REGEX = re.compile(r"\b(?:reposted|re-posted|relisted|re-listed)\b", re.IGNORECASE)

_SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[.!?])\s+|\n+")
_NON_ALNUM_SPACE_REGEX = re.compile(r"[^a-z0-9\s]")

_SCRIPT_TAG_RE = re.compile(r"<script[\s\S]*?</script>", re.IGNORECASE)
_STYLE_TAG_RE = re.compile(r"<style[\s\S]*?</style>", re.IGNORECASE)
_NOSCRIPT_TAG_RE = re.compile(r"<noscript[\s\S]*?</noscript>", re.IGNORECASE)
_BLOCK_TAG_RE = re.compile(r"<\s*(?:br|/p|/div|/li|/h[1-6]|/tr)\b[^>]*>", re.IGNORECASE)
_LI_TAG_RE = re.compile(r"<\s*li\b[^>]*>", re.IGNORECASE)
_ANY_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_NUM_ENTITY_DEC_RE = re.compile(r"&#(\d+);")
_NUM_ENTITY_HEX_RE = re.compile(r"&#x([0-9a-f]+);", re.IGNORECASE)


def _js_round_3(x: float) -> float:
    """Round non-negative float to 3 decimals matching JavaScript Math.round half-up ties."""
    return math.floor(x * 1000.0 + 0.5) / 1000.0


def _js_round_int(x: float) -> int:
    """Round float to nearest integer matching JavaScript Math.round."""
    return int(math.floor(x + 0.5))


def sigmoid(x: float) -> float:
    """Numerically stable sigmoid matching extension/src/meta_scorer.ts."""
    if not math.isfinite(x):
        return 1.0 if x > 0 else 0.0
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def standardize(name: str, value: float, stats: Mapping[str, Mapping[str, float]]) -> float:
    """Standardize a feature if valid mean/std stats exist, else return raw value."""
    stat = stats.get(name)
    if not stat:
        return value
    std = float(stat.get("std", 0.0))
    if not math.isfinite(std) or std <= 0:
        return value
    mean = float(stat.get("mean", 0.0))
    return (value - mean) / std


def get_risk_tier(score: float, thresholds: Mapping[str, float]) -> str:
    """Map calibrated probability in [0, 1] to low / medium / high risk tier."""
    if score >= float(thresholds["high"]):
        return "high"
    if score >= float(thresholds["low"]):
        return "medium"
    return "low"


def normalize_whitespace(text: str) -> str:
    """Collapse horizontal whitespace and cap consecutive blank lines."""
    normalized = re.sub(r"\r\n?", "\n", text)
    normalized = re.sub(r"[ \t\f\v]+", " ", normalized)
    normalized = re.sub(r" *\n *", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _decode_dec_entity(match: re.Match[str]) -> str:
    code = int(match.group(1), 10)
    return chr(code) if 0 <= code <= 0x10FFFF else " "


def _decode_hex_entity(match: re.Match[str]) -> str:
    code = int(match.group(1), 16)
    return chr(code) if 0 <= code <= 0x10FFFF else " "


def html_to_clean_text(text: str | None) -> str:
    """Convert HTML fragment to clean plain text matching extension/src/extractors/utils.ts."""
    if not text:
        return ""
    # Decode HTML entities first so entity-encoded tags (common in Greenhouse payloads)
    # are stripped cleanly. _ANY_TAG_RE only matches tag-shaped sequences (<[a-zA-Z]...).
    cleaned = re.sub(r"&nbsp;", " ", text, flags=re.IGNORECASE)
    cleaned = _NUM_ENTITY_DEC_RE.sub(_decode_dec_entity, cleaned)
    cleaned = _NUM_ENTITY_HEX_RE.sub(_decode_hex_entity, cleaned)
    cleaned = html.unescape(cleaned).replace("\xa0", " ")

    cleaned = _SCRIPT_TAG_RE.sub(" ", cleaned)
    cleaned = _STYLE_TAG_RE.sub(" ", cleaned)
    cleaned = _NOSCRIPT_TAG_RE.sub(" ", cleaned)
    cleaned = _BLOCK_TAG_RE.sub("\n", cleaned)
    cleaned = _LI_TAG_RE.sub("\n", cleaned)
    cleaned = _ANY_TAG_RE.sub(" ", cleaned)
    return normalize_whitespace(cleaned)


def detect_compensation(text: str) -> dict[str, Any]:
    """Detect salary/pay disclosure and extract matched range text."""
    if not text:
        return {"hasCompensation": False}

    kw_match = SALARY_KEYWORDS_REGEX.search(text)
    if kw_match and kw_match.group(1):
        range_match = COMPENSATION_REGEX.search(kw_match.group(1))
        if range_match and range_match.group(0):
            return {
                "hasCompensation": True,
                "compensationText": range_match.group(0).strip(),
            }

    direct_match = COMPENSATION_REGEX.search(text)
    if direct_match and direct_match.group(0):
        matched = direct_match.group(0).strip()
        if re.search(r"\d{3}", matched) or COMPENSATION_UNIT_CHECK_REGEX.search(matched):
            return {"hasCompensation": True, "compensationText": matched}

    return {"hasCompensation": False}


def parse_iso_days_open(
    posted_at: str | None,
    now_dt: datetime | None = None,
) -> float | None:
    """Parse an ISO-8601 posting timestamp into elapsed days open in [0, 3650]."""
    if not posted_at:
        return None
    raw = posted_at.strip()
    if raw.endswith("Z"):
        raw = f"{raw[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    ref = (now_dt or datetime.now(UTC)).astimezone(UTC)
    diff_days = (ref - dt.astimezone(UTC)).total_seconds() / 86_400.0
    if diff_days < -1 or diff_days > 3650:
        return None
    return max(0.0, round(diff_days, 1))


def parse_relative_days_open(
    raw_text: str | None,
    now_dt: datetime | None = None,
) -> float | None:
    """Parse anchored posting-age text or dates into elapsed days open.

    Bare durations without a leading posting verb or trailing 'ago' return None so
    job-description phrases like 'first 90 days' or '5+ years experience' are rejected.
    """
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    ref = (now_dt or datetime.now(UTC)).astimezone(UTC)

    # ISO-8601 dates / timestamps (with optional leading posting verb).
    date_candidate = _LEADING_POSTING_VERB_RE.sub("", cleaned).strip()
    iso_days = parse_iso_days_open(date_candidate, ref)
    if iso_days is not None:
        return iso_days

    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(date_candidate, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
        diff_days = (ref - dt).total_seconds() / 86_400.0
        if -1.0 <= diff_days < 3650.0:
            return max(0.0, round(diff_days, 1))
        return None

    kw_match = _RELATIVE_KEYWORD_RE.search(cleaned)
    if kw_match:
        return 1.0 if kw_match.group(1).lower() == "yesterday" else 0.0

    rel_match = _RELATIVE_AGO_RE.search(cleaned) or _RELATIVE_VERB_RE.search(cleaned)
    if rel_match:
        value = float(rel_match.group(1))
        unit = rel_match.group(2).lower()
        days = value * _UNIT_TO_DAYS[unit]
        if 0.0 <= days < 3650.0:
            return days

    return None


def detect_remote(text: str) -> bool:
    """Return True if text indicates a remote / distributed role."""
    if not text:
        return False
    return bool(_REMOTE_REGEX.search(text))


def detect_repost_signal(text: str) -> bool:
    """Return True if text contains explicit repost/relist cues."""
    if not text:
        return False
    return bool(_REPOST_REGEX.search(text))


def compute_urgent_language_score(text: str) -> float:
    """Compute urgency/scam cue intensity in [0, 1], saturating at 4+ distinct cues."""
    if not text:
        return 0.0
    hits = sum(1 for pattern in URGENCY_SCAM_PATTERNS if pattern.search(text))
    if hits == 0:
        return 0.0
    return min(1.0, _js_round_3(hits / 4.0))


def detect_free_email_domain(text: str) -> int:
    """Return 1 if a personal/free webmail contact address appears in text, else 0."""
    if not text:
        return 0
    return 1 if FREE_EMAIL_DOMAIN_REGEX.search(text) else 0


def compute_boilerplate_ratio(description: str) -> float:
    """Compute duplicate-sentence + boilerplate-cue score in [0, 1]."""
    if not description or len(description.strip()) == 0:
        return 0.0

    sentences = [
        _NON_ALNUM_SPACE_REGEX.sub("", s.strip().lower())
        for s in _SENTENCE_SPLIT_REGEX.split(description)
    ]
    sentences = [s for s in sentences if len(s) >= 20]

    duplicate_ratio = 0.0
    if sentences:
        seen: set[str] = set()
        duplicates = 0
        for sentence in sentences:
            if sentence in seen:
                duplicates += 1
            else:
                seen.add(sentence)
        duplicate_ratio = duplicates / len(sentences)

    cue_hits = sum(1 for pattern in BOILERPLATE_PATTERNS if pattern.search(description))
    cue_ratio = min(1.0, cue_hits / 5.0)
    return min(1.0, _js_round_3(duplicate_ratio * 0.55 + cue_ratio * 0.65))


def _get_field(mapping: Mapping[str, Any] | None, camel: str, snake: str) -> Any:
    if not mapping:
        return None
    if camel in mapping:
        return mapping[camel]
    if snake in mapping:
        return mapping[snake]
    return None


def _resolve_days_open(
    job: Mapping[str, Any],
    ats: Mapping[str, Any] | None = None,
) -> float | None:
    raw_days = _get_field(job, "daysOpen", "days_open")
    if (
        isinstance(raw_days, (int, float))
        and not isinstance(raw_days, bool)
        and math.isfinite(raw_days)
        and raw_days >= 0
    ):
        return float(raw_days)
    ats_posted = _get_field(ats, "postedAt", "posted_at")
    if isinstance(ats_posted, str):
        return parse_iso_days_open(ats_posted)
    return None


def extract_features(
    job: Mapping[str, Any],
    ats: Mapping[str, Any] | None = None,
    default_days_open_log: float = NEUTRAL_DAYS_OPEN_LOG,
) -> dict[str, float]:
    """Extract the 10 numeric late-fusion features matching extension/src/extractors/features.ts."""
    title = str(job.get("title") or "")
    company = str(job.get("company") or "")
    location = str(job.get("location") or "")
    description = str(job.get("description") or "")
    combined_text = f"{title}\n{company}\n{location}\n{description}"

    resolved_days = _resolve_days_open(job, ats)
    days_open_log = (
        math.log1p(resolved_days) if resolved_days is not None else float(default_days_open_log)
    )

    job_has_comp = _get_field(job, "hasCompensation", "has_compensation")
    ats_has_comp = _get_field(ats, "hasCompensation", "has_compensation")
    has_comp = (
        job_has_comp is True
        or ats_has_comp is True
        or bool(detect_compensation(description)["hasCompensation"])
    )

    has_logo = 1.0 if _get_field(job, "hasCompanyLogo", "has_company_logo") is True else 0.0
    job_remote = _get_field(job, "remoteFlag", "remote_flag")
    is_remote = job_remote is True or detect_remote(f"{location} {title} {description}")
    remote_flag = 1.0 if is_remote else 0.0

    job_reposted = _get_field(job, "reposted", "reposted")
    repost_signal = 1.0 if (job_reposted is True or detect_repost_signal(combined_text)) else 0.0
    ats_missing = 1.0 if (ats and ats.get("status") == "missing") else 0.0

    return {
        "days_open_log": days_open_log,
        "has_compensation": 1.0 if has_comp else 0.0,
        "description_len_log": math.log1p(max(0, len(description))),
        "has_company_logo": has_logo,
        "remote_flag": remote_flag,
        "urgent_language_score": compute_urgent_language_score(combined_text),
        "free_email_domain": float(detect_free_email_domain(combined_text)),
        "boilerplate_ratio": compute_boilerplate_ratio(description),
        "repost_signal": repost_signal,
        "ats_missing": ats_missing,
    }


def build_head_tail_text(
    title: str,
    description: str,
    company: str = "",
    max_chars: int = 32_000,
) -> str:
    """Format job fields identically to training/dataset.py (_build_clean_text).

    ``company`` is retained only for backwards compatibility and intentionally omitted.
    """
    del company
    full = f"{title.strip()}\n{description.strip()}"
    if len(full) <= max_chars:
        return full
    head_len = math.floor(max_chars * 0.55)
    tail_len = max_chars - head_len - 5
    tail_start = max(head_len, len(full) - tail_len)
    return f"{full[:head_len]}\n...\n{full[tail_start:]}"


def truncate_head_tail_token_ids(
    ids: Sequence[int],
    max_length: int = 512,
    head_tokens: int = 256,
    tail_tokens: int = 256,
    cls_token_id: int | None = None,
    sep_token_id: int | None = None,
) -> list[int]:
    """Head+tail token-ID truncation preserving CLS/SEP special tokens when present."""
    if max_length <= 0:
        return []
    if len(ids) <= max_length:
        return list(ids)

    has_cls = cls_token_id is not None and ids[0] == cls_token_id
    has_sep = sep_token_id is not None and ids[-1] == sep_token_id

    first = [ids[0]] if has_cls else []
    last = [ids[-1]] if has_sep else []
    content_start = 1 if has_cls else 0
    content_end = len(ids) - 1 if has_sep else len(ids)
    content = list(ids[content_start:content_end])

    budget = max(0, max_length - len(first) - len(last))
    if len(content) <= budget:
        return [*first, *content, *last]

    keep_head = min(head_tokens, budget)
    keep_tail = min(tail_tokens, budget - keep_head)

    if head_tokens + tail_tokens > budget and budget > 0:
        keep_head = (budget * head_tokens) // (head_tokens + tail_tokens)
        keep_tail = budget - keep_head

    total_head = min(len(content), keep_head)
    total_tail = min(len(content) - total_head, keep_tail)

    head_slice = content[:total_head]
    tail_slice = content[len(content) - total_tail :] if total_tail > 0 else []
    return [*first, *head_slice, *tail_slice, *last]


def describe_feature(
    feature: str,
    raw_value: float,
    direction: str,
    context: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Return human-readable label and detail matching extension/src/meta_scorer.ts."""
    ctx = context or {}
    if feature == "text_scam_logit":
        return {
            "label": "Language scam signal",
            "detail": (
                "Text encoder detected phrasing associated with fraudulent listings"
                if direction == "increases_risk"
                else "Text encoder phrasing resembles standard recruiting posts"
            ),
        }
    if feature == "text_ghost_logit":
        return {
            "label": "Language ghost signal",
            "detail": (
                "Text encoder detected phrasing typical of evergreen or inactive roles"
                if direction == "increases_risk"
                else "Text encoder phrasing reflects a concrete, active requisition"
            ),
        }
    if feature == "days_open_log":
        days_open = _get_field(ctx, "daysOpen", "days_open")
        approx_days = (
            _js_round_int(float(days_open))
            if isinstance(days_open, (int, float)) and not isinstance(days_open, bool)
            else max(0, _js_round_int(math.expm1(raw_value)))
        )
        return {
            "label": "Posting age",
            "detail": (
                f"Open ~{approx_days} days (stale requisition signal)"
                if direction == "increases_risk"
                else f"Recently posted (~{approx_days} days open)"
            ),
        }
    if feature == "repost_signal":
        return {
            "label": "Reposted listing",
            "detail": (
                "Posting appears to have been reposted"
                if raw_value > 0
                else "No repost indicator detected"
            ),
        }
    if feature == "ats_missing":
        return {
            "label": "ATS verification failed",
            "detail": (
                "ATS posting no longer active on public board API"
                if raw_value > 0
                else "Posting active or ATS check not required"
            ),
        }
    if feature == "has_compensation":
        comp_text = _get_field(ctx, "compensationText", "compensation_text")
        if raw_value > 0:
            if direction == "increases_risk":
                return {
                    "label": "Pay range note",
                    "detail": "Listed pay range did not reduce risk under this head",
                }
            detail = (
                f"Compensation listed ({comp_text})"
                if comp_text
                else "Pay range or compensation explicitly listed"
            )
            return {"label": "Salary disclosed", "detail": detail}
        return {
            "label": "No salary disclosed",
            "detail": "Missing compensation range increases uncertainty",
        }
    if feature == "boilerplate_ratio":
        pct = _js_round_int(raw_value * 100.0)
        return {
            "label": "Boilerplate density",
            "detail": (
                f"High filler/repeated phrasing ({pct}% boilerplate score)"
                if direction == "increases_risk"
                else f"Specific role details with low boilerplate ({pct}%)"
            ),
        }
    if feature == "urgent_language_score":
        pct = _js_round_int(raw_value * 100.0)
        return {
            "label": "Urgent / scam phrasing",
            "detail": (
                f"Detected urgency or payment-red-flag language ({pct}% cue intensity)"
                if raw_value > 0
                else "No urgent/scam phrasing cues detected"
            ),
        }
    if feature == "free_email_domain":
        return {
            "label": "Free email contact",
            "detail": (
                "Free webmail contact address detected in posting"
                if raw_value > 0
                else "No personal webmail contact detected"
            ),
        }
    if feature == "has_company_logo":
        return {
            "label": "Company logo present" if raw_value > 0 else "No company logo",
            "detail": (
                "Verified brand logo rendered on job header"
                if raw_value > 0
                else "Company logo missing from listing header"
            ),
        }
    if feature == "remote_flag":
        return {
            "label": "Remote role" if raw_value > 0 else "On-site / hybrid",
            "detail": (
                "Remote listings carry slightly higher baseline scam exposure"
                if raw_value > 0
                else "Location-anchored listing"
            ),
        }
    if feature == "description_len_log":
        desc_len = _get_field(ctx, "descriptionLength", "description_length")
        length = (
            int(desc_len)
            if isinstance(desc_len, (int, float)) and not isinstance(desc_len, bool)
            else max(0, _js_round_int(math.expm1(raw_value)))
        )
        return {
            "label": "Description detail",
            "detail": (
                f"Brief description ({length} chars) lacks role specifics"
                if direction == "increases_risk"
                else f"Detailed description ({length} chars)"
            ),
        }
    return {
        "label": feature.replace("_", " "),
        "detail": f"Raw value: {raw_value:.2f}",
    }


def _evaluate_head(
    head: str,
    head_spec: Mapping[str, Any],
    values: Mapping[str, float],
    stats: Mapping[str, Mapping[str, float]],
    context: Mapping[str, Any] | None = None,
) -> tuple[float, list[dict[str, Any]]]:
    linear_sum = float(head_spec["intercept"])
    attributions: list[dict[str, Any]] = []
    model_mode = _get_field(context, "modelMode", "model_mode")
    is_heuristic = model_mode == "heuristic_fallback"

    for feature, weight in head_spec["weights"].items():
        raw_value = float(values.get(feature, 0.0))
        x_used = standardize(feature, raw_value, stats)
        contribution = float(weight) * x_used
        linear_sum += contribution

        if is_heuristic and feature in ("text_scam_logit", "text_ghost_logit") and raw_value == 0.0:
            continue

        if abs(contribution) < 1e-6:
            continue

        if raw_value == 0.0 and feature in _NEUTRAL_ZERO_FLAGS:
            continue

        if feature == "has_compensation" and raw_value > 0.0 and contribution > 0.0:
            continue

        direction = "increases_risk" if contribution >= 0 else "decreases_risk"
        desc = describe_feature(feature, raw_value, direction, context)
        attributions.append(
            {
                "feature": feature,
                "head": head,
                "label": desc["label"],
                "detail": desc["detail"],
                "contribution": contribution,
                "direction": direction,
                "rawValue": raw_value,
            }
        )

    calibrated_logit = float(head_spec["platt_a"]) * linear_sum + float(head_spec["platt_b"])
    probability = min(1.0, max(0.0, sigmoid(calibrated_logit)))
    return probability, attributions


def _compare_reasons(a: Mapping[str, Any], b: Mapping[str, Any]) -> int:
    diff = abs(float(b["contribution"])) - abs(float(a["contribution"]))
    if abs(diff) > 1e-9:
        return -1 if diff < 0 else 1
    a_inc = a["direction"] == "increases_risk"
    b_inc = b["direction"] == "increases_risk"
    if a_inc != b_inc:
        return -1 if a_inc else 1
    return 0


def score_with_meta_model(
    spec: Mapping[str, Any],
    features: Mapping[str, float],
    text_logits: Mapping[str, float],
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute calibrated ghost/scam scores and top-3 deduplicated reasons."""
    temp = spec["temperature"]
    safe_temp_scam = float(temp["scam"]) if float(temp["scam"]) > 0 else 1.0
    safe_temp_ghost = float(temp["ghost"]) if float(temp["ghost"]) > 0 else 1.0

    values: dict[str, float] = {
        **{k: float(v) for k, v in features.items()},
        "text_scam_logit": float(text_logits["scam"]) / safe_temp_scam,
        "text_ghost_logit": float(text_logits["ghost"]) / safe_temp_ghost,
    }

    stats = spec.get("feature_stats", {})
    scam_prob, scam_attrs = _evaluate_head("scam", spec["scam_head"], values, stats, context)
    ghost_prob, ghost_attrs = _evaluate_head("ghost", spec["ghost_head"], values, stats, context)

    all_reasons = [*ghost_attrs, *scam_attrs]
    all_reasons.sort(key=cmp_to_key(_compare_reasons))

    seen: set[str] = set()
    top_reasons: list[dict[str, Any]] = []
    for reason in all_reasons:
        feat = str(reason["feature"])
        if feat in seen:
            continue
        seen.add(feat)
        top_reasons.append(reason)
        if len(top_reasons) >= 3:
            break

    overall_score = max(ghost_prob, scam_prob)
    thresholds = spec["thresholds"]
    return {
        "ghostScore": ghost_prob,
        "scamScore": scam_prob,
        "overallScore": overall_score,
        "ghostTier": get_risk_tier(ghost_prob, thresholds),
        "scamTier": get_risk_tier(scam_prob, thresholds),
        "overallTier": get_risk_tier(overall_score, thresholds),
        "reasons": top_reasons,
    }


def _detect_special_token_id(tokenizer: Any, candidates: Sequence[str]) -> int | None:
    token_to_id = getattr(tokenizer, "token_to_id", None)
    if not callable(token_to_id):
        return None
    for token in candidates:
        token_id = token_to_id(token)
        if isinstance(token_id, int) and token_id >= 0:
            return token_id
    return None


def _load_meta_model_spec(models_dir: Path) -> tuple[dict[str, Any], str | None]:
    meta_path = models_dir / "meta_model.json"
    if not meta_path.is_file():
        return (
            copy.deepcopy(DEFAULT_META_MODEL),
            "meta_model.json not found; using built-in placeholder weights.",
        )
    try:
        loaded = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("meta_model.json must be a JSON object")
        return loaded, None
    except Exception as exc:
        return (
            copy.deepcopy(DEFAULT_META_MODEL),
            f"Failed to load meta_model.json ({exc}); using built-in placeholder weights.",
        )


def _extract_two_logits(output: Any) -> tuple[float, float]:
    """Extract (scam_logit, ghost_logit) from ONNX output shaped (1, 2) or (2,).

    Logit head order assumption: index 0 = scam_logit, index 1 = ghost_logit,
    matching the ordering in meta_model.json (`temperature` and head definitions).
    """
    arr = np.asarray(output, dtype=np.float64)
    if arr.shape == (1, 2):
        return float(arr[0, 0]), float(arr[0, 1])
    if arr.shape == (2,):
        return float(arr[0]), float(arr[1])
    flat = arr.reshape(-1)
    if flat.size < 2:
        raise ValueError(f"Expected at least 2 logits from ONNX model, got shape {arr.shape}")
    return float(flat[0]), float(flat[1])


class GhostJobScorer:
    """Unified scorer supporting ONNX Runtime CPU inference with clean metadata-only fallback."""

    def __init__(
        self,
        models_dir: Path | str | None = None,
        session: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.models_dir = (
            Path(models_dir)
            if models_dir is not None
            else Path(__file__).resolve().parent / "models"
        )
        self.spec, meta_notice = _load_meta_model_spec(self.models_dir)
        self.is_placeholder_model = bool(self.spec.get("is_placeholder", False))
        self.session: Any | None = None
        self.tokenizer: Any | None = None
        self._has_token_type_ids = False
        self.backend = "metadata-only"
        self.model_mode = "heuristic_fallback"
        self.cold_load_ms = 0.0
        notices: list[str] = []
        if meta_notice:
            notices.append(meta_notice)

        t0 = time.perf_counter()
        if session is not None and tokenizer is not None:
            self.session = session
            self.tokenizer = tokenizer
            self._has_token_type_ids = "token_type_ids" in {
                inp.name for inp in self.session.get_inputs()
            }
            self.backend = "onnxruntime-cpu"
            self.model_mode = "onnx"
            self.cold_load_ms = (time.perf_counter() - t0) * 1000.0
        else:
            onnx_path = self.models_dir / "student_int8.onnx"
            tok_path = self.models_dir / "tokenizer.json"
            if onnx_path.is_file() and tok_path.is_file():
                try:
                    import onnxruntime as ort
                    from tokenizers import Tokenizer

                    opts = ort.SessionOptions()
                    opts.intra_op_num_threads = 2
                    opts.inter_op_num_threads = 1
                    self.session = ort.InferenceSession(
                        str(onnx_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self._has_token_type_ids = "token_type_ids" in {
                        inp.name for inp in self.session.get_inputs()
                    }
                    self.tokenizer = Tokenizer.from_file(str(tok_path))
                    self.backend = "onnxruntime-cpu"
                    self.model_mode = "onnx"
                    self.cold_load_ms = (time.perf_counter() - t0) * 1000.0
                except Exception as exc:
                    notices.append(
                        f"ONNX model failed to load ({exc}); "
                        "running in metadata-only fallback mode."
                    )
            else:
                notices.append(
                    "ONNX encoder artifacts (student_int8.onnx / tokenizer.json) are not staged "
                    "in space/models/ yet — running in metadata-only fallback mode."
                )

        if self.is_placeholder_model:
            notices.append(
                "Using placeholder calibration weights (is_placeholder=true). "
                "Final calibrated weights land after Phase 3/4."
            )

        self.notice: str | None = " ".join(notices) if notices else None

    def _run_text_encoder(self, title: str, description: str, company: str) -> dict[str, float]:
        assert self.session is not None and self.tokenizer is not None
        max_length = int(self.spec.get("max_length", 512))
        head_tokens = int(self.spec.get("head_tokens", 256))
        tail_tokens = int(self.spec.get("tail_tokens", 256))

        text = build_head_tail_text(title, description, company)
        encoded = self.tokenizer.encode(text)
        raw_ids = list(encoded.ids if hasattr(encoded, "ids") else encoded)

        cls_id = _detect_special_token_id(self.tokenizer, ("[CLS]", "<s>"))
        sep_id = _detect_special_token_id(self.tokenizer, ("[SEP]", "</s>"))
        input_ids = truncate_head_tail_token_ids(
            raw_ids,
            max_length=max_length,
            head_tokens=head_tokens,
            tail_tokens=tail_tokens,
            cls_token_id=cls_id,
            sep_token_id=sep_id,
        )
        if not input_ids:
            return {"scam": 0.0, "ghost": 0.0}

        ids_arr = np.asarray([input_ids], dtype=np.int64)
        mask_arr = np.ones_like(ids_arr, dtype=np.int64)
        feeds: dict[str, np.ndarray] = {
            "input_ids": ids_arr,
            "attention_mask": mask_arr,
        }
        if self._has_token_type_ids:
            feeds["token_type_ids"] = np.zeros_like(ids_arr, dtype=np.int64)

        outputs = self.session.run(None, feeds)
        scam_logit, ghost_logit = _extract_two_logits(outputs[0])
        return {"scam": scam_logit, "ghost": ghost_logit}

    def score(
        self,
        job: Mapping[str, Any],
        ats: Mapping[str, Any] | None = None,
        default_days_open_log: float | None = None,
    ) -> dict[str, Any]:
        """Score a job posting dict and return calibrated scores, reasons, and telemetry."""
        t0 = time.perf_counter()
        text_logits = {"scam": 0.0, "ghost": 0.0}
        active_mode = self.model_mode
        active_backend = self.backend
        active_notice = self.notice

        if self.session is not None and self.tokenizer is not None:
            try:
                text_logits = self._run_text_encoder(
                    title=str(job.get("title") or ""),
                    description=str(job.get("description") or ""),
                    company=str(job.get("company") or ""),
                )
            except Exception as exc:
                active_mode = "heuristic_fallback"
                active_backend = "metadata-only"
                err_msg = f"ONNX inference failed ({exc}); fell back to metadata-only scoring."
                active_notice = f"{active_notice} {err_msg}" if active_notice else err_msg

        active_spec = DEFAULT_META_MODEL if active_mode == "heuristic_fallback" else self.spec
        resolved_default_days_log = (
            float(default_days_open_log)
            if default_days_open_log is not None
            else float(
                active_spec.get("feature_stats", {})
                .get("days_open_log", {})
                .get("mean", NEUTRAL_DAYS_OPEN_LOG)
            )
        )
        features = extract_features(job, ats=ats, default_days_open_log=resolved_default_days_log)

        resolved_days = _resolve_days_open(job, ats)
        comp_info = detect_compensation(str(job.get("description") or ""))
        comp_text = _get_field(job, "compensationText", "compensation_text") or comp_info.get(
            "compensationText"
        )
        context: dict[str, Any] = {
            "modelMode": active_mode,
            "descriptionLength": len(str(job.get("description") or "")),
        }
        if resolved_days is not None:
            context["daysOpen"] = resolved_days
        if comp_text:
            context["compensationText"] = str(comp_text)

        scored = score_with_meta_model(active_spec, features, text_logits, context=context)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            **scored,
            "features": features,
            "textLogits": text_logits,
            "latencyMs": latency_ms,
            "coldLoadMs": self.cold_load_ms,
            "backend": active_backend,
            "modelMode": active_mode,
            "isPlaceholder": self.is_placeholder_model,
            "notice": active_notice,
        }
