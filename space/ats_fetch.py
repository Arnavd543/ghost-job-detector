"""Public ATS URL parser and live posting fetcher (Greenhouse, Lever, Ashby)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

import httpx

try:
    from .scorer import (
        detect_compensation,
        detect_remote,
        html_to_clean_text,
        parse_iso_days_open,
    )
except ImportError:
    from scorer import (
        detect_compensation,
        detect_remote,
        html_to_clean_text,
        parse_iso_days_open,
    )

DEFAULT_TIMEOUT_S = 6.0
MAX_RESPONSE_BYTES = 15 * 1024 * 1024  # 15 MB

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

_SHARED_CLIENT: httpx.Client | None = None


def _get_shared_client() -> httpx.Client:
    global _SHARED_CLIENT
    if _SHARED_CLIENT is None or _SHARED_CLIENT.is_closed:
        _SHARED_CLIENT = httpx.Client(timeout=DEFAULT_TIMEOUT_S, follow_redirects=True)
    return _SHARED_CLIENT


def close_shared_client() -> None:
    """Close and clear the lazily initialized module-level httpx.Client."""
    global _SHARED_CLIENT
    if _SHARED_CLIENT is not None and not _SHARED_CLIENT.is_closed:
        _SHARED_CLIENT.close()
    _SHARED_CLIENT = None


@dataclass(frozen=True)
class AtsTarget:
    platform: str
    board_token: str
    job_id: str
    endpoint_url: str


@dataclass(frozen=True)
class FetchedPosting:
    status: str  # "active" | "missing" | "error" | "skipped"
    platform: str | None
    endpoint_url: str | None
    job: dict[str, Any] | None
    ats_verification: dict[str, Any]
    http_status: int | None
    message: str


def parse_ats_url(url: str) -> AtsTarget | None:
    """Parse Greenhouse, Lever, or Ashby job URLs into their public JSON API target."""
    if not url or not url.strip():
        return None
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https"):
        return None

    host = (parsed.hostname or "").lower()
    segments = [seg for seg in parsed.path.split("/") if seg]

    if host in ("boards.greenhouse.io", "job-boards.greenhouse.io"):
        board_token: str | None = None
        job_id: str | None = None
        qs = parse_qs(parsed.query)
        query_job_id = (qs.get("gh_jid") or [None])[0]
        if segments[:2] == ["embed", "job_app"]:
            board_token = (qs.get("for") or [None])[0]
            job_id = (qs.get("token") or [None])[0]
        elif "jobs" in segments:
            jobs_idx = segments.index("jobs")
            if jobs_idx >= 1 and jobs_idx + 1 < len(segments):
                board_token = segments[jobs_idx - 1]
                job_id = segments[jobs_idx + 1]
        elif segments and query_job_id:
            board_token = segments[0]
            job_id = query_job_id

        if not board_token or not job_id:
            return None
        return AtsTarget(
            platform="greenhouse",
            board_token=board_token,
            job_id=job_id,
            endpoint_url=(
                f"https://boards-api.greenhouse.io/v1/boards/"
                f"{quote(board_token, safe='')}/jobs/{quote(job_id, safe='')}"
            ),
        )

    if host == "jobs.lever.co":
        if len(segments) < 2:
            return None
        board_token, job_id = segments[0], segments[1]
        if not _UUID_RE.match(job_id):
            return None
        return AtsTarget(
            platform="lever",
            board_token=board_token,
            job_id=job_id,
            endpoint_url=(
                f"https://api.lever.co/v0/postings/"
                f"{quote(board_token, safe='')}/{quote(job_id, safe='')}"
            ),
        )

    if host == "jobs.ashbyhq.com":
        if len(segments) < 2:
            return None
        board_token, job_id = segments[0], segments[1]
        if not _UUID_RE.match(job_id):
            return None
        return AtsTarget(
            platform="ashby",
            board_token=board_token,
            job_id=job_id,
            endpoint_url=(
                f"https://api.ashbyhq.com/posting-api/job-board/"
                f"{quote(board_token, safe='')}?includeCompensation=true"
            ),
        )

    return None


def _to_number(value: Any) -> float | int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    return None


def _format_salary_range(raw: Any) -> str | None:
    if not isinstance(raw, dict):
        return None
    currency = str(raw.get("currency_type") or raw.get("currency") or "").strip()
    min_cents = _to_number(raw.get("min_cents"))
    max_cents = _to_number(raw.get("max_cents"))
    lo = (min_cents / 100.0) if min_cents is not None else _to_number(raw.get("min"))
    hi = (max_cents / 100.0) if max_cents is not None else _to_number(raw.get("max"))
    interval = str(raw.get("interval") or "").strip()

    def _fmt(val: float | int) -> str:
        if isinstance(val, float) and val.is_integer():
            return f"{int(val):,}"
        if isinstance(val, int):
            return f"{val:,}"
        return f"{val:,.2f}"

    if lo is not None and hi is not None:
        base = f"{currency} {_fmt(lo)} - {_fmt(hi)}".strip()
        return f"{base} {interval}".strip()
    if lo is not None:
        return f"{currency} {_fmt(lo)} {interval}".strip()
    if hi is not None:
        return f"{currency} {_fmt(hi)} {interval}".strip()
    return None


def _parse_greenhouse_job(
    payload: dict[str, Any], target: AtsTarget, now_dt: datetime
) -> dict[str, Any]:
    title = str(payload.get("title") or "").strip()
    company = str(payload.get("company_name") or target.board_token).strip()
    loc_obj = payload.get("location")
    location = str(loc_obj.get("name") or "").strip() if isinstance(loc_obj, dict) else ""
    description = html_to_clean_text(str(payload.get("content") or ""))
    posted_at = (
        payload.get("first_published")
        if isinstance(payload.get("first_published"), str)
        else payload.get("updated_at")
        if isinstance(payload.get("updated_at"), str)
        else None
    )
    days_open = parse_iso_days_open(posted_at, now_dt)

    pay_ranges = payload.get("pay_input_ranges")
    salary_range = payload.get("salary_range")
    detected_comp = detect_compensation(description)
    comp_text = _format_salary_range(salary_range)
    if not comp_text and isinstance(pay_ranges, list) and pay_ranges:
        first_range = pay_ranges[0]
        if isinstance(first_range, dict):
            comp_text = _format_salary_range(first_range)
    if not comp_text:
        comp_text = detected_comp.get("compensationText")

    has_compensation = bool(pay_ranges or salary_range or detected_comp["hasCompensation"])
    return {
        "title": title,
        "company": company,
        "location": location,
        "description": description,
        "posted_at": posted_at,
        "days_open": days_open,
        "has_compensation": has_compensation,
        "compensation_text": comp_text,
        "remote_flag": detect_remote(f"{location} {title} {description}"),
    }


def _parse_lever_job(
    payload: dict[str, Any], target: AtsTarget, now_dt: datetime
) -> dict[str, Any]:
    title = str(payload.get("text") or "").strip()
    company = target.board_token
    categories = payload.get("categories")
    location = str(categories.get("location") or "").strip() if isinstance(categories, dict) else ""
    parts: list[str] = []
    desc_plain = payload.get("descriptionPlain")
    if isinstance(desc_plain, str) and desc_plain.strip():
        parts.append(html_to_clean_text(desc_plain))
    elif isinstance(payload.get("description"), str):
        cleaned = html_to_clean_text(payload["description"])
        if cleaned:
            parts.append(cleaned)

    lists_field = payload.get("lists")
    if isinstance(lists_field, list):
        for section in lists_field:
            if not isinstance(section, dict):
                continue
            heading = str(section.get("text") or "").strip()
            if heading:
                parts.append(heading)
            content = section.get("content")
            if isinstance(content, str):
                sec_text = html_to_clean_text(content)
                if sec_text:
                    parts.append(sec_text)

    add_plain = payload.get("additionalPlain")
    if isinstance(add_plain, str) and add_plain.strip():
        parts.append(html_to_clean_text(add_plain))
    elif isinstance(payload.get("additional"), str):
        cleaned_add = html_to_clean_text(payload["additional"])
        if cleaned_add:
            parts.append(cleaned_add)

    description = "\n".join(parts)

    created_at = payload.get("createdAt")
    posted_at: str | None = None
    if isinstance(created_at, (int, float)) and not isinstance(created_at, bool):
        try:
            posted_at = datetime.fromtimestamp(created_at / 1000.0, tz=UTC).isoformat()
        except (OverflowError, OSError, ValueError):
            posted_at = None
    days_open = parse_iso_days_open(posted_at, now_dt)

    salary_range = payload.get("salaryRange")
    detected_comp = detect_compensation(description)
    comp_text = _format_salary_range(salary_range) or detected_comp.get("compensationText")
    has_compensation = bool(salary_range or detected_comp["hasCompensation"])

    return {
        "title": title,
        "company": company,
        "location": location,
        "description": description,
        "posted_at": posted_at,
        "days_open": days_open,
        "has_compensation": has_compensation,
        "compensation_text": comp_text,
        "remote_flag": detect_remote(f"{location} {title} {description}"),
    }


def _parse_ashby_job(
    payload: dict[str, Any], target: AtsTarget, now_dt: datetime
) -> dict[str, Any] | None:
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        return None

    matched: dict[str, Any] | None = None
    for item in jobs:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id") or "")
        job_url = str(item.get("jobUrl") or "")
        if item_id == target.job_id or job_url.rstrip("/").endswith(f"/{target.job_id}"):
            matched = item
            break

    if matched is None:
        return None

    title = str(matched.get("title") or "").strip()
    company = str(matched.get("companyName") or target.board_token).strip()
    location = str(matched.get("location") or "").strip()
    raw_desc = matched.get("descriptionPlain") or matched.get("descriptionHtml") or ""
    description = html_to_clean_text(str(raw_desc))
    posted_at = matched.get("publishedAt") if isinstance(matched.get("publishedAt"), str) else None
    days_open = parse_iso_days_open(posted_at, now_dt)

    comp_obj = matched.get("compensation")
    comp_text: str | None = None
    has_api_comp = False
    if isinstance(comp_obj, dict):
        summary = comp_obj.get("compensationTierSummary")
        components = comp_obj.get("summaryComponents")
        if isinstance(summary, str) and summary.strip():
            comp_text = summary.strip()
            has_api_comp = True
        elif isinstance(components, list) and len(components) > 0:
            has_api_comp = True
            first = components[0]
            if isinstance(first, dict) and isinstance(first.get("label"), str):
                comp_text = first["label"]

    detected_comp = detect_compensation(description)
    if not comp_text:
        comp_text = detected_comp.get("compensationText")
    has_compensation = bool(has_api_comp or detected_comp["hasCompensation"])

    return {
        "title": title,
        "company": company,
        "location": location,
        "description": description,
        "posted_at": posted_at,
        "days_open": days_open,
        "has_compensation": has_compensation,
        "compensation_text": comp_text,
        "remote_flag": detect_remote(f"{location} {title} {description}"),
    }


def _make_verification(
    *,
    status: str,
    checked_at_ms: int,
    message: str,
    target: AtsTarget | None = None,
    posted_at: str | None = None,
    has_compensation: bool | None = None,
) -> dict[str, Any]:
    verification: dict[str, Any] = {
        "status": status,
        "checkedAt": checked_at_ms,
        "message": message,
    }
    if target is not None:
        verification["platform"] = target.platform
        verification["url"] = target.endpoint_url
    if posted_at is not None:
        verification["postedAt"] = posted_at
    if has_compensation is not None:
        verification["hasCompensation"] = has_compensation
    return verification


def fetch_ats_posting(
    url_or_target: str | AtsTarget,
    *,
    client: httpx.Client | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    now: datetime | None = None,
) -> FetchedPosting:
    """Fetch and parse a live Greenhouse, Lever, or Ashby posting. Never raises."""
    now_dt = (now or datetime.now(UTC)).astimezone(UTC)
    checked_at_ms = int(now_dt.timestamp() * 1000)

    target = url_or_target if isinstance(url_or_target, AtsTarget) else parse_ats_url(url_or_target)
    if target is None:
        msg = "No public ATS verification endpoint for this URL."
        return FetchedPosting(
            status="skipped",
            platform=None,
            endpoint_url=None,
            job=None,
            ats_verification=_make_verification(
                status="skipped",
                checked_at_ms=checked_at_ms,
                message=msg,
            ),
            http_status=None,
            message=msg,
        )

    http_client = client if client is not None else _get_shared_client()
    try:
        with http_client.stream(
            "GET",
            target.endpoint_url,
            headers={"Accept": "application/json"},
            timeout=timeout_s,
        ) as response:
            code = response.status_code
            if code in (404, 410):
                msg = f"ATS returned HTTP {code} (posting no longer listed)."
                return FetchedPosting(
                    status="missing",
                    platform=target.platform,
                    endpoint_url=target.endpoint_url,
                    job=None,
                    ats_verification=_make_verification(
                        status="missing", checked_at_ms=checked_at_ms, message=msg, target=target
                    ),
                    http_status=code,
                    message=msg,
                )
            if code == 429:
                msg = "ATS rate limit reached (HTTP 429)."
                return FetchedPosting(
                    status="error",
                    platform=target.platform,
                    endpoint_url=target.endpoint_url,
                    job=None,
                    ats_verification=_make_verification(
                        status="error", checked_at_ms=checked_at_ms, message=msg, target=target
                    ),
                    http_status=code,
                    message=msg,
                )
            if code >= 400:
                msg = f"ATS returned HTTP {code}."
                return FetchedPosting(
                    status="error",
                    platform=target.platform,
                    endpoint_url=target.endpoint_url,
                    job=None,
                    ats_verification=_make_verification(
                        status="error", checked_at_ms=checked_at_ms, message=msg, target=target
                    ),
                    http_status=code,
                    message=msg,
                )

            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) > MAX_RESPONSE_BYTES:
                        msg = (
                            f"ATS response exceeds maximum allowed size "
                            f"({MAX_RESPONSE_BYTES // (1024 * 1024)} MB)."
                        )
                        return FetchedPosting(
                            status="error",
                            platform=target.platform,
                            endpoint_url=target.endpoint_url,
                            job=None,
                            ats_verification=_make_verification(
                                status="error",
                                checked_at_ms=checked_at_ms,
                                message=msg,
                                target=target,
                            ),
                            http_status=code,
                            message=msg,
                        )
                except ValueError:
                    pass

            chunks: list[bytes] = []
            total_bytes = 0
            for chunk in response.iter_bytes():
                total_bytes += len(chunk)
                if total_bytes > MAX_RESPONSE_BYTES:
                    msg = (
                        f"ATS response exceeds maximum allowed size "
                        f"({MAX_RESPONSE_BYTES // (1024 * 1024)} MB)."
                    )
                    return FetchedPosting(
                        status="error",
                        platform=target.platform,
                        endpoint_url=target.endpoint_url,
                        job=None,
                        ats_verification=_make_verification(
                            status="error",
                            checked_at_ms=checked_at_ms,
                            message=msg,
                            target=target,
                        ),
                        http_status=code,
                        message=msg,
                    )
                chunks.append(chunk)
            raw_body = b"".join(chunks)
    except httpx.TimeoutException:
        msg = f"ATS request timed out after {timeout_s:.1f}s."
        return FetchedPosting(
            status="error",
            platform=target.platform,
            endpoint_url=target.endpoint_url,
            job=None,
            ats_verification=_make_verification(
                status="error", checked_at_ms=checked_at_ms, message=msg, target=target
            ),
            http_status=None,
            message=msg,
        )
    except httpx.RequestError as exc:
        msg = f"ATS network error: {exc}."
        return FetchedPosting(
            status="error",
            platform=target.platform,
            endpoint_url=target.endpoint_url,
            job=None,
            ats_verification=_make_verification(
                status="error", checked_at_ms=checked_at_ms, message=msg, target=target
            ),
            http_status=None,
            message=msg,
        )

    try:
        payload = json.loads(raw_body)
    except (ValueError, UnicodeDecodeError):
        msg = "ATS returned invalid JSON."
        return FetchedPosting(
            status="error",
            platform=target.platform,
            endpoint_url=target.endpoint_url,
            job=None,
            ats_verification=_make_verification(
                status="error", checked_at_ms=checked_at_ms, message=msg, target=target
            ),
            http_status=code,
            message=msg,
        )

    if not isinstance(payload, dict):
        msg = "ATS returned unexpected JSON shape."
        return FetchedPosting(
            status="error",
            platform=target.platform,
            endpoint_url=target.endpoint_url,
            job=None,
            ats_verification=_make_verification(
                status="error", checked_at_ms=checked_at_ms, message=msg, target=target
            ),
            http_status=code,
            message=msg,
        )

    if target.platform == "greenhouse":
        job = _parse_greenhouse_job(payload, target, now_dt)
        msg = "Verified active on Greenhouse public board API."
    elif target.platform == "lever":
        job = _parse_lever_job(payload, target, now_dt)
        msg = "Verified active on Lever public postings API."
    else:
        job = _parse_ashby_job(payload, target, now_dt)
        if job is None:
            msg = "Posting ID not found on Ashby public job board API."
            return FetchedPosting(
                status="missing",
                platform=target.platform,
                endpoint_url=target.endpoint_url,
                job=None,
                ats_verification=_make_verification(
                    status="missing", checked_at_ms=checked_at_ms, message=msg, target=target
                ),
                http_status=code,
                message=msg,
            )
        msg = "Verified active on Ashby public job board API."

    return FetchedPosting(
        status="active",
        platform=target.platform,
        endpoint_url=target.endpoint_url,
        job=job,
        ats_verification=_make_verification(
            status="active",
            checked_at_ms=checked_at_ms,
            message=msg,
            target=target,
            posted_at=job.get("posted_at"),
            has_compensation=bool(job.get("has_compensation")),
        ),
        http_status=code,
        message=msg,
    )
