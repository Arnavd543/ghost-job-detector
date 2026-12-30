"""Compliant async poller and schema-drift-tolerant parsers for public ATS APIs."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from pipeline.schema import JobPosting, _parse_utc_datetime
from pipeline.text_utils import (
    compute_content_hash,
    compute_title_vagueness,
    extract_boilerplate_ratio,
    normalize_whitespace,
    strip_html,
)

logger = logging.getLogger(__name__)

USER_AGENT = "ghost-job-detector-research/0.1 (public ATS API research)"
SUPPORTED_ATS = frozenset({"greenhouse", "lever", "ashby"})
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def build_board_url(ats: str, token: str, *, include_content: bool = True) -> str:
    """Build the public JSON API URL for a Greenhouse, Lever, or Ashby board."""
    ats_key = ats.strip().lower()
    safe_token = quote(token.strip(), safe="")
    if ats_key == "greenhouse":
        content_flag = "true" if include_content else "false"
        return (
            f"https://boards-api.greenhouse.io/v1/boards/{safe_token}/jobs?content={content_flag}"
        )
    if ats_key == "lever":
        return f"https://api.lever.co/v0/postings/{safe_token}?mode=json"
    if ats_key == "ashby":
        comp_flag = "true" if include_content else "false"
        return f"https://api.ashbyhq.com/posting-api/job-board/{safe_token}?includeCompensation={comp_flag}"
    raise ValueError(f"Unsupported ATS platform: {ats!r}")


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into delay seconds."""
    if not header_value:
        return None
    cleaned = header_value.strip()
    if not cleaned:
        return None

    try:
        seconds = float(cleaned)
    except ValueError:
        seconds = math.nan

    if math.isfinite(seconds):
        return max(0.0, seconds)

    try:
        retry_dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, IndexError):
        return None

    if retry_dt.tzinfo is None:
        retry_dt = retry_dt.replace(tzinfo=UTC)
    delay = (retry_dt.astimezone(UTC) - datetime.now(UTC)).total_seconds()
    return max(0.0, delay)


class HostRateLimiter:
    """Per-host async rate and concurrency limiter."""

    def __init__(self, max_rps: float = 5.0, max_concurrency: int = 4) -> None:
        if max_rps <= 0:
            raise ValueError("max_rps must be > 0")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency must be > 0")
        self.max_rps = float(max_rps)
        self.max_concurrency = int(max_concurrency)
        self._min_interval = 1.0 / self.max_rps
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._next_allowed: dict[str, float] = {}

    def _ensure_host(self, host: str) -> tuple[asyncio.Semaphore, asyncio.Lock]:
        key = host.strip().lower()
        sem = self._semaphores.get(key)
        if sem is None:
            sem = asyncio.Semaphore(self.max_concurrency)
            self._semaphores[key] = sem
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return sem, lock

    async def wait(self, host: str) -> None:
        """Wait until the next request slot is available for ``host``."""
        key = host.strip().lower()
        _, lock = self._ensure_host(key)
        async with lock:
            now = time.monotonic()
            scheduled = max(now, self._next_allowed.get(key, 0.0))
            delay = scheduled - now
            self._next_allowed[key] = scheduled + self._min_interval
        if delay > 0:
            await asyncio.sleep(delay)

    @asynccontextmanager
    async def limit(self, host: str) -> AsyncIterator[None]:
        """Acquire per-host concurrency semaphore and enforce inter-request spacing."""
        key = host.strip().lower()
        sem, _ = self._ensure_host(key)
        async with sem:
            await self.wait(key)
            yield


def _safe_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = normalize_whitespace(value)
    return cleaned or None


def _safe_dt(value: Any) -> datetime | None:
    try:
        dt = _parse_utc_datetime(value, allow_none=True)
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    if dt is not None and (dt.year < 1995 or dt.year > 2100):
        return None
    return dt


def _safe_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 0:
        return None
    return num


def _normalize_salary_pair(low: Any, high: Any) -> tuple[float | None, float | None]:
    lo = _safe_float(low)
    hi = _safe_float(high)
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    return lo, hi


def _infer_remote_from_text(location: str | None) -> bool | None:
    if not location:
        return None
    if "remote" in location.lower():
        return True
    return None


def _infer_remote_from_workplace_type(
    workplace_type: Any,
    location: str | None,
    *,
    is_remote_flag: Any = None,
) -> bool | None:
    if isinstance(is_remote_flag, bool):
        return is_remote_flag
    wt = _safe_str(workplace_type)
    if wt:
        lowered = wt.lower()
        if "remote" in lowered:
            return True
        if lowered in {"onsite", "on-site", "in-person", "hybrid"}:
            return False
    return _infer_remote_from_text(location)


def _extract_names(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    names: list[str] = []
    for item in items:
        if isinstance(item, Mapping):
            name = _safe_str(item.get("name"))
            if name:
                names.append(name)
        elif isinstance(item, str):
            name = _safe_str(item)
            if name:
                names.append(name)
    return names


def _build_posting(
    *,
    source: str,
    board_token: str,
    company: str,
    raw_id: Any,
    title: Any,
    description_text: str,
    location: str | None,
    remote: bool | None,
    has_compensation: bool,
    salary_min: float | None,
    salary_max: float | None,
    posted_at: datetime | None,
    updated_at: datetime | None,
    fetched_at: datetime,
    url: str | None,
    metadata: dict[str, Any],
) -> JobPosting:
    rid = str(raw_id).strip()
    if not rid:
        raise ValueError("missing posting id")
    clean_title = _safe_str(title)
    if not clean_title:
        raise ValueError("missing posting title")
    clean_desc = normalize_whitespace(description_text)
    meta = dict(metadata)
    meta["raw_id"] = rid
    meta["boilerplate_ratio"] = extract_boilerplate_ratio(clean_desc)
    meta["title_vagueness"] = compute_title_vagueness(clean_title)
    return JobPosting(
        id=f"{source}:{board_token}:{rid}",
        source=source,  # type: ignore[arg-type]
        board_token=board_token,
        company=company,
        title=clean_title,
        description_text=clean_desc,
        location=location,
        remote=remote,
        has_compensation=has_compensation,
        salary_min=salary_min,
        salary_max=salary_max,
        posted_at=posted_at,
        updated_at=updated_at,
        fetched_at=fetched_at,
        url=url,
        content_hash=compute_content_hash(clean_title, clean_desc),
        label_scam=None,
        label_ghost=None,
        metadata=meta,
    )


def parse_greenhouse_payload(
    payload: Any,
    board_token: str,
    company: str,
    fetched_at: datetime | str,
) -> list[JobPosting]:
    """Parse a Greenhouse Job Board API JSON payload into canonical JobPostings."""
    fetched_dt = _parse_utc_datetime(fetched_at, allow_none=False)
    assert fetched_dt is not None

    if not isinstance(payload, Mapping):
        logger.warning(
            "Greenhouse %s: expected dict payload, got %s", board_token, type(payload).__name__
        )
        return []
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        logger.warning(
            "Greenhouse %s: expected 'jobs' list, got %s", board_token, type(jobs).__name__
        )
        return []

    postings: list[JobPosting] = []
    for idx, job in enumerate(jobs):
        if not isinstance(job, Mapping):
            logger.warning("Greenhouse %s[%d]: skipping non-dict job", board_token, idx)
            continue
        try:
            raw_id = job.get("id")
            if raw_id is None or isinstance(raw_id, bool):
                raise ValueError("invalid id")

            loc_raw = job.get("location")
            location = (
                _safe_str(loc_raw.get("name"))
                if isinstance(loc_raw, Mapping)
                else _safe_str(loc_raw)
            )

            content_raw = job.get("content")
            description_text = strip_html(content_raw) if isinstance(content_raw, str) else ""

            salary_min: float | None = None
            salary_max: float | None = None
            has_comp = False
            currency: str | None = None
            pay_ranges = job.get("pay_input_ranges")
            if isinstance(pay_ranges, list) and pay_ranges:
                first = pay_ranges[0]
                if isinstance(first, Mapping):
                    lo = first.get("min_cents")
                    hi = first.get("max_cents")
                    lo_val = _safe_float(lo) / 100.0 if _safe_float(lo) is not None else None
                    hi_val = _safe_float(hi) / 100.0 if _safe_float(hi) is not None else None
                    salary_min, salary_max = _normalize_salary_pair(lo_val, hi_val)
                    currency = _safe_str(first.get("currency_type"))
                    has_comp = salary_min is not None or salary_max is not None

            meta: dict[str, Any] = {
                "internal_job_id": job.get("internal_job_id"),
                "requisition_id": _safe_str(job.get("requisition_id")),
                "departments": _extract_names(job.get("departments")),
                "offices": _extract_names(job.get("offices")),
            }
            if currency:
                meta["compensation_currency"] = currency

            posting = _build_posting(
                source="greenhouse",
                board_token=board_token,
                company=company,
                raw_id=raw_id,
                title=job.get("title"),
                description_text=description_text,
                location=location,
                remote=_infer_remote_from_text(location),
                has_compensation=has_comp,
                salary_min=salary_min,
                salary_max=salary_max,
                posted_at=_safe_dt(job.get("first_published")),
                updated_at=_safe_dt(job.get("updated_at")),
                fetched_at=fetched_dt,
                url=_safe_str(job.get("absolute_url")),
                metadata=meta,
            )
            postings.append(posting)
        except Exception as exc:
            logger.warning("Greenhouse %s[%d]: skipping bad posting (%s)", board_token, idx, exc)

    return postings


def parse_lever_payload(
    payload: Any,
    board_token: str,
    company: str,
    fetched_at: datetime | str,
) -> list[JobPosting]:
    """Parse a Lever Postings API JSON payload into canonical JobPostings."""
    fetched_dt = _parse_utc_datetime(fetched_at, allow_none=False)
    assert fetched_dt is not None

    if not isinstance(payload, list):
        logger.warning(
            "Lever %s: expected list payload, got %s", board_token, type(payload).__name__
        )
        return []

    postings: list[JobPosting] = []
    for idx, job in enumerate(payload):
        if not isinstance(job, Mapping):
            logger.warning("Lever %s[%d]: skipping non-dict job", board_token, idx)
            continue
        try:
            raw_id = job.get("id")
            if raw_id is None or isinstance(raw_id, bool):
                raise ValueError("invalid id")

            parts: list[str] = []
            desc_plain = _safe_str(job.get("descriptionPlain"))
            if desc_plain:
                parts.append(desc_plain)
            elif isinstance(job.get("description"), str):
                stripped = strip_html(job.get("description"))
                if stripped:
                    parts.append(stripped)

            lists_field = job.get("lists")
            if isinstance(lists_field, list):
                for section in lists_field:
                    if not isinstance(section, Mapping):
                        continue
                    heading = _safe_str(section.get("text"))
                    if heading:
                        parts.append(heading)
                    content = section.get("content")
                    if isinstance(content, str):
                        sec_text = strip_html(content)
                        if sec_text:
                            parts.append(sec_text)

            add_plain = _safe_str(job.get("additionalPlain"))
            if add_plain:
                parts.append(add_plain)
            elif isinstance(job.get("additional"), str):
                stripped_add = strip_html(job.get("additional"))
                if stripped_add:
                    parts.append(stripped_add)

            description_text = "\n".join(parts)

            categories = job.get("categories")
            cat_map = categories if isinstance(categories, Mapping) else {}
            location = _safe_str(cat_map.get("location"))
            if not location and isinstance(cat_map.get("allLocations"), list):
                locs = [_safe_str(loc) for loc in cat_map["allLocations"]]
                joined = ", ".join(loc for loc in locs if loc)
                location = joined or None

            remote = _infer_remote_from_workplace_type(job.get("workplaceType"), location)

            salary_min: float | None = None
            salary_max: float | None = None
            currency: str | None = None
            interval: str | None = None
            salary_range = job.get("salaryRange")
            if isinstance(salary_range, Mapping):
                salary_min, salary_max = _normalize_salary_pair(
                    salary_range.get("min"), salary_range.get("max")
                )
                currency = _safe_str(salary_range.get("currency"))
                interval = _safe_str(salary_range.get("interval"))

            salary_desc = _safe_str(job.get("salaryDescriptionPlain")) or (
                strip_html(job.get("salaryDescription"))
                if isinstance(job.get("salaryDescription"), str)
                else ""
            )
            has_comp = salary_min is not None or salary_max is not None or bool(salary_desc)

            meta: dict[str, Any] = {
                "team": _safe_str(cat_map.get("team")),
                "department": _safe_str(cat_map.get("department")),
                "commitment": _safe_str(cat_map.get("commitment")),
                "workplace_type": _safe_str(job.get("workplaceType")),
            }
            if currency:
                meta["compensation_currency"] = currency
            if interval:
                meta["compensation_interval"] = interval
            if salary_desc:
                meta["compensation_summary"] = salary_desc

            posting = _build_posting(
                source="lever",
                board_token=board_token,
                company=company,
                raw_id=raw_id,
                title=job.get("text"),
                description_text=description_text,
                location=location,
                remote=remote,
                has_compensation=has_comp,
                salary_min=salary_min,
                salary_max=salary_max,
                posted_at=_safe_dt(job.get("createdAt")),
                updated_at=None,
                fetched_at=fetched_dt,
                url=_safe_str(job.get("hostedUrl")) or _safe_str(job.get("applyUrl")),
                metadata=meta,
            )
            postings.append(posting)
        except Exception as exc:
            logger.warning("Lever %s[%d]: skipping bad posting (%s)", board_token, idx, exc)

    return postings


def _parse_ashby_compensation(comp: Any) -> tuple[bool, float | None, float | None, dict[str, Any]]:
    if not isinstance(comp, Mapping):
        return False, None, None, {}

    meta: dict[str, Any] = {}
    summary = _safe_str(comp.get("compensationTierSummary"))
    if summary:
        meta["compensation_summary"] = summary

    candidates: list[Mapping[str, Any]] = []
    summary_components = comp.get("summaryComponents")
    if isinstance(summary_components, list):
        candidates.extend(c for c in summary_components if isinstance(c, Mapping))

    tiers = comp.get("compensationTiers")
    if isinstance(tiers, list):
        for tier in tiers:
            if isinstance(tier, Mapping) and isinstance(tier.get("components"), list):
                candidates.extend(c for c in tier["components"] if isinstance(c, Mapping))

    salary_min: float | None = None
    salary_max: float | None = None

    def _pick(component: Mapping[str, Any]) -> bool:
        nonlocal salary_min, salary_max
        lo, hi = _normalize_salary_pair(component.get("minValue"), component.get("maxValue"))
        if lo is None and hi is None:
            return False
        salary_min, salary_max = lo, hi
        cur = _safe_str(component.get("currencyCode"))
        itv = _safe_str(component.get("interval"))
        if cur:
            meta["compensation_currency"] = cur
        if itv:
            meta["compensation_interval"] = itv
        return True

    # Prefer explicit Salary components first.
    for c in candidates:
        comp_type = (_safe_str(c.get("compensationType")) or "").lower()
        if comp_type == "salary" and _pick(c):
            break
    else:
        for c in candidates:
            comp_type = (_safe_str(c.get("compensationType")) or "").lower()
            if comp_type not in {"equity", "equitypercentage", "equitycashvalue", "bonus"}:
                if _pick(c):
                    break

    has_comp = salary_min is not None or salary_max is not None or bool(summary)
    return has_comp, salary_min, salary_max, meta


def parse_ashby_payload(
    payload: Any,
    board_token: str,
    company: str,
    fetched_at: datetime | str,
) -> list[JobPosting]:
    """Parse an Ashby Job Board Posting API JSON payload into canonical JobPostings."""
    fetched_dt = _parse_utc_datetime(fetched_at, allow_none=False)
    assert fetched_dt is not None

    if not isinstance(payload, Mapping):
        logger.warning(
            "Ashby %s: expected dict payload, got %s", board_token, type(payload).__name__
        )
        return []
    jobs = payload.get("jobs")
    if not isinstance(jobs, list):
        logger.warning("Ashby %s: expected 'jobs' list, got %s", board_token, type(jobs).__name__)
        return []

    postings: list[JobPosting] = []
    for idx, job in enumerate(jobs):
        if not isinstance(job, Mapping):
            logger.warning("Ashby %s[%d]: skipping non-dict job", board_token, idx)
            continue
        try:
            raw_id = job.get("id")
            if raw_id is None or isinstance(raw_id, bool):
                raise ValueError("invalid id")

            desc_plain = _safe_str(job.get("descriptionPlain"))
            if desc_plain:
                description_text = desc_plain
            elif isinstance(job.get("descriptionHtml"), str):
                description_text = strip_html(job.get("descriptionHtml"))
            else:
                description_text = ""

            location = _safe_str(job.get("location"))
            if not location and isinstance(job.get("address"), Mapping):
                postal = job["address"].get("postalAddress")
                if isinstance(postal, Mapping):
                    parts = [
                        _safe_str(postal.get("addressLocality")),
                        _safe_str(postal.get("addressRegion")),
                        _safe_str(postal.get("addressCountry")),
                    ]
                    location = ", ".join(p for p in parts if p) or None

            remote = _infer_remote_from_workplace_type(
                job.get("workplaceType"),
                location,
                is_remote_flag=job.get("isRemote"),
            )

            has_comp, salary_min, salary_max, comp_meta = _parse_ashby_compensation(
                job.get("compensation")
            )

            meta: dict[str, Any] = {
                "department": _safe_str(job.get("department")),
                "team": _safe_str(job.get("team")),
                "employment_type": _safe_str(job.get("employmentType")),
                "workplace_type": _safe_str(job.get("workplaceType")),
                **comp_meta,
            }

            posting = _build_posting(
                source="ashby",
                board_token=board_token,
                company=company,
                raw_id=raw_id,
                title=job.get("title"),
                description_text=description_text,
                location=location,
                remote=remote,
                has_compensation=has_comp,
                salary_min=salary_min,
                salary_max=salary_max,
                posted_at=_safe_dt(job.get("publishedAt")),
                updated_at=None,
                fetched_at=fetched_dt,
                url=_safe_str(job.get("jobUrl")) or _safe_str(job.get("applyUrl")),
                metadata=meta,
            )
            postings.append(posting)
        except Exception as exc:
            logger.warning("Ashby %s[%d]: skipping bad posting (%s)", board_token, idx, exc)

    return postings


def parse_board_payload(
    ats: str,
    payload: Any,
    board_token: str,
    company: str,
    fetched_at: datetime | str,
) -> list[JobPosting]:
    """Dispatch payload parsing by ATS platform."""
    ats_key = ats.strip().lower()
    if ats_key == "greenhouse":
        return parse_greenhouse_payload(payload, board_token, company, fetched_at)
    if ats_key == "lever":
        return parse_lever_payload(payload, board_token, company, fetched_at)
    if ats_key == "ashby":
        return parse_ashby_payload(payload, board_token, company, fetched_at)
    raise ValueError(f"Unsupported ATS platform: {ats!r}")


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _load_boards_config(boards_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(boards_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        boards = raw
    elif isinstance(raw, Mapping) and isinstance(raw.get("boards"), list):
        boards = raw["boards"]
    else:
        raise ValueError(f"Invalid boards manifest format in {boards_path}")

    cleaned: list[dict[str, Any]] = []
    for entry in boards:
        if not isinstance(entry, Mapping):
            continue
        ats = _safe_str(entry.get("ats"))
        token = _safe_str(entry.get("token"))
        company = _safe_str(entry.get("company")) or token
        if not ats or ats.lower() not in SUPPORTED_ATS or not token:
            logger.warning("Skipping invalid board entry: %r", entry)
            continue
        cleaned.append(
            {
                "ats": ats.lower(),
                "token": token,
                "company": company,
            }
        )
    return cleaned


def _count_jobs_in_payload(ats: str, payload: Any) -> int:
    if ats == "lever":
        return len(payload) if isinstance(payload, list) else 0
    if isinstance(payload, Mapping) and isinstance(payload.get("jobs"), list):
        return len(payload["jobs"])
    return 0


async def fetch_board_with_retry(
    client: httpx.AsyncClient,
    board: Mapping[str, Any],
    limiter: HostRateLimiter,
    *,
    max_retries: int = 4,
    base_backoff: float = 1.0,
    max_backoff: float = 60.0,
    timeout: float = 30.0,
    include_content: bool = True,
) -> tuple[Any, int, datetime]:
    """Fetch one ATS board payload with rate limiting, Retry-After, and bounded backoff."""
    ats = str(board["ats"]).lower()
    token = str(board["token"])
    url = build_board_url(ats, token, include_content=include_content)
    host = urlsplit(url).netloc

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            async with limiter.limit(host):
                response = await client.get(url, timeout=timeout)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            if attempt >= max_retries:
                raise
            delay = min(max_backoff, base_backoff * (2**attempt)) + random.uniform(0.0, 0.25)
            logger.warning(
                "%s:%s network error (%s), retry %d/%d in %.2fs",
                ats,
                token,
                exc,
                attempt + 1,
                max_retries,
                delay,
            )
            await asyncio.sleep(delay)
            continue

        status = response.status_code
        if status == 200:
            payload = response.json()
            return payload, status, datetime.now(UTC)

        if status in RETRYABLE_STATUS_CODES and attempt < max_retries:
            retry_after = (
                parse_retry_after(response.headers.get("Retry-After")) if status == 429 else None
            )
            if retry_after is not None:
                delay = min(max_backoff, retry_after)
            else:
                delay = min(max_backoff, base_backoff * (2**attempt)) + random.uniform(0.0, 0.25)
            logger.warning(
                "%s:%s HTTP %d, retry %d/%d in %.2fs",
                ats,
                token,
                status,
                attempt + 1,
                max_retries,
                delay,
            )
            await asyncio.sleep(delay)
            continue

        response.raise_for_status()

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to fetch {ats}:{token}")


async def poll_boards(
    boards: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    snapshot_date: str | None = None,
    max_rps: float = 5.0,
    max_concurrency: int = 4,
    max_retries: int = 4,
    timeout: float = 30.0,
    force: bool = False,
) -> dict[str, Any]:
    """Poll ATS boards concurrently with per-board snapshots and resume checkpointing."""
    snap_date = snapshot_date or datetime.now(UTC).strftime("%Y-%m-%d")
    snap_dir = out_dir / snap_date
    snap_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = snap_dir / "checkpoint.json"

    if checkpoint_path.exists() and not force:
        try:
            checkpoint: dict[str, Any] = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("Corrupt checkpoint at %s, starting fresh", checkpoint_path)
            checkpoint = {"snapshot_date": snap_date, "boards": {}}
    else:
        checkpoint = {"snapshot_date": snap_date, "boards": {}}

    checkpoint.setdefault("snapshot_date", snap_date)
    board_records: dict[str, dict[str, Any]] = checkpoint.setdefault("boards", {})

    pending: list[Mapping[str, Any]] = []
    skipped = 0
    for board in boards:
        key = f"{board['ats']}:{board['token']}"
        prev = board_records.get(key)
        safe_token = quote(str(board["token"]).strip(), safe="")
        snapshot_file = snap_dir / board["ats"] / f"{safe_token}.json"
        if (
            not force
            and isinstance(prev, Mapping)
            and prev.get("status") == "ok"
            and snapshot_file.exists()
        ):
            skipped += 1
            continue
        pending.append(board)

    logger.info(
        "Polling %d boards for snapshot %s (%d already checkpointed)",
        len(pending),
        snap_date,
        skipped,
    )

    limiter = HostRateLimiter(max_rps=max_rps, max_concurrency=max_concurrency)
    ckpt_lock = asyncio.Lock()

    async def _poll_one(client: httpx.AsyncClient, board: Mapping[str, Any]) -> None:
        ats = str(board["ats"]).lower()
        token = str(board["token"])
        company = str(board.get("company") or token)
        key = f"{ats}:{token}"
        safe_token = quote(token.strip(), safe="")
        rel_path = f"{ats}/{safe_token}.json"
        target_path = snap_dir / rel_path
        try:
            payload, http_status, fetched_at = await fetch_board_with_retry(
                client,
                board,
                limiter,
                max_retries=max_retries,
                timeout=timeout,
            )
            _write_json_atomic(target_path, payload)
            job_count = _count_jobs_in_payload(ats, payload)
            record = {
                "ats": ats,
                "token": token,
                "company": company,
                "status": "ok",
                "http_status": http_status,
                "job_count": job_count,
                "fetched_at": fetched_at.isoformat(),
                "path": rel_path,
                "error": None,
            }
            logger.info("Fetched %s (%d jobs)", key, job_count)
        except Exception as exc:
            status_code = (
                exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            )
            record = {
                "ats": ats,
                "token": token,
                "company": company,
                "status": "error",
                "http_status": status_code,
                "job_count": 0,
                "fetched_at": datetime.now(UTC).isoformat(),
                "path": None,
                "error": str(exc),
            }
            logger.warning("Failed %s: %s", key, exc)

        async with ckpt_lock:
            board_records[key] = record
            checkpoint["updated_at"] = datetime.now(UTC).isoformat()
            _write_json_atomic(checkpoint_path, checkpoint)

    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    ) as client:
        await asyncio.gather(*(_poll_one(client, board) for board in pending))

    return checkpoint


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Poll live public ATS job boards.")
    parser.add_argument(
        "--boards",
        type=Path,
        default=Path("pipeline/boards.json"),
        help="Path to verified boards JSON manifest.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/ats_snapshots"),
        help="Output root directory for date-partitioned raw snapshots.",
    )
    parser.add_argument(
        "--snapshot-date",
        type=str,
        default=None,
        help="Override snapshot directory date (YYYY-MM-DD, defaults to UTC today).",
    )
    parser.add_argument(
        "--max-rps",
        type=float,
        default=5.0,
        help="Maximum requests per second per host (default: 5.0).",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=4,
        help="Maximum concurrent in-flight requests per host (default: 4).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Maximum retry attempts on HTTP 429/5xx/network errors.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch boards even if already completed in checkpoint.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_parser().parse_args(argv)
    boards = _load_boards_config(args.boards)
    checkpoint = asyncio.run(
        poll_boards(
            boards,
            args.out_dir,
            snapshot_date=args.snapshot_date,
            max_rps=args.max_rps,
            max_concurrency=args.max_concurrency,
            max_retries=args.max_retries,
            timeout=args.timeout,
            force=args.force,
        )
    )
    records = list(checkpoint.get("boards", {}).values())
    ok = [r for r in records if r.get("status") == "ok"]
    err = [r for r in records if r.get("status") != "ok"]
    by_ats: dict[str, tuple[int, int]] = {}
    for r in ok:
        ats = str(r.get("ats"))
        n_boards, n_jobs = by_ats.get(ats, (0, 0))
        by_ats[ats] = (n_boards + 1, n_jobs + int(r.get("job_count", 0)))
    total_jobs = sum(v[1] for v in by_ats.values())
    logger.info(
        "Completed snapshot %s: %d ok boards (%d raw jobs), %d errors",
        checkpoint.get("snapshot_date"),
        len(ok),
        total_jobs,
        len(err),
    )
    for ats in sorted(by_ats):
        nb, nj = by_ats[ats]
        logger.info("  %s: %d boards, %d raw jobs", ats, nb, nj)


if __name__ == "__main__":
    main()
