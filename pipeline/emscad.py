"""Loader and normalizer for the real EMSCAD fake job postings dataset."""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from pipeline.schema import JobPosting
from pipeline.text_utils import (
    compute_content_hash,
    compute_title_vagueness,
    extract_boilerplate_ratio,
    normalize_whitespace,
    strip_html,
)

PRIMARY_REPO = "victor/real-or-fake-fake-jobposting-prediction"
FALLBACK_REPO = "haoxianc/shivamb_real-or-fake-fake-jobposting-prediction"
CSV_FILENAME = "fake_job_postings.csv"

DEFAULT_RAW_PATH = Path("data/raw/emscad/fake_job_postings.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/emscad.parquet")

EXPECTED_ROWS = 17_880
EXPECTED_FRAUDULENT = 866

_SALARY_RANGE_RE = re.compile(r"^\$?\s*(\d+(?:\.\d+)?)\s*-\s*\$?\s*(\d+(?:\.\d+)?)$")


def download_emscad_csv(
    raw_path: Path = DEFAULT_RAW_PATH,
    *,
    force: bool = False,
    repos: tuple[str, ...] = (PRIMARY_REPO, FALLBACK_REPO),
    timeout_seconds: float = 120.0,
) -> tuple[Path, str]:
    """Download ``fake_job_postings.csv`` from Hugging Face Hub if not cached.

    Returns ``(path, source_label)`` where ``source_label`` is ``"cache"`` or the
    repository slug that served the file.
    """
    if raw_path.exists() and raw_path.stat().st_size > 0 and not force:
        return raw_path, "cache"

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = raw_path.with_suffix(f"{raw_path.suffix}.part")
    errors: list[str] = []

    with httpx.Client(follow_redirects=True, timeout=timeout_seconds) as client:
        for repo in repos:
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{CSV_FILENAME}"
            try:
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    with tmp_path.open("wb") as fh:
                        for chunk in response.iter_bytes(chunk_size=1024 * 64):
                            if chunk:
                                fh.write(chunk)
                if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                    raise ValueError("downloaded file is empty")
                tmp_path.replace(raw_path)
                return raw_path, repo
            except Exception as exc:  # noqa: BLE001
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                errors.append(f"{repo}: {exc}")

    detail = "; ".join(errors)
    raise RuntimeError(f"Failed to download EMSCAD CSV from all Hugging Face repos ({detail})")


def _clean_optional_str(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = strip_html(str(value))
    return text or None


def _clean_binary_flag(value: Any) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if isinstance(value, bool):
        return value
    try:
        return int(float(value)) == 1
    except (TypeError, ValueError):
        return str(value).strip().lower() in {"1", "true", "yes"}


def parse_salary_range(raw: Any) -> tuple[float | None, float | None]:
    """Safely parse EMSCAD ``salary_range`` strings such as ``"50000-60000"``.

    Returns ``(salary_min, salary_max)`` or ``(None, None)`` for missing, non-numeric,
    negative, zero-only, or malformed values. Inverted ranges (e.g. ``"80000-50000"``)
    are swapped so ``salary_min <= salary_max``.
    """
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None, None
    cleaned = normalize_whitespace(str(raw)).replace(",", "")
    if not cleaned:
        return None, None

    match = _SALARY_RANGE_RE.match(cleaned)
    if not match:
        return None, None

    lo = float(match.group(1))
    hi = float(match.group(2))
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < 0.0:
        return None, None
    if lo == 0.0 and hi == 0.0:
        return None, None
    if lo > hi:
        lo, hi = hi, lo
    return lo, hi


def derive_company_signature(company_profile: str | None, job_id: str) -> tuple[str, bool]:
    """Derive a deterministic grouping key for EMSCAD rows.

    EMSCAD has no explicit ``company_name`` column. Non-empty ``company_profile``
    values are hashed after HTML stripping and whitespace/case normalization into
    ``emscad_co_{sha256[:12]}``. Rows with empty ``company_profile`` receive a unique
    ``emscad_anon_{job_id}`` identifier so unrelated postings are never collapsed into
    one giant synthetic company.
    """
    cleaned = normalize_whitespace(company_profile or "")
    if cleaned:
        digest = hashlib.sha256(cleaned.lower().encode("utf-8")).hexdigest()[:12]
        return f"emscad_co_{digest}", True
    return f"emscad_anon_{job_id}", False


def normalize_emscad_row(row: dict[str, Any], fetched_at: datetime) -> JobPosting:
    """Normalize a single raw EMSCAD CSV row into a validated :class:`JobPosting`."""
    raw_job_id = row.get("job_id")
    if raw_job_id is None or (isinstance(raw_job_id, float) and math.isnan(raw_job_id)):
        raise ValueError("EMSCAD row missing job_id")
    job_id = str(int(float(raw_job_id))) if str(raw_job_id).strip() else ""
    if not job_id:
        raise ValueError("EMSCAD row has empty job_id")

    profile_clean = _clean_optional_str(row.get("company_profile"))
    description_clean = _clean_optional_str(row.get("description"))
    requirements_clean = _clean_optional_str(row.get("requirements"))
    benefits_clean = _clean_optional_str(row.get("benefits"))

    company, has_company_profile = derive_company_signature(profile_clean, job_id)
    title = _clean_optional_str(row.get("title")) or "[untitled]"
    description_text = normalize_whitespace(
        " ".join(
            part
            for part in (profile_clean, description_clean, requirements_clean, benefits_clean)
            if part
        )
    )

    raw_salary = row.get("salary_range")
    raw_salary_str = (
        None
        if raw_salary is None or (isinstance(raw_salary, float) and math.isnan(raw_salary))
        else normalize_whitespace(str(raw_salary)) or None
    )
    salary_min, salary_max = parse_salary_range(raw_salary_str)
    has_compensation = salary_min is not None or salary_max is not None

    telecommuting = _clean_binary_flag(row.get("telecommuting"))
    has_company_logo = _clean_binary_flag(row.get("has_company_logo"))
    has_questions = _clean_binary_flag(row.get("has_questions"))

    raw_fraud = row.get("fraudulent")
    if raw_fraud is None or (isinstance(raw_fraud, float) and math.isnan(raw_fraud)):
        raise ValueError(f"EMSCAD row {job_id} missing fraudulent label")
    label_scam = int(float(raw_fraud))
    if label_scam not in (0, 1):
        raise ValueError(f"EMSCAD row {job_id} has invalid fraudulent label: {raw_fraud!r}")

    metadata: dict[str, Any] = {
        "department": _clean_optional_str(row.get("department")),
        "employment_type": _clean_optional_str(row.get("employment_type")),
        "required_experience": _clean_optional_str(row.get("required_experience")),
        "required_education": _clean_optional_str(row.get("required_education")),
        "industry": _clean_optional_str(row.get("industry")),
        "function": _clean_optional_str(row.get("function")),
        "has_company_logo": has_company_logo,
        "has_questions": has_questions,
        "has_company_profile": has_company_profile,
        "telecommuting": telecommuting,
        "raw_salary_range": raw_salary_str,
        "boilerplate_ratio": extract_boilerplate_ratio(description_text),
        "title_vagueness": compute_title_vagueness(title),
        "description_len": len(description_text),
    }

    return JobPosting(
        id=f"emscad:emscad:{job_id}",
        source="emscad",
        board_token="emscad",
        company=company,
        title=title,
        description_text=description_text,
        location=_clean_optional_str(row.get("location")),
        remote=telecommuting,
        has_compensation=has_compensation,
        salary_min=salary_min,
        salary_max=salary_max,
        posted_at=None,
        updated_at=None,
        fetched_at=fetched_at,
        url=None,
        content_hash=compute_content_hash(title, description_text),
        label_scam=label_scam,
        label_ghost=None,
        metadata=metadata,
    )


def load_emscad_dataframe(
    raw_path: Path = DEFAULT_RAW_PATH,
    *,
    force_download: bool = False,
    strict: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch (if needed), validate, and normalize the EMSCAD CSV into a DataFrame."""
    csv_path, download_source = download_emscad_csv(raw_path=raw_path, force=force_download)
    raw_df = pd.read_csv(csv_path, keep_default_na=True, low_memory=False)
    fetched_at = datetime.now(UTC)

    records: list[dict[str, Any]] = []
    for row in raw_df.to_dict(orient="records"):
        posting = normalize_emscad_row(row, fetched_at=fetched_at)
        records.append(posting.model_dump())

    df = pd.DataFrame(records)
    # Keep nullable datetime columns explicitly typed as UTC timestamps in Parquet.
    for col in ("posted_at", "updated_at", "fetched_at"):
        df[col] = pd.to_datetime(df[col], utc=True)

    n_rows = len(df)
    n_fraud = int((df["label_scam"] == 1).sum())
    if strict and (n_rows != EXPECTED_ROWS or n_fraud != EXPECTED_FRAUDULENT):
        raise ValueError(
            f"EMSCAD count mismatch: got rows={n_rows}, fraudulent={n_fraud}; "
            f"expected rows={EXPECTED_ROWS}, fraudulent={EXPECTED_FRAUDULENT}"
        )

    n_with_profile = int(sum(1 for m in df["metadata"] if m["has_company_profile"]))
    n_with_salary = int(df["has_compensation"].sum())
    stats = {
        "download_source": download_source,
        "raw_path": str(csv_path),
        "n_rows": n_rows,
        "n_fraudulent": n_fraud,
        "fraud_rate": round(n_fraud / n_rows, 6) if n_rows else 0.0,
        "n_unique_company_signatures": int(df["company"].nunique()),
        "n_with_company_profile": n_with_profile,
        "n_without_company_profile": n_rows - n_with_profile,
        "n_with_parsed_salary": n_with_salary,
    }
    return df, stats


def save_emscad_parquet(
    df: pd.DataFrame,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Persist normalized EMSCAD postings to Parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, engine="pyarrow")
    return output_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and normalize the real EMSCAD dataset to Parquet."
    )
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--force", action="store_true", help="Re-download CSV even if cached.")
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Warn instead of failing if counts differ from 17,880 / 866.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    df, stats = load_emscad_dataframe(
        raw_path=args.raw_path,
        force_download=args.force,
        strict=not args.no_strict,
    )
    if args.no_strict and (
        stats["n_rows"] != EXPECTED_ROWS or stats["n_fraudulent"] != EXPECTED_FRAUDULENT
    ):
        print(
            f"WARNING: EMSCAD counts ({stats['n_rows']} rows, {stats['n_fraudulent']} fraudulent) "
            f"differ from expected ({EXPECTED_ROWS}, {EXPECTED_FRAUDULENT}).",
            file=sys.stderr,
        )
    out = save_emscad_parquet(df, output_path=args.output)
    print(f"Saved normalized EMSCAD dataset to {out}")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
