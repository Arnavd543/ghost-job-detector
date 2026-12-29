"""Unified Pydantic v2 schema for job postings across all data sources."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pipeline.text_utils import normalize_whitespace

JobSource = Literal["emscad", "greenhouse", "lever", "ashby", "manual"]


def _parse_utc_datetime(value: Any, *, allow_none: bool) -> datetime | None:
    """Parse datetime-like values into timezone-aware UTC datetimes."""
    if value is None:
        if allow_none:
            return None
        raise ValueError("datetime value cannot be None")

    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            if allow_none:
                return None
            raise ValueError("datetime string cannot be empty")
        if cleaned.endswith("Z"):
            cleaned = f"{cleaned[:-1]}+00:00"
        dt = datetime.fromisoformat(cleaned)
    elif isinstance(value, bool):
        raise ValueError("boolean is not a valid datetime")
    elif isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError("non-finite timestamp")
        # Treat values above year ~2286 in seconds as millisecond epoch timestamps.
        seconds = value / 1000.0 if abs(value) > 1e11 else float(value)
        dt = datetime.fromtimestamp(seconds, tz=UTC)
    elif isinstance(value, datetime):
        dt = value
    else:
        raise ValueError(f"unsupported datetime type: {type(value).__name__}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class JobPosting(BaseModel):
    """Canonical representation of a normalized job posting."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    source: JobSource
    board_token: str | None = None
    company: str
    title: str
    description_text: str
    location: str | None = None
    remote: bool | None = None
    has_compensation: bool = False
    salary_min: float | None = None
    salary_max: float | None = None
    posted_at: datetime | None = None
    updated_at: datetime | None = None
    fetched_at: datetime
    url: str | None = None
    content_hash: str
    label_scam: int | None = None
    label_ghost: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "company", "title", "content_hash", mode="before")
    @classmethod
    def _validate_required_str(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("expected a string")
        cleaned = normalize_whitespace(value)
        if not cleaned:
            raise ValueError("value cannot be empty or whitespace-only")
        return cleaned

    @field_validator("content_hash", mode="after")
    @classmethod
    def _lowercase_hash(cls, value: str) -> str:
        return value.lower()

    @field_validator("description_text", mode="before")
    @classmethod
    def _normalize_description(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("description_text must be a string")
        return normalize_whitespace(value)

    @field_validator("board_token", "location", "url", mode="before")
    @classmethod
    def _normalize_optional_str(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("expected a string or None")
        cleaned = normalize_whitespace(value)
        return cleaned or None

    @field_validator("posted_at", "updated_at", mode="before")
    @classmethod
    def _validate_optional_dt(cls, value: Any) -> datetime | None:
        return _parse_utc_datetime(value, allow_none=True)

    @field_validator("fetched_at", mode="before")
    @classmethod
    def _validate_required_dt(cls, value: Any) -> datetime:
        parsed = _parse_utc_datetime(value, allow_none=False)
        assert parsed is not None
        return parsed

    @field_validator("label_scam", "label_ghost", mode="before")
    @classmethod
    def _validate_binary_label(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("label must be 0, 1, or None (not bool)")
        if isinstance(value, int) and value in (0, 1):
            return value
        raise ValueError(f"label must be 0, 1, or None; got {value!r}")

    @field_validator("salary_min", "salary_max", mode="before")
    @classmethod
    def _validate_salary(cls, value: Any) -> float | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("salary cannot be bool")
        num = float(value)
        if not math.isfinite(num) or num < 0:
            raise ValueError(f"salary must be finite and >= 0; got {value!r}")
        return num

    @model_validator(mode="after")
    def _validate_salary_bounds(self) -> JobPosting:
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError(
                f"salary_min ({self.salary_min}) must be <= salary_max ({self.salary_max})"
            )
        return self
