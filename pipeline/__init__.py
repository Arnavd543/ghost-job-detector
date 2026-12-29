"""Data ingestion, schema, and text-processing pipeline for ghost-job detection."""

from pipeline.schema import JobPosting, JobSource
from pipeline.text_utils import (
    compute_content_hash,
    compute_title_vagueness,
    extract_boilerplate_ratio,
    head_tail_truncate,
    normalize_whitespace,
    strip_html,
)

__all__ = [
    "JobPosting",
    "JobSource",
    "compute_content_hash",
    "compute_title_vagueness",
    "extract_boilerplate_ratio",
    "head_tail_truncate",
    "normalize_whitespace",
    "strip_html",
]
