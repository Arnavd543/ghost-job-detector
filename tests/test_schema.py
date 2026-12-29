"""Unit tests for canonical JobPosting schema, text utilities, and real Parquet contracts."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from pipeline.schema import JobPosting
from pipeline.text_utils import (
    compute_content_hash,
    compute_title_vagueness,
    extract_boilerplate_ratio,
    head_tail_truncate,
    strip_html,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EMSCAD_PARQUET = REPO_ROOT / "data" / "processed" / "emscad.parquet"
ATS_PARQUET = REPO_ROOT / "data" / "processed" / "ats_postings.parquet"

pytestmark = pytest.mark.unit


def _base_posting(**overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "id": "src:board:1",
        "source": "greenhouse",
        "board_token": "acme",
        "company": "Acme Corp",
        "title": "Senior Backend Engineer",
        "description_text": "Build reliable Python services.",
        "location": "San Francisco, CA",
        "remote": False,
        "has_compensation": True,
        "salary_min": 150000.0,
        "salary_max": 200000.0,
        "posted_at": "2026-01-15T12:00:00Z",
        "updated_at": "2026-01-20T15:30:00+02:00",
        "fetched_at": "2026-02-01T00:00:00Z",
        "url": "https://example.com/jobs/1",
        "content_hash": "a" * 64,
        "label_scam": None,
        "label_ghost": None,
        "metadata": {},
    }
    data.update(overrides)
    return data


@pytest.mark.parametrize("source", ["emscad", "greenhouse", "lever", "ashby", "manual"])
def test_job_posting_valid_all_sources(source: str) -> None:
    posting = JobPosting(**_base_posting(source=source, id=f"{source}:1"))
    assert posting.source == source
    assert posting.fetched_at.tzinfo == UTC
    assert posting.content_hash == "a" * 64


def test_job_posting_whitespace_and_hash_normalization() -> None:
    posting = JobPosting(
        **_base_posting(
            id="  greenhouse:\tboard:1  ",
            company="  Acme\n  Corp\u00a0 ",
            title="  Senior   ML\tEngineer ",
            description_text="  Line\tone\n\nline   two  ",
            location="   ",
            board_token="  acme  ",
            content_hash="  ABCDEF" + "0" * 58,
        )
    )
    assert posting.id == "greenhouse: board:1"
    assert posting.company == "Acme Corp"
    assert posting.title == "Senior ML Engineer"
    assert posting.description_text == "Line one line two"
    assert posting.location is None
    assert posting.board_token == "acme"
    assert posting.content_hash == "abcdef" + "0" * 58


def test_job_posting_datetime_parsing_variants() -> None:
    iso_posting = JobPosting(
        **_base_posting(
            posted_at="2026-01-10T10:00:00+05:30",
            updated_at="2026-01-11T04:30:00Z",
            fetched_at=datetime(2026, 1, 12, 8, 0, 0),  # naive -> UTC
        )
    )
    assert iso_posting.posted_at == datetime(2026, 1, 10, 4, 30, 0, tzinfo=UTC)
    assert iso_posting.updated_at == datetime(2026, 1, 11, 4, 30, 0, tzinfo=UTC)
    assert iso_posting.fetched_at == datetime(2026, 1, 12, 8, 0, 0, tzinfo=UTC)

    epoch_sec = 1_700_000_000
    epoch_ms = epoch_sec * 1000
    epoch_posting = JobPosting(
        **_base_posting(
            posted_at=epoch_sec,
            updated_at=epoch_ms,
            fetched_at=epoch_ms,
        )
    )
    expected = datetime.fromtimestamp(epoch_sec, tz=UTC)
    assert epoch_posting.posted_at == expected
    assert epoch_posting.updated_at == expected
    assert epoch_posting.fetched_at == expected


@pytest.mark.parametrize("bad_label", [2, -1, True, False, "1", 0.5])
def test_job_posting_rejects_invalid_labels(bad_label: object) -> None:
    with pytest.raises(ValidationError):
        JobPosting(**_base_posting(label_scam=bad_label))
    with pytest.raises(ValidationError):
        JobPosting(**_base_posting(label_ghost=bad_label))


@pytest.mark.parametrize("bad_source", ["indeed", "linkedin", "GLASSDOOR", ""])
def test_job_posting_rejects_invalid_source(bad_source: str) -> None:
    with pytest.raises(ValidationError):
        JobPosting(**_base_posting(source=bad_source))


@pytest.mark.parametrize("bad_salary", [-1.0, -0.01, math.nan, math.inf, -math.inf, True])
def test_job_posting_rejects_invalid_salary(bad_salary: object) -> None:
    with pytest.raises(ValidationError):
        JobPosting(**_base_posting(salary_min=bad_salary, salary_max=None))
    with pytest.raises(ValidationError):
        JobPosting(**_base_posting(salary_min=None, salary_max=bad_salary))


def test_job_posting_rejects_inverted_salary_bounds() -> None:
    with pytest.raises(ValidationError, match="salary_min"):
        JobPosting(**_base_posting(salary_min=200000.0, salary_max=100000.0))


def test_job_posting_accepts_missing_and_null_description() -> None:
    posting = JobPosting(
        **_base_posting(description_text=None, salary_min=None, salary_max=None, posted_at=None)
    )
    assert posting.description_text == ""
    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.posted_at is None


def test_strip_html_standard_and_double_escaped() -> None:
    assert strip_html("<p>Hello <b>world</b>!</p><br/>Next line") == "Hello world ! Next line"
    double_escaped = "&lt;div&gt;&lt;p&gt;Hello&lt;/p&gt;&lt;/div&gt;"
    assert strip_html(double_escaped) == "Hello"


def test_strip_html_removes_script_and_style() -> None:
    raw = "<div><style>.x{color:red}</style><script>alert(1)</script><p>Real content</p></div>"
    cleaned = strip_html(raw)
    assert "alert" not in cleaned
    assert "color:red" not in cleaned
    assert cleaned == "Real content"


def test_strip_html_unicode_nfkc_and_math_expression_preserved() -> None:
    assert strip_html("<p>\uff28\uff45\uff4c\uff4c\uff4f\u00a0World</p>") == "Hello World"
    math_expr = "Ensure a < b and c > d for all thresholds"
    assert strip_html(math_expr) == math_expr
    assert strip_html(None) == ""
    assert strip_html("") == ""


def test_compute_content_hash_deterministic_and_sensitive() -> None:
    h1 = compute_content_hash("Senior  Engineer", "Build   APIs\nnow.")
    h2 = compute_content_hash("senior engineer", "build apis now.")
    h3 = compute_content_hash("Senior Engineer", "Build APIs tomorrow.")
    assert len(h1) == 64
    assert h1 == h2
    assert h1 != h3


def test_head_tail_truncate_cases() -> None:
    assert head_tail_truncate("") == ""
    short = "one two three four"
    assert head_tail_truncate(short, head_words=5, tail_words=5) == short

    words = [f"w{i}" for i in range(10)]
    text = " ".join(words)
    assert head_tail_truncate(text, head_words=3, tail_words=2) == "w0 w1 w2 ... w8 w9"
    assert head_tail_truncate(text, head_words=0, tail_words=3) == "w7 w8 w9"
    assert head_tail_truncate(text, head_words=3, tail_words=0) == "w0 w1 w2"
    assert head_tail_truncate(text, head_words=0, tail_words=0) == ""

    with pytest.raises(ValueError):
        head_tail_truncate(text, head_words=-1, tail_words=1)


def test_boilerplate_ratio_and_title_vagueness() -> None:
    concrete = (
        "You will design distributed storage engines in Rust. "
        "You will optimize tail latency across multi-region clusters. "
        "You will mentor three backend engineers on our platform team."
    )
    boilerplate = (
        "We are an equal employment opportunity employer. "
        "All qualified applicants will receive consideration without regard to race or gender. "
        "Employment is contingent upon a background check and drug screen. "
        "No unsolicited third-party resumes from staffing agencies."
    )
    r_concrete = extract_boilerplate_ratio(concrete)
    r_boiler = extract_boilerplate_ratio(boilerplate)
    assert 0.0 <= r_concrete <= 1.0
    assert 0.0 <= r_boiler <= 1.0
    assert r_boiler > r_concrete

    v_specific = compute_title_vagueness("Senior Distributed Systems Engineer")
    v_evergreen = compute_title_vagueness("General Application - Talent Community")
    assert 0.0 <= v_specific <= 1.0
    assert 0.0 <= v_evergreen <= 1.0
    assert v_evergreen > v_specific


@pytest.mark.skipif(not EMSCAD_PARQUET.exists(), reason="EMSCAD parquet not generated")
def test_real_emscad_parquet_contract() -> None:
    df = pd.read_parquet(EMSCAD_PARQUET)
    assert len(df) == 17_880
    assert int(df["label_scam"].sum()) == 866
    for col in ("id", "source", "company", "title", "content_hash", "label_scam"):
        assert df[col].notna().all(), f"Unexpected nulls in EMSCAD column {col!r}"
    assert df["posted_at"].isna().all()
    assert df["label_ghost"].isna().all()


@pytest.mark.skipif(not ATS_PARQUET.exists(), reason="ATS parquet not generated")
def test_real_ats_parquet_contract() -> None:
    df = pd.read_parquet(ATS_PARQUET)
    assert len(df) >= 5_000
    assert {"greenhouse", "lever", "ashby"}.issubset(set(df["source"].unique()))
    assert (df["days_open"].dropna() >= 0).all()
    assert df["label_ghost"].isna().all()
    assert (df["content_hash"].astype(str).str.len() == 64).all()
