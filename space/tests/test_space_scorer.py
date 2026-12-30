"""Tests for space/scorer.py, ats_fetch.py, benchmarks.py, and app.py."""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from space.app import EXAMPLES, analyze_posting
from space.ats_fetch import (
    MAX_RESPONSE_BYTES,
    FetchedPosting,
    fetch_ats_posting,
    parse_ats_url,
)
from space.benchmarks import load_benchmark_summary
from space.scorer import (
    DEFAULT_META_MODEL,
    NEUTRAL_DAYS_OPEN_LOG,
    GhostJobScorer,
    _evaluate_head,
    build_head_tail_text,
    compute_boilerplate_ratio,
    compute_urgent_language_score,
    describe_feature,
    detect_compensation,
    detect_free_email_domain,
    detect_remote,
    detect_repost_signal,
    extract_features,
    get_risk_tier,
    html_to_clean_text,
    parse_iso_days_open,
    parse_relative_days_open,
    score_with_meta_model,
    sigmoid,
    standardize,
    truncate_head_tail_token_ids,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SPACE_DIR = REPO_ROOT / "space"

CLEAN_FEATURES: dict[str, float] = {
    "days_open_log": math.log1p(2),
    "has_compensation": 1.0,
    "description_len_log": math.log1p(2000),
    "has_company_logo": 1.0,
    "remote_flag": 0.0,
    "urgent_language_score": 0.0,
    "free_email_domain": 0.0,
    "boilerplate_ratio": 0.05,
    "repost_signal": 0.0,
    "ats_missing": 0.0,
}


class _FakeInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeTokenizer:
    def __init__(self, ids: list[int], special: dict[str, int] | None = None) -> None:
        self._ids = ids
        self._special = special or {"[CLS]": 101, "[SEP]": 102}
        self.last_text: str | None = None

    def encode(self, text: str) -> SimpleNamespace:
        self.last_text = text
        return SimpleNamespace(ids=list(self._ids))

    def token_to_id(self, token: str) -> int | None:
        return self._special.get(token)


class _FakeOnnxSession:
    def __init__(
        self,
        logits: Any,
        input_names: list[str] | None = None,
        raise_on_run: bool = False,
    ) -> None:
        self._logits = logits
        self._input_names = input_names or ["input_ids", "attention_mask", "token_type_ids"]
        self._raise_on_run = raise_on_run
        self.last_feeds: dict[str, np.ndarray] | None = None
        self.get_inputs_calls = 0

    def get_inputs(self) -> list[_FakeInput]:
        self.get_inputs_calls += 1
        return [_FakeInput(name) for name in self._input_names]

    def run(self, output_names: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.last_feeds = feeds
        if self._raise_on_run:
            raise RuntimeError("boom")
        return [np.asarray(self._logits, dtype=np.float32)]


def test_meta_model_json_matches_extension_copy() -> None:
    ext_meta = json.loads(
        (REPO_ROOT / "extension/public/models/meta_model.json").read_text(encoding="utf-8")
    )
    space_meta = json.loads((SPACE_DIR / "models/meta_model.json").read_text(encoding="utf-8"))
    artifact_meta = json.loads(
        (REPO_ROOT / "data/artifacts/meta_model.json").read_text(encoding="utf-8")
    )
    assert space_meta == ext_meta
    assert space_meta == artifact_meta
    assert space_meta["is_placeholder"] is False
    assert space_meta["version"] == DEFAULT_META_MODEL["version"]


def test_calibration_math_and_parity_with_ts_fixtures() -> None:
    stats = {"days_open_log": {"mean": 2.5, "std": 1.2}, "zero_std": {"mean": 3.0, "std": 0.0}}
    assert standardize("days_open_log", 3.7, stats) == pytest.approx(1.0, abs=1e-6)
    assert standardize("zero_std", 4.2, stats) == 4.2
    assert standardize("unlisted_feature", 0.8, stats) == 0.8

    assert sigmoid(float("inf")) == 1.0
    assert sigmoid(float("-inf")) == 0.0
    assert sigmoid(float("nan")) == 0.0
    assert sigmoid(0.0) == pytest.approx(0.5, abs=1e-12)
    assert sigmoid(-1000.0) == 0.0
    assert sigmoid(1000.0) == 1.0

    # Matches extension/tests/meta_scorer.test.ts exactly.
    minimal_spec: dict[str, Any] = {
        "version": "test",
        "model_name": "test",
        "max_length": 512,
        "head_tokens": 256,
        "tail_tokens": 256,
        "temperature": {"scam": 2.0, "ghost": 4.0},
        "scam_head": {
            "intercept": 0.1,
            "weights": {"text_scam_logit": 1.0},
            "platt_a": 1.5,
            "platt_b": -0.2,
        },
        "ghost_head": {
            "intercept": 0.0,
            "weights": {"text_ghost_logit": 1.0, "days_open_log": 0.5},
            "platt_a": 0.8,
            "platt_b": 0.3,
        },
        "feature_stats": {"days_open_log": {"mean": 2.0, "std": 2.0}},
        "thresholds": {"low": 0.35, "high": 0.65},
    }
    features = {**CLEAN_FEATURES, "days_open_log": 4.0}
    result = score_with_meta_model(minimal_spec, features, {"scam": 2.0, "ghost": 4.0})

    expected_scam = sigmoid(1.5 * (0.1 + 2.0 / 2.0) - 0.2)
    expected_ghost = sigmoid(0.8 * (0.0 + 4.0 / 4.0 + 0.5 * ((4.0 - 2.0) / 2.0)) + 0.3)
    assert result["scamScore"] == pytest.approx(expected_scam, abs=1e-6)
    assert result["ghostScore"] == pytest.approx(expected_ghost, abs=1e-6)
    assert result["overallScore"] == pytest.approx(max(expected_scam, expected_ghost), abs=1e-6)

    thresholds = {"low": 0.35, "high": 0.65}
    assert get_risk_tier(0.1, thresholds) == "low"
    assert get_risk_tier(0.349, thresholds) == "low"
    assert get_risk_tier(0.35, thresholds) == "medium"
    assert get_risk_tier(0.649, thresholds) == "medium"
    assert get_risk_tier(0.65, thresholds) == "high"
    assert get_risk_tier(0.95, thresholds) == "high"


def test_html_cleaning_and_regex_extractors() -> None:
    raw = (
        "<script>alert(1)</script><style>.a{color:red}</style>"
        "<p>Hello&nbsp;<strong>Team</strong></p><ul><li>Python &amp; SQL</li></ul>"
        "&#39;Quote&#39; &#x21;"
    )
    cleaned = html_to_clean_text(raw)
    assert "alert" not in cleaned
    assert "color:red" not in cleaned
    assert "Hello Team" in cleaned
    assert "Python & SQL" in cleaned
    assert "- Python & SQL" not in cleaned
    assert "'Quote' !" in cleaned

    # Entity-encoded Greenhouse HTML tags and math inequalities.
    assert html_to_clean_text("&lt;p&gt;Build APIs.&lt;/p&gt;") == "Build APIs."
    assert html_to_clean_text("&lt;script&gt;alert(1)&lt;/script&gt;<p>Hi</p>") == "Hi"
    assert (
        html_to_clean_text("experience < 5 years and salary > 100k")
        == "experience < 5 years and salary > 100k"
    )
    assert html_to_clean_text("<ul><li>Python &amp; SQL</li></ul>") == "Python & SQL"

    comp = detect_compensation("Base salary: $150,000 - $180,000/yr plus bonus")
    assert comp["hasCompensation"] is True
    assert "$150,000" in comp["compensationText"]
    assert detect_compensation("We love innovation.")["hasCompensation"] is False
    assert detect_compensation("Coffee budget $25 per visit")["hasCompensation"] is False

    # Funding rounds must NOT match as salary.
    for funding in (
        "$150M Series B",
        "$1.5B",
        "$20m",
        "$100 million",
        "$2 billion",
        "Base salary: $150M",
    ):
        assert detect_compensation(funding)["hasCompensation"] is False, funding

    # Valid compensation formats including trailing punctuation, k-ranges, /week, /hr.
    for valid in (
        "$1,200/week",
        "$120k",
        "$80k",
        "$45/hr",
        "$150,000 - $180,000/yr",
        "$120k to $150k",
        "120k to 150k",
        "120k - 150k",
        "€60,000 - €80,000",
        "£45,000",
        "$150,000.",
    ):
        assert detect_compensation(valid)["hasCompensation"] is True, valid

    assert detect_remote("Fully distributed role") is True
    assert detect_remote("On-site in Austin") is False
    assert detect_repost_signal("This role was re-posted yesterday") is True
    assert detect_repost_signal("New role opened today") is False

    assert detect_free_email_domain("Send CV to recruiter@gmail.com") == 1
    assert detect_free_email_domain("Send CV to jobs@stripe.com") == 0

    assert compute_urgent_language_score("") == 0.0
    assert compute_urgent_language_score("Normal engineering job") == 0.0
    assert compute_urgent_language_score("Message on Telegram") == pytest.approx(0.25)
    assert (
        compute_urgent_language_score(
            "Urgently hiring! Telegram, WhatsApp, wire transfer, upfront fee, guaranteed income"
        )
        == 1.0
    )

    # Duplicate sentence + boilerplate cues (exact JS formula check).
    dup_desc = (
        "This is a long repeated sentence about our culture.\n"
        "This is a long repeated sentence about our culture.\n"
        "We are an equal opportunity employer in a fast-paced environment."
    )
    ratio = compute_boilerplate_ratio(dup_desc)
    assert 0.3 < ratio <= 1.0
    assert compute_boilerplate_ratio("") == 0.0


def test_extract_features_handles_defaults_and_ats_override() -> None:
    features = extract_features(
        {
            "title": "Engineer",
            "company": "Acme",
            "description": "Short role description with no salary listed.",
            "daysOpen": None,
            "hasCompanyLogo": False,
        },
        ats={"status": "missing", "hasCompensation": True},
    )
    assert features["days_open_log"] == pytest.approx(NEUTRAL_DAYS_OPEN_LOG)
    assert features["has_compensation"] == 1.0
    assert features["ats_missing"] == 1.0
    assert features["has_company_logo"] == 0.0
    assert features["description_len_log"] == pytest.approx(
        math.log1p(len("Short role description with no salary listed."))
    )

    # Also supports snake_case keys from ats_fetch.py.
    snake = extract_features(
        {
            "title": "Backend Eng",
            "company": "Co",
            "location": "Remote",
            "description": "x" * 100,
            "days_open": 10.0,
            "has_compensation": True,
            "has_company_logo": True,
            "remote_flag": True,
            "reposted": True,
        }
    )
    assert snake["days_open_log"] == pytest.approx(math.log1p(10.0))
    assert snake["has_compensation"] == 1.0
    assert snake["has_company_logo"] == 1.0
    assert snake["remote_flag"] == 1.0
    assert snake["repost_signal"] == 1.0


def test_parse_relative_days_open_and_iso() -> None:
    ref = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    # Bare durations without posting verb or 'ago' must return None.
    for rejected in (
        "first 90 days",
        "in your first 90 days",
        "5+ years experience",
        "3+ years Python",
        "garbage text 12345",
        "",
        None,
    ):
        assert parse_relative_days_open(rejected, now_dt=ref) is None, rejected

    assert parse_relative_days_open("Posted 45 days ago", now_dt=ref) == pytest.approx(45.0)
    assert parse_relative_days_open("3 weeks ago", now_dt=ref) == pytest.approx(21.0)
    assert parse_relative_days_open("30+ days ago", now_dt=ref) == pytest.approx(30.0)
    assert parse_relative_days_open("Reposted 1 month ago", now_dt=ref) == pytest.approx(30.0)
    assert parse_relative_days_open("Posted today", now_dt=ref) == 0.0
    assert parse_relative_days_open("today", now_dt=ref) == 0.0
    assert parse_relative_days_open("just now", now_dt=ref) == 0.0
    assert parse_relative_days_open("yesterday", now_dt=ref) == 1.0
    assert parse_relative_days_open("2 hours ago", now_dt=ref) == pytest.approx(2.0 / 24.0)
    assert parse_relative_days_open("2026-06-05", now_dt=ref) == pytest.approx(10.5)
    assert parse_relative_days_open("Jun 5, 2026", now_dt=ref) == pytest.approx(10.5)
    assert parse_iso_days_open("2026-06-05T12:00:00Z", now_dt=ref) == pytest.approx(10.0)


def test_head_tail_text_and_token_truncation() -> None:
    import inspect

    assert inspect.signature(build_head_tail_text).parameters["max_chars"].default == 32_000
    no_company = build_head_tail_text("Senior Eng", "Build APIs", "SecretCompanyXYZ")
    assert no_company == "Senior Eng\nBuild APIs"
    assert "SecretCompanyXYZ" not in no_company

    long_desc = "HEAD_MARKER " + ("x" * 5000) + " TAIL_MARKER"
    combined = build_head_tail_text("Senior Eng", long_desc, "Acme", max_chars=200)
    assert len(combined) <= 200
    assert "HEAD_MARKER" in combined
    assert "TAIL_MARKER" in combined
    assert "\n...\n" in combined

    assert truncate_head_tail_token_ids([1, 2, 3], 0, 2, 2) == []
    assert truncate_head_tail_token_ids([101, 2, 3, 102], 10, 4, 4, 101, 102) == [
        101,
        2,
        3,
        102,
    ]
    assert truncate_head_tail_token_ids([101, 2, 3, 102], 4, 2, 2, 101, 102) == [
        101,
        2,
        3,
        102,
    ]

    ids = [101, *range(10, 30), 102]
    trunc = truncate_head_tail_token_ids(ids, 8, 256, 256, cls_token_id=101, sep_token_id=102)
    assert len(trunc) == 8
    assert trunc[0] == 101
    assert trunc[-1] == 102
    assert trunc[1:4] == [10, 11, 12]
    assert trunc[4:7] == [27, 28, 29]

    # Without special tokens.
    no_spec = truncate_head_tail_token_ids(list(range(20)), 6, 4, 2)
    assert no_spec == [0, 1, 2, 3, 18, 19]


def test_monotonicity_invariants_and_reason_attribution() -> None:
    spec = DEFAULT_META_MODEL
    fresh = score_with_meta_model(spec, CLEAN_FEATURES, {"scam": 0.0, "ghost": 0.0})
    stale = score_with_meta_model(
        spec,
        {
            **CLEAN_FEATURES,
            "days_open_log": math.log1p(180),
            "repost_signal": 1.0,
            "ats_missing": 1.0,
        },
        {"scam": 0.0, "ghost": 0.0},
    )
    assert stale["ghostScore"] > fresh["ghostScore"]

    no_comp = score_with_meta_model(
        spec, {**CLEAN_FEATURES, "has_compensation": 0.0}, {"scam": 0.0, "ghost": 0.0}
    )
    assert fresh["ghostScore"] < no_comp["ghostScore"]
    assert fresh["scamScore"] < no_comp["scamScore"]

    scammy = score_with_meta_model(
        spec,
        {**CLEAN_FEATURES, "urgent_language_score": 0.9, "free_email_domain": 1.0},
        {"scam": 0.0, "ghost": 0.0},
    )
    assert scammy["scamScore"] > fresh["scamScore"]

    higher = score_with_meta_model(spec, CLEAN_FEATURES, {"scam": 2.0, "ghost": 2.0})
    assert higher["scamScore"] > fresh["scamScore"]
    assert higher["ghostScore"] > fresh["ghostScore"]

    risky = {
        "days_open_log": math.log1p(120),
        "has_compensation": 1.0,
        "description_len_log": math.log1p(1500),
        "has_company_logo": 1.0,
        "remote_flag": 1.0,
        "urgent_language_score": 0.75,
        "free_email_domain": 1.0,
        "boilerplate_ratio": 0.8,
        "repost_signal": 1.0,
        "ats_missing": 1.0,
    }
    res = score_with_meta_model(
        spec,
        risky,
        {"scam": 0.0, "ghost": 0.0},
        context={
            "modelMode": "heuristic_fallback",
            "daysOpen": 120,
            "compensationText": "$120k - $150k",
        },
    )
    assert len(res["reasons"]) == 3
    for i in range(1, len(res["reasons"])):
        assert abs(res["reasons"][i - 1]["contribution"]) >= (
            abs(res["reasons"][i]["contribution"]) - 1e-9
        )
    for reason in res["reasons"]:
        assert reason["feature"] not in ("text_ghost_logit", "text_scam_logit")
    feats = {r["feature"] for r in res["reasons"]}
    assert "ats_missing" in feats
    assert "free_email_domain" in feats

    # has_compensation direction handling & suppression of misleading positive risk pill.
    pos_dec = describe_feature(
        "has_compensation", 1.0, "decreases_risk", {"compensationText": "$150k"}
    )
    assert pos_dec["label"] == "Salary disclosed"
    pos_inc = describe_feature("has_compensation", 1.0, "increases_risk")
    assert pos_inc["label"] != "Salary disclosed"
    assert pos_inc["label"] == "Pay range note"
    neg_desc = describe_feature("has_compensation", 0.0, "increases_risk")
    assert neg_desc["label"] == "No salary disclosed"

    bad_head = {
        "intercept": 0.0,
        "weights": {"has_compensation": 0.5, "free_email_domain": 1.0},
        "platt_a": 1.0,
        "platt_b": 0.0,
    }
    prob, attrs = _evaluate_head(
        "scam",
        bad_head,
        {"has_compensation": 1.0, "free_email_domain": 1.0},
        {},
    )
    assert prob == pytest.approx(sigmoid(1.5))  # probability unchanged
    assert all(a["feature"] != "has_compensation" for a in attrs)


def test_ghost_job_scorer_fallback_and_mocked_onnx(tmp_path: Path) -> None:
    # Metadata-only fallback when ONNX files are absent.
    meta_only = GhostJobScorer(models_dir=tmp_path)
    assert meta_only.backend == "metadata-only"
    assert meta_only.model_mode == "heuristic_fallback"
    assert meta_only.notice is not None
    out_fb = meta_only.score(
        {"title": "Eng", "company": "Co", "description": "Valid role", "daysOpen": 5}
    )
    assert out_fb["modelMode"] == "heuristic_fallback"
    assert out_fb["backend"] == "metadata-only"
    assert out_fb["latencyMs"] >= 0.0
    assert out_fb["textLogits"] == {"scam": 0.0, "ghost": 0.0}

    # Mocked ONNX session with token_type_ids and long token sequence requiring truncation.
    tok = _FakeTokenizer([101, *range(10, 700), 102])
    sess = _FakeOnnxSession(
        [[1.75, -0.5]],
        input_names=["input_ids", "attention_mask", "token_type_ids"],
    )
    onnx_scorer = GhostJobScorer(models_dir=SPACE_DIR / "models", session=sess, tokenizer=tok)
    assert onnx_scorer.backend == "onnxruntime-cpu"
    assert onnx_scorer.model_mode == "onnx"
    assert onnx_scorer.is_placeholder_model is False
    assert onnx_scorer.notice is None

    out_onnx = onnx_scorer.score(
        {"title": "Staff Eng", "company": "Acme", "description": "Real posting", "daysOpen": 4}
    )
    assert out_onnx["modelMode"] == "onnx"
    assert out_onnx["backend"] == "onnxruntime-cpu"
    assert out_onnx["latencyMs"] >= 0.0
    assert out_onnx["textLogits"]["scam"] == pytest.approx(1.75)
    assert out_onnx["textLogits"]["ghost"] == pytest.approx(-0.5)
    assert sess.get_inputs_calls == 1  # cached in __init__
    # Unknown daysOpen defaults to active_spec's days_open_log mean (exact z-score 0.0).
    spec_days_mean = float(onnx_scorer.spec["feature_stats"]["days_open_log"]["mean"])
    out_unknown_age = onnx_scorer.score(
        {"title": "Eng", "company": "Co", "description": "Valid", "daysOpen": None}
    )
    assert out_unknown_age["features"]["days_open_log"] == pytest.approx(spec_days_mean)
    assert standardize(
        "days_open_log",
        out_unknown_age["features"]["days_open_log"],
        onnx_scorer.spec["feature_stats"],
    ) == pytest.approx(0.0, abs=1e-12)
    # Heuristic fallback defaults unknown daysOpen to DEFAULT_META_MODEL mean (2.5).
    out_fb_unknown = meta_only.score(
        {"title": "Eng", "company": "Co", "description": "Valid", "daysOpen": None}
    )
    assert out_fb_unknown["features"]["days_open_log"] == pytest.approx(
        DEFAULT_META_MODEL["feature_stats"]["days_open_log"]["mean"]
    )
    assert sess.last_feeds is not None
    assert sess.last_feeds["input_ids"].shape == (1, 512)
    assert sess.last_feeds["attention_mask"].shape == (1, 512)
    assert "token_type_ids" in sess.last_feeds
    assert sess.last_feeds["input_ids"][0, 0] == 101
    assert sess.last_feeds["input_ids"][0, -1] == 102

    # Live ATS postedAt populates days_open_log when job.daysOpen is None.
    posted_10d = "2026-12-20T00:00:00Z"
    expected_days = parse_iso_days_open(posted_10d)
    assert expected_days is not None
    ats_feats = extract_features(
        {"title": "Eng", "company": "Co", "description": "Valid", "daysOpen": None},
        ats={"status": "active", "postedAt": posted_10d},
    )
    assert ats_feats["days_open_log"] == pytest.approx(math.log1p(expected_days), abs=1e-6)
    out_ats_days = onnx_scorer.score(
        {"title": "Eng", "company": "Co", "description": "Valid", "daysOpen": None},
        ats={"status": "active", "postedAt": posted_10d},
    )
    assert out_ats_days["features"]["days_open_log"] == pytest.approx(
        math.log1p(expected_days), abs=1e-6
    )

    # Without token_type_ids input & shape (2,) output.
    sess_no_tti = _FakeOnnxSession([0.2, 2.1], input_names=["input_ids", "attention_mask"])
    scorer_no_tti = GhostJobScorer(
        models_dir=SPACE_DIR / "models",
        session=sess_no_tti,
        tokenizer=tok,
    )
    out_2 = scorer_no_tti.score({"title": "Eng", "company": "Co", "description": "Desc"})
    assert sess_no_tti.get_inputs_calls == 1
    assert sess_no_tti.last_feeds is not None
    assert "token_type_ids" not in sess_no_tti.last_feeds
    assert out_2["textLogits"]["scam"] == pytest.approx(0.2)
    assert out_2["textLogits"]["ghost"] == pytest.approx(2.1)

    # Runtime inference error degrades gracefully AND uses DEFAULT_META_MODEL.
    sess_err = _FakeOnnxSession([0.0, 0.0], raise_on_run=True)
    scorer_err = GhostJobScorer(models_dir=SPACE_DIR / "models", session=sess_err, tokenizer=tok)
    job_fb = {"title": "Eng", "company": "Co", "description": "Desc", "daysOpen": 30}
    out_err = scorer_err.score(job_fb)
    expected_fb = score_with_meta_model(
        DEFAULT_META_MODEL,
        extract_features(job_fb),
        {"scam": 0.0, "ghost": 0.0},
        context={"modelMode": "heuristic_fallback", "descriptionLength": 4, "daysOpen": 30.0},
    )
    assert out_err["modelMode"] == "heuristic_fallback"
    assert out_err["backend"] == "metadata-only"
    assert out_err["ghostScore"] == pytest.approx(expected_fb["ghostScore"])
    assert out_err["scamScore"] == pytest.approx(expected_fb["scamScore"])
    assert "boom" in (out_err["notice"] or "")

    # Missing meta_model.json still triggers DEFAULT_META_MODEL placeholder notice.
    placeholder_scorer = GhostJobScorer(models_dir=tmp_path, session=sess, tokenizer=tok)
    assert placeholder_scorer.is_placeholder_model is True
    assert placeholder_scorer.notice is not None


def test_real_staged_onnx_model_loads_cleanly() -> None:
    scorer = GhostJobScorer(models_dir=SPACE_DIR / "models")
    assert scorer.is_placeholder_model is False
    assert scorer.model_mode == "onnx"
    assert scorer.backend == "onnxruntime-cpu"
    assert scorer.notice is None

    for ex in EXAMPLES:
        out = scorer.score(
            {
                "title": ex["title"],
                "company": ex["company"],
                "location": ex["location"],
                "description": ex["description"],
                "daysOpen": ex["days_open"],
                "reposted": ex["reposted"],
                "hasCompensation": ex["has_compensation"],
                "hasCompanyLogo": ex["has_company_logo"],
            }
        )
        assert out["modelMode"] == "onnx"
        assert out["backend"] == "onnxruntime-cpu"
        assert out["isPlaceholder"] is False
        for key in ("ghostScore", "scamScore", "overallScore"):
            val = float(out[key])
            assert math.isfinite(val)
            assert 0.0 <= val <= 1.0
        assert math.isfinite(float(out["textLogits"]["scam"]))
        assert math.isfinite(float(out["textLogits"]["ghost"]))


@pytest.mark.parametrize(
    ("url", "expected_platform", "expected_board", "expected_job"),
    [
        ("https://boards.greenhouse.io/stripe/jobs/12345", "greenhouse", "stripe", "12345"),
        (
            "https://job-boards.greenhouse.io/databricks/jobs/98765",
            "greenhouse",
            "databricks",
            "98765",
        ),
        ("https://boards.greenhouse.io/embed?gh_jid=42", "greenhouse", "embed", "42"),
        (
            "https://boards.greenhouse.io/embed/job_app?for=stripe&token=12345",
            "greenhouse",
            "stripe",
            "12345",
        ),
        (
            "https://jobs.lever.co/acme/11111111-2222-3333-4444-555555555555",
            "lever",
            "acme",
            "11111111-2222-3333-4444-555555555555",
        ),
        (
            "https://jobs.lever.co/acme/11111111-2222-3333-4444-555555555555/apply",
            "lever",
            "acme",
            "11111111-2222-3333-4444-555555555555",
        ),
        (
            "https://jobs.ashbyhq.com/openai/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            "ashby",
            "openai",
            "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        ),
        (
            "https://jobs.ashbyhq.com/openai/aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee/application",
            "ashby",
            "openai",
            "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        ),
    ],
)
def test_parse_ats_url_variants(
    url: str, expected_platform: str, expected_board: str, expected_job: str
) -> None:
    target = parse_ats_url(url)
    assert target is not None
    assert target.platform == expected_platform
    assert target.board_token == expected_board
    assert target.job_id == expected_job


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not-a-url",
        "https://www.linkedin.com/jobs/view/12345",
        "https://boards.greenhouse.io/stripe",
        "https://jobs.lever.co/only-board",
        "https://jobs.lever.co/acme/jobs",
        "https://jobs.lever.co/acme/apply",
        "https://jobs.ashbyhq.com/only-org",
        "https://jobs.ashbyhq.com/openai/teams",
        "https://jobs.ashbyhq.com/openai/jobs",
        "ftp://boards.greenhouse.io/stripe/jobs/123",
    ],
)
def test_parse_ats_url_invalid(bad_url: str) -> None:
    assert parse_ats_url(bad_url) is None


def test_fetch_ats_posting_mocked_responses() -> None:
    fixed_now = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
    lever_uuid = "11111111-2222-3333-4444-555555555555"
    ashby_uuid_1 = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeee1"
    ashby_uuid_2 = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeee2"

    # Greenhouse 200 with min_cents / max_cents / currency_type.
    def gh_ok(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "title": "ML Engineer",
                "company_name": "Stripe",
                "location": {"name": "Remote - US"},
                "content": "<p>Build calibrated models.</p>",
                "first_published": "2026-12-19T12:00:00Z",
                "pay_input_ranges": [
                    {
                        "currency_type": "USD",
                        "min_cents": 18000000,
                        "max_cents": 22000000,
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(gh_ok)) as client:
        res = fetch_ats_posting(
            "https://boards.greenhouse.io/stripe/jobs/123", client=client, now=fixed_now
        )
    assert res.status == "active"
    assert res.platform == "greenhouse"
    assert res.job is not None
    assert res.job["title"] == "ML Engineer"
    assert res.job["description"] == "Build calibrated models."
    assert res.job["days_open"] == pytest.approx(10.0, abs=0.1)
    assert res.job["has_compensation"] is True
    assert res.job["compensation_text"] == "USD 180,000 - 220,000"
    assert res.job["remote_flag"] is True

    # Greenhouse fallback min/max/currency format.
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "title": "Data Eng",
                    "content": "<p>SQL pipelines</p>",
                    "pay_input_ranges": [{"currency": "EUR", "min": 80000, "max": 95000}],
                },
            )
        )
    ) as client:
        res_fb_pay = fetch_ats_posting(
            "https://boards.greenhouse.io/stripe/jobs/124", client=client, now=fixed_now
        )
    assert res_fb_pay.job is not None
    assert res_fb_pay.job["compensation_text"] == "EUR 80,000 - 95,000"

    # Greenhouse 404.
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(404))) as client:
        res_404 = fetch_ats_posting(
            "https://boards.greenhouse.io/stripe/jobs/999", client=client, now=fixed_now
        )
    assert res_404.status == "missing"
    assert res_404.http_status == 404

    # Lever 200 assembling descriptionPlain + lists + additional.
    created_ms = int(datetime(2026, 12, 24, 12, 0, tzinfo=UTC).timestamp() * 1000)
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "text": "Platform Engineer",
                    "categories": {"location": "NYC"},
                    "descriptionPlain": "Kubernetes and Go",
                    "lists": [
                        {
                            "text": "Requirements",
                            "content": "<ul><li>5 years Go</li><li>Distributed systems</li></ul>",
                        }
                    ],
                    "additional": "<p>Benefits included</p>",
                    "createdAt": created_ms,
                    "salaryRange": {
                        "currency": "USD",
                        "min": 160000,
                        "max": 190000,
                        "interval": "per-year",
                    },
                },
            )
        )
    ) as client:
        res_lev = fetch_ats_posting(
            f"https://jobs.lever.co/acme/{lever_uuid}", client=client, now=fixed_now
        )
    assert res_lev.status == "active"
    assert res_lev.job is not None
    assert "Kubernetes and Go" in res_lev.job["description"]
    assert "Requirements" in res_lev.job["description"]
    assert "5 years Go" in res_lev.job["description"]
    assert "Benefits included" in res_lev.job["description"]
    assert res_lev.job["days_open"] == pytest.approx(5.0, abs=0.1)
    assert res_lev.job["has_compensation"] is True

    # Lever 429.
    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(429))) as client:
        res_429 = fetch_ats_posting(
            f"https://jobs.lever.co/acme/{lever_uuid}", client=client, now=fixed_now
        )
    assert res_429.status == "error"
    assert res_429.http_status == 429

    # Ashby found & missing.
    ashby_payload = {
        "jobs": [
            {
                "id": ashby_uuid_1,
                "title": "Research Scientist",
                "location": "San Francisco",
                "descriptionHtml": "<p>Distillation work.</p>",
                "publishedAt": "2026-12-27T12:00:00Z",
                "compensation": {"compensationTierSummary": "$200K - $260K"},
            }
        ]
    }
    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=ashby_payload))
    ) as client:
        found = fetch_ats_posting(
            f"https://jobs.ashbyhq.com/openai/{ashby_uuid_1}", client=client, now=fixed_now
        )
        missing = fetch_ats_posting(
            f"https://jobs.ashbyhq.com/openai/{ashby_uuid_2}", client=client, now=fixed_now
        )
    assert found.status == "active"
    assert found.job is not None
    assert found.job["compensation_text"] == "$200K - $260K"
    assert found.job["days_open"] == pytest.approx(2.0, abs=0.1)
    assert missing.status == "missing"

    # Oversized (> 15 MB) response rejected cleanly.
    class _HugeStream(httpx.SyncByteStream):
        def __iter__(self):
            chunk = b"x" * (1024 * 1024)
            for _ in range((MAX_RESPONSE_BYTES // (1024 * 1024)) + 1):
                yield chunk

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=_HugeStream()))
    ) as client:
        res_big = fetch_ats_posting(
            "https://boards.greenhouse.io/stripe/jobs/1", client=client, now=fixed_now
        )
    assert res_big.status == "error"
    assert "maximum allowed size" in res_big.message.lower()

    # Timeout & bad JSON & 500 error.
    def raise_timeout(_r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    with httpx.Client(transport=httpx.MockTransport(raise_timeout)) as client:
        res_to = fetch_ats_posting(
            "https://boards.greenhouse.io/stripe/jobs/1", client=client, now=fixed_now
        )
    assert res_to.status == "error"
    assert "timed out" in res_to.message.lower()

    with httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="not-json"))
    ) as client:
        res_bad = fetch_ats_posting(
            "https://boards.greenhouse.io/stripe/jobs/1", client=client, now=fixed_now
        )
    assert res_bad.status == "error"
    assert "json" in res_bad.message.lower()

    with httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(503))) as client:
        res_503 = fetch_ats_posting(
            "https://boards.greenhouse.io/stripe/jobs/1", client=client, now=fixed_now
        )
    assert res_503.status == "error"
    assert res_503.http_status == 503


def test_benchmarks_uses_real_baseline_and_handles_missing_dir(tmp_path: Path) -> None:
    summary = load_benchmark_summary()
    baseline = json.loads((REPO_ROOT / "eval/reports/baseline.json").read_text(encoding="utf-8"))
    teacher = json.loads((REPO_ROOT / "eval/reports/teacher.json").read_text(encoding="utf-8"))
    distill = json.loads((REPO_ROOT / "eval/reports/distillation.json").read_text(encoding="utf-8"))
    emscad_pr_auc = f"{baseline['tasks']['emscad']['metrics_test_calibrated']['pr_auc']:.4f}"
    ats_ece = f"{baseline['tasks']['ats']['metrics_test_calibrated']['ece']:.4f}"
    teacher_pr_auc = f"{teacher['metrics_test']['emscad']['temp_scaled_thr_05']['pr_auc']:.4f}"
    student_emscad_m = distill["student_kd_text_only"]["metrics_test"]["emscad"][
        "temp_scaled_thr_05"
    ]
    student_pr_auc = f"{student_emscad_m['pr_auc']:.4f}"

    rows_by_key = {(r["Model"], r["Task"]): r for r in summary["rows"]}
    emscad_row = rows_by_key[("TF-IDF + LightGBM Baseline", "EMSCAD Scam (Task A)")]
    ats_row = rows_by_key[("TF-IDF + LightGBM Baseline", "ATS Ghost Proxy (Task B)")]
    teacher_row = rows_by_key[(f"Teacher ({teacher['model_name']})", "EMSCAD Scam (Task A)")]
    student_row = rows_by_key[("Distilled Student (FP32, text)", "EMSCAD Scam (Task A)")]
    onnx_row = rows_by_key[("Distilled Student (INT8 ONNX, text)", "EMSCAD Scam (Task A)")]

    assert emscad_row["PR-AUC"] == emscad_pr_auc
    assert ats_row["ECE"] == ats_ece
    assert teacher_row["Status"] == "Verified"
    assert teacher_row["PR-AUC"] == teacher_pr_auc
    assert student_row["Status"] == "Verified"
    assert student_row["PR-AUC"] == student_pr_auc

    onnx_report_path = REPO_ROOT / "eval/reports/onnx_benchmarks.json"
    if onnx_report_path.is_file():
        onnx_data = json.loads(onnx_report_path.read_text(encoding="utf-8"))
        onnx_emscad_m = onnx_data["metrics"]["onnx_int8"]["emscad_text_temp_scaled"]["thr_05"]
        expected_onnx_pr = f"{onnx_emscad_m['pr_auc']:.4f}"
        assert onnx_row["Status"] == "Verified"
        assert onnx_row["PR-AUC"] == expected_onnx_pr
        assert "Pending Phase 4" not in summary["markdown"]
    else:
        assert onnx_row["Status"] == "Pending Phase 4"

    # Missing directory fallback + corrupt JSON resilience.
    empty_summary = load_benchmark_summary(tmp_path / "does_not_exist")
    assert empty_summary["reports_dir"] is None
    assert all(r["Status"].startswith("Pending") for r in empty_summary["rows"])

    corrupt_dir = tmp_path / "corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "baseline.json").write_text("{bad json", encoding="utf-8")
    corrupt_summary = load_benchmark_summary(corrupt_dir)
    assert corrupt_summary["rows"][0]["Status"] == "Pending Phase 0"


def test_app_analyze_posting_examples_and_url_mode(tmp_path: Path) -> None:
    scorer = GhostJobScorer(models_dir=tmp_path)

    # Empty input returns friendly error banner.
    badge, ghost_md, scam_md, reasons, _ats, _tel = analyze_posting(
        "", "", "", "", "", None, scorer=scorer
    )
    assert "Input Needed" in badge
    assert reasons == []
    assert "—" in ghost_md
    assert "—" in scam_md

    # All 3 examples execute cleanly and preserve expected risk ordering.
    results = []
    for ex in EXAMPLES:
        out = analyze_posting(
            ex["url"],
            ex["title"],
            ex["company"],
            ex["location"],
            ex["description"],
            ex["days_open"],
            ex["reposted"],
            ex["has_compensation"],
            ex["has_company_logo"],
            scorer=scorer,
        )
        results.append(out)
        assert len(out[3]) <= 3

    fresh_ghost = float(results[0][1].split(":")[1].split("%")[0].strip())
    stale_ghost = float(results[1][1].split(":")[1].split("%")[0].strip())
    fresh_scam = float(results[0][2].split(":")[1].split("%")[0].strip())
    scam_scam = float(results[2][2].split(":")[1].split("%")[0].strip())
    assert stale_ghost > fresh_ghost
    assert scam_scam > fresh_scam

    # URL-mode mocked ATS fetch fills fields and overrides days_open/compensation.
    def fake_fetch(_url: str) -> FetchedPosting:
        return FetchedPosting(
            status="active",
            platform="greenhouse",
            endpoint_url="https://boards-api.greenhouse.io/v1/boards/acme/jobs/1",
            job={
                "title": "Fetched Backend Engineer",
                "company": "Acme",
                "location": "Remote",
                "description": "Concrete Go & Postgres services role with clear 90-day scope.",
                "posted_at": "2026-12-26T00:00:00Z",
                "days_open": 3.0,
                "has_compensation": True,
                "compensation_text": "$170k - $200k",
                "remote_flag": True,
            },
            ats_verification={
                "status": "active",
                "platform": "greenhouse",
                "hasCompensation": True,
                "checkedAt": 1,
                "message": "Verified active on Greenhouse public board API.",
            },
            http_status=200,
            message="Verified active on Greenhouse public board API.",
        )

    url_out = analyze_posting(
        "https://boards.greenhouse.io/acme/jobs/1",
        "",
        "",
        "",
        "",
        None,
        scorer=scorer,
        fetch_fn=fake_fetch,
    )
    assert "Overall Peak Risk:" in url_out[0]
    assert "ACTIVE" in url_out[4]
    assert "metadata-only" in url_out[5]


def test_build_app_if_gradio_installed() -> None:
    pytest.importorskip("gradio")
    from space.app import build_app

    app = build_app()
    assert app is not None


def test_space_modules_importable_as_direct_script() -> None:
    # Simulate running `python space/app.py` where space/ is on sys.path.
    monkey_path = str(SPACE_DIR)
    sys.path.insert(0, monkey_path)
    try:
        import app as direct_app  # type: ignore[import-not-found]

        assert len(direct_app.EXAMPLES) == 3
    finally:
        sys.path.remove(monkey_path)
        sys.modules.pop("app", None)
