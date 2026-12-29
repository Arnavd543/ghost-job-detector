"""ML reliability invariants: splits, determinism, calibration, and monotonicity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from eval.metrics import apply_platt_scaler, evaluate_binary_predictions, fit_platt_scaler
from training.baseline import (
    ATS_NUMERIC_FEATURES,
    LEAKY_ATS_COLUMNS,
    derive_ats_ghost_proxy,
    train_tfidf_lgbm_baseline,
)
from training.splits import (
    assert_split_invariants,
    company_time_split,
    company_time_split_with_report,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EMSCAD_PARQUET = REPO_ROOT / "data" / "processed" / "emscad.parquet"
ATS_PARQUET = REPO_ROOT / "data" / "processed" / "ats_postings.parquet"

pytestmark = pytest.mark.ml_invariant


def _make_chronological_df(include_cross_boundary: bool = True) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    base = pd.Timestamp("2026-01-01T00:00:00Z")
    # 12 distinct companies spread across 60 days so train/cal/test are well-populated.
    for i in range(12):
        company = f"Company_{i:02d}"
        for j in range(5):
            ts = base + pd.Timedelta(days=i * 5 + j)
            rows.append(
                {
                    "company": company,
                    "posted_at": ts,
                    "title": f"Software Engineer {i}",
                    "description_text": f"Build distributed systems for {company} item {j}.",
                    "label": int((i + j) % 2),
                }
            )
    if include_cross_boundary:
        # Company_01 mostly in train (early), one row pushed late into test window.
        rows.append(
            {
                "company": "Company_01",
                "posted_at": base + pd.Timedelta(days=59),
                "title": "Software Engineer Cross",
                "description_text": "Cross-boundary posting that must be dropped.",
                "label": 1,
            }
        )
    return pd.DataFrame(rows)


def _make_synthetic_ml_df(n_companies: int = 30, per_company: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []
    for c in range(n_companies):
        company = f"Corp_{c:02d}"
        for j in range(per_company):
            is_pos = int(rng.random() < 0.45)
            title = "URGENT Easy Money Role!!" if is_pos else "Senior Backend Python Engineer"
            desc = (
                "No experience needed earn fast cash wire transfer today."
                if is_pos
                else "Design scalable APIs, write unit tests, maintain PostgreSQL schemas."
            )
            rows.append(
                {
                    "company": company,
                    "posted_at": pd.Timestamp("2026-01-01T00:00:00Z")
                    + pd.Timedelta(days=c * per_company + j),
                    "title": title,
                    "description_text": desc,
                    "description_len": len(desc),
                    "has_compensation": bool(not is_pos),
                    "remote": bool(is_pos),
                    "boilerplate_ratio": 0.6 if is_pos else 0.1,
                    "title_vagueness": 0.9 if is_pos else 0.1,
                    "target": is_pos,
                }
            )
    return pd.DataFrame(rows)


def test_company_time_split_zero_overlap_and_strict_chronology() -> None:
    df = _make_chronological_df(include_cross_boundary=True)
    train_df, cal_df, test_df, report = company_time_split_with_report(
        df, company_col="company", time_col="posted_at", seed=42
    )
    assert_split_invariants(
        train_df, cal_df, test_df, company_col="company", time_col="posted_at", strict_time=True
    )
    assert report.is_chronological is True
    assert report.dropped_cross_boundary >= 1
    assert report.n_train + report.n_cal + report.n_test + report.dropped_cross_boundary == len(df)


def test_company_time_split_no_timestamp_mode_and_rejection() -> None:
    df = _make_chronological_df(include_cross_boundary=False)
    df["posted_at"] = pd.NaT

    with pytest.raises(ValueError, match="No usable timestamps"):
        company_time_split_with_report(
            df,
            company_col="company",
            time_col="posted_at",
            fallback_time_col=None,
            allow_no_timestamp=False,
        )

    train_df, cal_df, test_df, report = company_time_split_with_report(
        df,
        company_col="company",
        time_col="posted_at",
        fallback_time_col=None,
        allow_no_timestamp=True,
        seed=42,
    )
    assert_split_invariants(train_df, cal_df, test_df, company_col="company", time_col=None)
    assert report.is_chronological is False
    assert report.n_train + report.n_cal + report.n_test == len(df)


def test_company_time_split_rejects_invalid_fractions() -> None:
    df = _make_chronological_df(include_cross_boundary=False)
    with pytest.raises(ValueError, match="Fractions must sum to 1.0"):
        company_time_split_with_report(df, train_frac=0.6, cal_frac=0.2, test_frac=0.1)
    with pytest.raises(ValueError, match="cal_frac must be > 0"):
        company_time_split_with_report(df, train_frac=0.8, cal_frac=0.0, test_frac=0.2)


def test_assert_split_invariants_detects_overlap_and_reversal() -> None:
    df = _make_chronological_df(include_cross_boundary=False)
    train_df, cal_df, test_df = company_time_split(df, company_col="company", time_col="posted_at")

    # Inject company overlap between train and test.
    bad_test = test_df.copy()
    bad_test.iloc[0, bad_test.columns.get_loc("company")] = train_df.iloc[0]["company"]
    with pytest.raises(AssertionError, match="Company leakage"):
        assert_split_invariants(train_df, cal_df, bad_test, time_col="posted_at")

    # Inject timestamp reversal between train and cal.
    bad_cal = cal_df.copy()
    bad_cal.iloc[0, bad_cal.columns.get_loc("posted_at")] = train_df["posted_at"].min()
    with pytest.raises(AssertionError, match="Chronology violated"):
        assert_split_invariants(train_df, bad_cal, test_df, time_col="posted_at", strict_time=True)


def test_deterministic_seeding_for_split_and_baseline() -> None:
    df = _make_synthetic_ml_df()
    s1 = company_time_split(df, company_col="company", time_col="posted_at", seed=42)
    s2 = company_time_split(df, company_col="company", time_col="posted_at", seed=42)
    for part1, part2 in zip(s1, s2, strict=True):
        assert part1.index.tolist() == part2.index.tolist()

    feats = [
        "description_len",
        "has_compensation",
        "remote",
        "boilerplate_ratio",
        "title_vagueness",
    ]
    r1 = train_tfidf_lgbm_baseline(
        *s1, target_col="target", numeric_features=feats, task_name="det-test", seed=42, min_df=1
    )
    r2 = train_tfidf_lgbm_baseline(
        *s2, target_col="target", numeric_features=feats, task_name="det-test", seed=42, min_df=1
    )
    assert r1["metrics_test_uncalibrated"] == r2["metrics_test_uncalibrated"]
    assert r1["metrics_test_calibrated"] == r2["metrics_test_calibrated"]
    assert r1["calibrator"] == r2["calibrator"]


def test_platt_scaler_preserves_auc_prob_and_logit() -> None:
    rng = np.random.default_rng(7)
    y_cal = rng.integers(0, 2, size=200)
    raw_logits_cal = y_cal * 2.5 - 1.2 + rng.normal(0, 0.8, size=200)
    raw_probs_cal = 1.0 / (1.0 + np.exp(-raw_logits_cal))

    y_test = rng.integers(0, 2, size=200)
    raw_logits_test = y_test * 2.5 - 1.2 + rng.normal(0, 0.8, size=200)
    raw_probs_test = 1.0 / (1.0 + np.exp(-raw_logits_test))

    cal_prob = fit_platt_scaler(raw_probs_cal, y_cal, is_probability=True)
    assert float(cal_prob.coef_[0][0]) > 0.0
    out_prob = apply_platt_scaler(cal_prob, raw_probs_test, is_probability=True)
    assert roc_auc_score(y_test, out_prob) == pytest.approx(
        roc_auc_score(y_test, raw_probs_test), abs=1e-9
    )
    assert average_precision_score(y_test, out_prob) == pytest.approx(
        average_precision_score(y_test, raw_probs_test), abs=1e-9
    )

    cal_logit = fit_platt_scaler(raw_logits_cal, y_cal, is_probability=False)
    assert float(cal_logit.coef_[0][0]) > 0.0
    out_logit = apply_platt_scaler(cal_logit, raw_logits_test, is_probability=False)
    assert roc_auc_score(y_test, out_logit) == pytest.approx(
        roc_auc_score(y_test, raw_logits_test), abs=1e-9
    )
    assert average_precision_score(y_test, out_logit) == pytest.approx(
        average_precision_score(y_test, raw_logits_test), abs=1e-9
    )


def test_evaluate_binary_predictions_single_class_returns_none_aucs() -> None:
    metrics = evaluate_binary_predictions(np.zeros(10, dtype=int), np.full(10, 0.2))
    assert metrics["pr_auc"] is None
    assert metrics["roc_auc"] is None
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0


def test_derive_ats_ghost_proxy_monotonic_sanity() -> None:
    df = pd.DataFrame({"days_open": [3.0, 30.0, 59.9, 60.0, 89.9, 90.0, 180.0]})
    labels_90, _ = derive_ats_ghost_proxy(df, days_open_threshold=90)
    assert int(labels_90.iloc[0]) == 0  # 3 days
    assert int(labels_90.iloc[-1]) == 1  # 180 days
    assert list(labels_90.astype(int)) == [0, 0, 0, 0, 0, 1, 1]

    labels_60, _ = derive_ats_ghost_proxy(df, days_open_threshold=60)
    assert int(labels_60.iloc[0]) == 0
    assert int(labels_60.iloc[-1]) == 1
    assert list(labels_60.astype(int)) == [0, 0, 0, 1, 1, 1, 1]


def test_ats_numeric_features_disjoint_from_leaky_columns() -> None:
    overlap = set(ATS_NUMERIC_FEATURES) & set(LEAKY_ATS_COLUMNS)
    assert overlap == set(), f"Leaky columns found in ATS_NUMERIC_FEATURES: {sorted(overlap)}"
    for required_leak in (
        "days_open",
        "first_seen",
        "last_seen",
        "posted_at",
        "updated_at",
        "repost_count",
        "content_hash",
    ):
        assert required_leak in LEAKY_ATS_COLUMNS


@pytest.mark.skipif(not EMSCAD_PARQUET.exists(), reason="EMSCAD parquet not generated")
def test_real_emscad_split_invariants() -> None:
    df = pd.read_parquet(EMSCAD_PARQUET)
    train_df, cal_df, test_df, report = company_time_split_with_report(
        df,
        company_col="company",
        time_col="posted_at",
        fallback_time_col=None,
        allow_no_timestamp=True,
        seed=42,
    )
    assert_split_invariants(train_df, cal_df, test_df, company_col="company", time_col=None)
    assert report.n_companies_train > 0
    assert report.n_companies_cal > 0
    assert report.n_companies_test > 0


@pytest.mark.skipif(not ATS_PARQUET.exists(), reason="ATS parquet not generated")
def test_real_ats_split_invariants() -> None:
    df = pd.read_parquet(ATS_PARQUET)
    train_df, cal_df, test_df, report = company_time_split_with_report(
        df,
        company_col="company",
        time_col="posted_at",
        fallback_time_col="fetched_at",
        allow_no_timestamp=True,
        seed=42,
    )
    if report.is_chronological and report.time_col_used is not None:
        assert_split_invariants(
            train_df,
            cal_df,
            test_df,
            company_col="company",
            time_col=report.time_col_used,
            strict_time=True,
        )
    else:
        assert_split_invariants(train_df, cal_df, test_df, company_col="company", time_col=None)
