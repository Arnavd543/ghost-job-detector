"""Phase 0 TF-IDF + LightGBM baseline with held-out Platt calibration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from eval.metrics import (
    apply_platt_scaler,
    evaluate_binary_predictions,
    fit_platt_scaler,
    plot_reliability_diagram,
    save_json_report,
)
from pipeline.text_utils import head_tail_truncate
from training.splits import SplitReport, company_time_split_with_report

DEFAULT_EMSCAD_PATH = Path("data/processed/emscad.parquet")
DEFAULT_ATS_PATH = Path("data/processed/ats_postings.parquet")
DEFAULT_OUTPUT_PATH = Path("eval/reports/baseline.json")
DEFAULT_EMSCAD_PLOT_PATH = Path("eval/reports/baseline_emscad_reliability.png")
DEFAULT_ATS_PLOT_PATH = Path("eval/reports/baseline_ats_reliability.png")

EMSCAD_NUMERIC_FEATURES: tuple[str, ...] = (
    "description_len",
    "has_compensation",
    "remote",
    "boilerplate_ratio",
    "title_vagueness",
    "has_company_logo",
    "has_questions",
    "has_company_profile",
)

ATS_NUMERIC_FEATURES: tuple[str, ...] = (
    "description_len",
    "has_compensation",
    "remote",
    "boilerplate_ratio",
    "title_vagueness",
)

# Forbidden in ATS proxy modeling so lifecycle/label inputs can never leak into features.
LEAKY_ATS_COLUMNS: frozenset[str] = frozenset(
    {
        "days_open",
        "first_seen",
        "last_seen",
        "posted_at",
        "updated_at",
        "fetched_at",
        "closed_at",
        "repost_count",
        "is_active",
        "is_ghost",
        "label_ghost",
        "label_ghost_proxy",
        "content_hash",
    }
)


def _extract_feature_value(row_top: Any, row_meta: Any, key: str) -> float:
    val = row_top
    if val is None and isinstance(row_meta, dict):
        val = row_meta.get(key)
    if val is None:
        return 0.0
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    return num if np.isfinite(num) else 0.0


def _build_numeric_matrix(
    df: pd.DataFrame,
    feature_names: list[str] | tuple[str, ...],
) -> np.ndarray:
    """Extract numeric/boolean features from top-level columns or ``metadata`` dicts."""
    if not feature_names:
        return np.zeros((len(df), 0), dtype=np.float32)

    has_meta = "metadata" in df.columns
    meta_col = df["metadata"].tolist() if has_meta else [None] * len(df)
    top_cols: dict[str, list[Any]] = {
        name: df[name].tolist() if name in df.columns else [None] * len(df)
        for name in feature_names
    }

    missing: list[str] = []
    for name in feature_names:
        if name in df.columns:
            continue
        if has_meta and any(isinstance(m, dict) and name in m for m in meta_col):
            continue
        missing.append(name)
    if missing:
        raise ValueError(f"Missing requested numeric features: {missing}")

    matrix = np.zeros((len(df), len(feature_names)), dtype=np.float32)
    for col_idx, name in enumerate(feature_names):
        top_vals = top_cols[name]
        for row_idx in range(len(df)):
            matrix[row_idx, col_idx] = _extract_feature_value(
                top_vals[row_idx], meta_col[row_idx], name
            )
    return matrix


def _build_text_series(
    df: pd.DataFrame,
    *,
    head_words: int = 256,
    tail_words: int = 256,
) -> list[str]:
    if "title" not in df.columns or "description_text" not in df.columns:
        raise ValueError("DataFrame must contain 'title' and 'description_text' columns")
    titles = df["title"].fillna("").astype(str).tolist()
    descs = df["description_text"].fillna("").astype(str).tolist()
    return [
        f"{title}\n{head_tail_truncate(desc, head_words=head_words, tail_words=tail_words)}"
        for title, desc in zip(titles, descs, strict=True)
    ]


def _extract_binary_target(df: pd.DataFrame, target_col: str) -> np.ndarray:
    if target_col not in df.columns:
        raise ValueError(f"Missing target column {target_col!r}")
    series = pd.to_numeric(df[target_col], errors="coerce")
    if series.isna().any():
        raise ValueError(f"Target column {target_col!r} contains null or non-numeric values")
    arr = series.to_numpy(dtype=np.int64)
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"Target column {target_col!r} must be strictly binary (0/1)")
    return arr


def train_tfidf_lgbm_baseline(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    target_col: str,
    numeric_features: list[str] | tuple[str, ...],
    task_name: str,
    split_report: SplitReport | None = None,
    split_mode: str = "company_grouped_chronological",
    reliability_plot_path: Path | str | None = None,
    max_features: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    seed: int = 42,
    head_words: int = 256,
    tail_words: int = 256,
    threshold: float = 0.5,
    extra_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit TF-IDF + LightGBM on train, Platt-calibrate on cal, evaluate on test."""
    for name, part in (("train_df", train_df), ("cal_df", cal_df), ("test_df", test_df)):
        if part.empty:
            raise ValueError(f"{name} cannot be empty")

    y_train = _extract_binary_target(train_df, target_col)
    y_cal = _extract_binary_target(cal_df, target_col)
    y_test = _extract_binary_target(test_df, target_col)

    for name, y in (("train", y_train), ("cal", y_cal)):
        if np.unique(y).size < 2:
            raise ValueError(f"{name} target {target_col!r} must contain both classes 0 and 1")

    train_texts = _build_text_series(train_df, head_words=head_words, tail_words=tail_words)
    cal_texts = _build_text_series(cal_df, head_words=head_words, tail_words=tail_words)
    test_texts = _build_text_series(test_df, head_words=head_words, tail_words=tail_words)

    # Fit vectorizer strictly on train split to avoid vocabulary/IDF leakage.
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=True,
        min_df=min_df,
    )
    X_train_text = vectorizer.fit_transform(train_texts)
    X_cal_text = vectorizer.transform(cal_texts)
    X_test_text = vectorizer.transform(test_texts)

    feat_list = list(numeric_features)
    X_train_num = csr_matrix(_build_numeric_matrix(train_df, feat_list))
    X_cal_num = csr_matrix(_build_numeric_matrix(cal_df, feat_list))
    X_test_num = csr_matrix(_build_numeric_matrix(test_df, feat_list))

    X_train = hstack([X_train_text, X_train_num], format="csr")
    X_cal = hstack([X_cal_text, X_cal_num], format="csr")
    X_test = hstack([X_test_text, X_test_num], format="csr")

    model = LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    raw_cal = np.asarray(model.predict_proba(X_cal)[:, 1], dtype=np.float64)
    raw_test = np.asarray(model.predict_proba(X_test)[:, 1], dtype=np.float64)

    # Fit Platt scaling strictly on the held-out calibration split.
    calibrator = fit_platt_scaler(raw_cal, y_cal, is_probability=True)
    cal_test = apply_platt_scaler(calibrator, raw_test, is_probability=True)

    metrics_cal_uncal = evaluate_binary_predictions(y_cal, raw_cal, threshold=threshold)
    metrics_test_uncal = evaluate_binary_predictions(y_test, raw_test, threshold=threshold)
    metrics_test_cal = evaluate_binary_predictions(y_test, cal_test, threshold=threshold)

    saved_plot: str | None = None
    if reliability_plot_path is not None:
        plot_path = plot_reliability_diagram(
            metrics_test_cal["reliability_bins"],
            title=f"{task_name} — Test Reliability (Platt Calibrated)",
            output_path=reliability_plot_path,
            ece=metrics_test_cal["ece"],
            brier=metrics_test_cal["brier_score"],
        )
        saved_plot = str(plot_path)

    result: dict[str, Any] = {
        "task": task_name,
        "split_mode": split_mode,
        "seed": seed,
        "target_col": target_col,
        "features": {
            "text_fields": ["title", "description_text"],
            "head_words": head_words,
            "tail_words": tail_words,
            "tfidf": {
                "max_features": max_features,
                "vocab_size": int(len(vectorizer.vocabulary_)),
                "ngram_range": list(ngram_range),
                "sublinear_tf": True,
                "min_df": min_df,
                "fit_on": "train",
            },
            "numeric_features": feat_list,
        },
        "model": {
            "type": "LGBMClassifier",
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "class_weight": "balanced",
            "random_state": seed,
            "n_jobs": 1,
        },
        "calibrator": {
            "type": "PlattScaling(LogisticRegression)",
            "fit_on": "cal",
            "n_cal": int(len(y_cal)),
            "coef": float(calibrator.coef_[0][0]),
            "intercept": float(calibrator.intercept_[0]),
            "is_probability": True,
        },
        "split_report": asdict(split_report) if split_report is not None else None,
        "metrics_cal_uncalibrated": metrics_cal_uncal,
        "metrics_test_uncalibrated": metrics_test_uncal,
        "metrics_test_calibrated": metrics_test_cal,
        "reliability_plot_path": saved_plot,
    }
    if extra_info:
        result["extra_info"] = extra_info
    return result


def derive_ats_ghost_proxy(
    df: pd.DataFrame,
    *,
    days_open_threshold: int = 60,
) -> tuple[pd.Series, dict[str, Any]]:
    """Derive an objective, leak-free lifecycle staleness proxy label for ATS postings.

    Uses ``days_open >= days_open_threshold`` exclusively from lifecycle timestamps
    (never from content features like ``title_vagueness`` that are fed to the model).
    """
    if "days_open" in df.columns:
        days_open = pd.to_numeric(df["days_open"], errors="coerce")
        source_rule = "days_open column"
    elif "last_seen" in df.columns and "first_seen" in df.columns:
        last_seen = pd.to_datetime(df["last_seen"], utc=True, errors="coerce")
        first_seen = pd.to_datetime(df["first_seen"], utc=True, errors="coerce")
        days_open = (last_seen - first_seen).dt.total_seconds() / 86400.0
        source_rule = "(last_seen - first_seen) in days"
    elif "fetched_at" in df.columns and "posted_at" in df.columns:
        fetched_at = pd.to_datetime(df["fetched_at"], utc=True, errors="coerce")
        posted_at = pd.to_datetime(df["posted_at"], utc=True, errors="coerce")
        days_open = (fetched_at - posted_at).dt.total_seconds() / 86400.0
        source_rule = "(fetched_at - posted_at) in days"
    else:
        raise ValueError(
            "Cannot derive ATS ghost proxy: need 'days_open', "
            "('first_seen', 'last_seen'), or ('posted_at', 'fetched_at')."
        )

    valid_mask = days_open.notna() & np.isfinite(days_open) & (days_open >= 0.0)
    labels = pd.Series(pd.NA, index=df.index, dtype="Int64")
    labels.loc[valid_mask] = (days_open.loc[valid_mask] >= float(days_open_threshold)).astype(int)

    valid_vals = days_open.loc[valid_mask]
    info: dict[str, Any] = {
        "label_type": "objective_lifecycle_proxy",
        "proxy_rule": f"days_open >= {days_open_threshold}",
        "days_open_source": source_rule,
        "days_open_threshold": days_open_threshold,
        "n_valid_days_open": int(valid_mask.sum()),
        "n_dropped_invalid_days_open": int((~valid_mask).sum()),
        "days_open_summary": {
            "min": float(valid_vals.min()) if not valid_vals.empty else None,
            "median": float(valid_vals.median()) if not valid_vals.empty else None,
            "p75": float(valid_vals.quantile(0.75)) if not valid_vals.empty else None,
            "p90": float(valid_vals.quantile(0.90)) if not valid_vals.empty else None,
            "max": float(valid_vals.max()) if not valid_vals.empty else None,
        },
    }
    return labels, info


def run_emscad_baseline(
    emscad_path: Path = DEFAULT_EMSCAD_PATH,
    *,
    plot_path: Path = DEFAULT_EMSCAD_PLOT_PATH,
    max_features: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load normalized EMSCAD parquet and run the Task A scam detection baseline."""
    df = pd.read_parquet(emscad_path)
    train_df, cal_df, test_df, split_report = company_time_split_with_report(
        df,
        company_col="company",
        time_col="posted_at",
        fallback_time_col=None,
        allow_no_timestamp=True,
        seed=seed,
    )
    return train_tfidf_lgbm_baseline(
        train_df,
        cal_df,
        test_df,
        target_col="label_scam",
        numeric_features=EMSCAD_NUMERIC_FEATURES,
        task_name="EMSCAD Scam Detection (Task A)",
        split_report=split_report,
        split_mode="company_grouped_no_timestamp",
        reliability_plot_path=plot_path,
        max_features=max_features,
        seed=seed,
        extra_info={
            "dataset_path": str(emscad_path),
            "note": (
                "EMSCAD (2012-2014) has no posting timestamps; split is strictly "
                "company-signature grouped with zero overlap across train/cal/test."
            ),
        },
    )


def run_ats_baseline(
    ats_path: Path = DEFAULT_ATS_PATH,
    *,
    plot_path: Path = DEFAULT_ATS_PLOT_PATH,
    days_open_threshold: int = 90,
    max_features: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load ATS parquet and run the Task B objective lifecycle staleness baseline."""
    overlap = set(ATS_NUMERIC_FEATURES) & LEAKY_ATS_COLUMNS
    if overlap:
        raise AssertionError(f"Leaky columns configured in ATS_NUMERIC_FEATURES: {sorted(overlap)}")

    df = pd.read_parquet(ats_path)
    labels, proxy_info = derive_ats_ghost_proxy(df, days_open_threshold=days_open_threshold)
    work = df.copy()
    work["label_ghost_proxy"] = labels
    work = work.loc[work["label_ghost_proxy"].notna()].copy()
    work["label_ghost_proxy"] = work["label_ghost_proxy"].astype(int)

    if "source" in work.columns:
        proxy_info["positive_rate_by_source"] = {
            str(src): round(float(grp["label_ghost_proxy"].mean()), 4)
            for src, grp in work.groupby("source", dropna=False)
        }
        proxy_info["count_by_source"] = {
            str(src): int(len(grp)) for src, grp in work.groupby("source", dropna=False)
        }

    # On a single snapshot (T_snap constant), days_open = T_snap - posted_at is
    # strictly monotonic with posted_at, so chronological splitting on posted_at
    # isolates positives exclusively in the oldest split (0 positives in cal/test).
    # Automatically use strict company-grouped + chronological splitting once
    # multi-snapshot longitudinal data spans >= 1 day.
    is_single_snapshot = True
    if (
        "n_snapshots_seen" in work.columns
        and pd.to_numeric(work["n_snapshots_seen"], errors="coerce").max() > 1
    ):
        is_single_snapshot = False
    elif "last_seen" in work.columns:
        last_seen_ts = pd.to_datetime(work["last_seen"], utc=True, errors="coerce").dropna()
        if not last_seen_ts.empty and (last_seen_ts.max() - last_seen_ts.min()).days >= 1:
            is_single_snapshot = False

    if is_single_snapshot:
        split_input = work.copy()
        split_input["_no_ts_single_snapshot"] = pd.NaT
        train_df, cal_df, test_df, split_report = company_time_split_with_report(
            split_input,
            company_col="company",
            time_col="_no_ts_single_snapshot",
            fallback_time_col=None,
            allow_no_timestamp=True,
            seed=seed,
        )
        train_df = train_df.drop(columns=["_no_ts_single_snapshot"])
        cal_df = cal_df.drop(columns=["_no_ts_single_snapshot"])
        test_df = test_df.drop(columns=["_no_ts_single_snapshot"])
        split_mode = "company_grouped_single_snapshot_no_timestamp"
        proxy_info["split_caveat"] = (
            "Single ATS snapshot: days_open = snapshot_ts - posted_at is strictly "
            "monotonic with posted_at, so chronological splitting puts 0 positives in "
            "cal/test. Used strict company-grouped split (zero company overlap across "
            "splits). Multi-snapshot longitudinal data automatically switches to "
            "company_grouped_chronological."
        )
    else:
        time_col = "last_seen" if "last_seen" in work.columns else "posted_at"
        fallback_col = "fetched_at" if "fetched_at" in work.columns else None
        train_df, cal_df, test_df, split_report = company_time_split_with_report(
            work,
            company_col="company",
            time_col=time_col,
            fallback_time_col=fallback_col,
            allow_no_timestamp=False,
            seed=seed,
        )
        split_mode = "company_grouped_chronological"

    proxy_info["dataset_path"] = str(ats_path)
    proxy_info["excluded_leaky_columns"] = sorted(LEAKY_ATS_COLUMNS)
    proxy_info["is_single_snapshot"] = is_single_snapshot
    return train_tfidf_lgbm_baseline(
        train_df,
        cal_df,
        test_df,
        target_col="label_ghost_proxy",
        numeric_features=ATS_NUMERIC_FEATURES,
        task_name="ATS Ghost/Staleness Proxy (Task B)",
        split_report=split_report,
        split_mode=split_mode,
        reliability_plot_path=plot_path,
        max_features=max_features,
        seed=seed,
        extra_info=proxy_info,
    )


def _format_metric_summary(label: str, metrics: dict[str, Any]) -> str:
    pr = metrics["pr_auc"]
    roc = metrics["roc_auc"]
    pr_str = f"{pr:.4f}" if pr is not None else "n/a"
    roc_str = f"{roc:.4f}" if roc is not None else "n/a"
    return (
        f"  [{label}] PR-AUC={pr_str} ROC-AUC={roc_str} "
        f"Macro-F1={metrics['macro_f1']:.4f} Brier={metrics['brier_score']:.4f} "
        f"ECE={metrics['ece']:.4f} (n={metrics['n_samples']}, pos={metrics['n_positive']})"
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 0 TF-IDF + LightGBM baseline with Platt calibration."
    )
    parser.add_argument("--emscad-path", type=Path, default=DEFAULT_EMSCAD_PATH)
    parser.add_argument("--ats-path", type=Path, default=DEFAULT_ATS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--emscad-plot", type=Path, default=DEFAULT_EMSCAD_PLOT_PATH)
    parser.add_argument("--ats-plot", type=Path, default=DEFAULT_ATS_PLOT_PATH)
    parser.add_argument("--skip-ats", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ats-days-open-threshold", type=int, default=90)
    parser.add_argument("--max-features", type=int, default=10_000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "tasks": {},
    }

    emscad_result = run_emscad_baseline(
        args.emscad_path,
        plot_path=args.emscad_plot,
        max_features=args.max_features,
        seed=args.seed,
    )
    report["tasks"]["emscad"] = emscad_result
    print("Task A — EMSCAD Scam Detection:")
    print(_format_metric_summary("test_uncal", emscad_result["metrics_test_uncalibrated"]))
    print(_format_metric_summary("test_cal  ", emscad_result["metrics_test_calibrated"]))
    print(f"  plot: {emscad_result['reliability_plot_path']}")

    if args.skip_ats:
        report["tasks"]["ats"] = {"status": "skipped", "reason": "--skip-ats flag provided"}
        print("Task B — ATS Ghost/Staleness Proxy: skipped (--skip-ats)")
    elif not args.ats_path.exists():
        report["tasks"]["ats"] = {
            "status": "skipped",
            "reason": f"ATS dataset not found at {args.ats_path}",
        }
        print(f"Task B — ATS Ghost/Staleness Proxy: skipped (missing {args.ats_path})")
    else:
        ats_result = run_ats_baseline(
            args.ats_path,
            plot_path=args.ats_plot,
            days_open_threshold=args.ats_days_open_threshold,
            max_features=args.max_features,
            seed=args.seed,
        )
        report["tasks"]["ats"] = ats_result
        print("Task B — ATS Ghost/Staleness Proxy:")
        print(_format_metric_summary("test_uncal", ats_result["metrics_test_uncalibrated"]))
        print(_format_metric_summary("test_cal  ", ats_result["metrics_test_calibrated"]))
        print(f"  plot: {ats_result['reliability_plot_path']}")

    out_path = save_json_report(report, args.output)
    print(f"Saved baseline report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
