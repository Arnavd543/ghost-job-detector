"""Phase 3 held-out late fusion, Platt calibration, meta_model.json export, and report."""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from eval.metrics import evaluate_binary_predictions, plot_reliability_diagram, save_json_report
from space.scorer import NEUTRAL_DAYS_OPEN_LOG
from training.calibration import (
    find_optimal_f1_threshold,
    fit_platt_on_logits,
    fit_temperature,
    sigmoid_np,
)
from training.dataset import extract_metadata_features, load_unified_splits, seed_everything

DEFAULT_BASELINE_REPORT = Path("eval/reports/baseline.json")
DEFAULT_TEACHER_REPORT = Path("eval/reports/teacher.json")
DEFAULT_DISTILL_META = Path("data/artifacts/distill_run_meta.json")
DEFAULT_STUDENT_LOGITS = Path("data/artifacts/student_logits.parquet")
DEFAULT_STUDENT_NO_KD_LOGITS = Path("data/artifacts/student_no_kd_logits.parquet")
DEFAULT_META_MODEL_OUT = Path("data/artifacts/meta_model.json")
DEFAULT_DISTILL_REPORT_OUT = Path("eval/reports/distillation.json")
DEFAULT_EMSCAD_PLOT = Path("eval/reports/student_emscad_reliability.png")
DEFAULT_ATS_PLOT = Path("eval/reports/student_ats_reliability.png")

SCAM_HEAD_FEATURES: tuple[str, ...] = (
    "text_scam_logit",
    "has_compensation",
    "description_len_log",
    "has_company_logo",
    "remote_flag",
    "urgent_language_score",
    "free_email_domain",
)

SCAM_HEAD_SIGN_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "text_scam_logit": (0.0, None),
    "has_compensation": (None, 0.0),
    "has_company_logo": (None, 0.0),
    "urgent_language_score": (0.0, None),
    "free_email_domain": (0.0, None),
    "description_len_log": (None, None),
    "remote_flag": (None, None),
}

DAYS_OPEN_RUNTIME_PRIOR = 0.35

# Strictly content-only / non-leaky features (NO days_open_log, NO source, NO lifecycle dates!)
GHOST_HEAD_FEATURES: tuple[str, ...] = (
    "text_ghost_logit",
    "has_compensation",
    "description_len_log",
    "remote_flag",
    "boilerplate_ratio",
    "urgent_language_score",
    "repost_signal",
)

GHOST_HEAD_ABLATION_FEATURES: tuple[str, ...] = (*GHOST_HEAD_FEATURES, "days_open_log")

STANDARDIZED_FEATURES: tuple[str, ...] = (
    "days_open_log",
    "description_len_log",
    "boilerplate_ratio",
)


def _standardize_value(name: str, value: float, stats: dict[str, dict[str, float]]) -> float:
    stat = stats.get(name)
    if not stat or not math.isfinite(stat["std"]) or stat["std"] <= 0.0:
        return value
    return (value - stat["mean"]) / stat["std"]


def score_with_meta_model_py(
    spec: dict[str, Any],
    features: dict[str, float],
    text_logits: dict[str, float],
) -> dict[str, float]:
    """Line-by-line Python mirror of extension/src/meta_scorer.ts scoreWithMetaModel."""
    t_scam = spec["temperature"]["scam"]
    t_ghost = spec["temperature"]["ghost"]
    safe_t_scam = t_scam if t_scam > 0 else 1.0
    safe_t_ghost = t_ghost if t_ghost > 0 else 1.0

    values = dict(features)
    values["text_scam_logit"] = text_logits["scam"] / safe_t_scam
    values["text_ghost_logit"] = text_logits["ghost"] / safe_t_ghost
    stats = spec["feature_stats"]

    def _eval_head(head_spec: dict[str, Any]) -> float:
        linear_sum = float(head_spec["intercept"])
        for feat_name, weight in head_spec["weights"].items():
            raw = float(values.get(feat_name, 0.0))
            x_used = _standardize_value(feat_name, raw, stats)
            linear_sum += float(weight) * x_used
        cal_logit = float(head_spec["platt_a"]) * linear_sum + float(head_spec["platt_b"])
        return float(min(1.0, max(0.0, sigmoid_np(cal_logit))))

    scam_prob = _eval_head(spec["scam_head"])
    ghost_prob = _eval_head(spec["ghost_head"])
    return {
        "scam_score": scam_prob,
        "ghost_score": ghost_prob,
        "overall_score": max(scam_prob, ghost_prob),
    }


def _score_matrix_with_head(
    head_spec: dict[str, Any],
    feats_df: pd.DataFrame,
    text_logit_col_name: str,
    scaled_text_logits: np.ndarray,
    stats: dict[str, dict[str, float]],
) -> np.ndarray:
    linear_sum = np.full(len(feats_df), float(head_spec["intercept"]), dtype=np.float64)
    for feat_name, weight in head_spec["weights"].items():
        if feat_name == text_logit_col_name:
            vals = scaled_text_logits
        else:
            vals = feats_df[feat_name].to_numpy(dtype=np.float64)
        stat = stats.get(feat_name)
        if stat and math.isfinite(stat["std"]) and stat["std"] > 0.0:
            vals = (vals - stat["mean"]) / stat["std"]
        linear_sum += float(weight) * vals
    cal_logit = float(head_spec["platt_a"]) * linear_sum + float(head_spec["platt_b"])
    return np.clip(sigmoid_np(cal_logit), 0.0, 1.0)


def _align_logits(splits: dict[str, pd.DataFrame], logits_path: Path) -> dict[str, np.ndarray]:
    ldf = pd.read_parquet(logits_path)
    out: dict[str, np.ndarray] = {}
    for split_name in ("train", "cal", "test"):
        sub = ldf.loc[ldf["split"] == split_name].set_index("row_id")
        target_ids = splits[split_name]["row_id"]
        if not target_ids.isin(sub.index).all():
            raise ValueError(f"Missing logits in {logits_path} for split {split_name!r}")
        out[split_name] = sub.loc[target_ids, ["scam_logit", "ghost_logit"]].to_numpy(
            dtype=np.float64
        )
    return out


def _build_design_matrix(
    feats_df: pd.DataFrame,
    feature_names: tuple[str, ...],
    text_col_name: str,
    scaled_text_logits: np.ndarray,
    stats: dict[str, dict[str, float]],
) -> np.ndarray:
    cols: list[np.ndarray] = []
    for name in feature_names:
        if name == text_col_name:
            arr = scaled_text_logits.copy()
        else:
            arr = feats_df[name].to_numpy(dtype=np.float64)
        stat = stats.get(name)
        if stat and math.isfinite(stat["std"]) and stat["std"] > 0.0:
            arr = (arr - stat["mean"]) / stat["std"]
        cols.append(arr)
    return np.column_stack(cols)


def _fit_constrained_l2_logreg(
    X: np.ndarray,
    y: np.ndarray,
    c_val: float,
    weight_bounds: tuple[tuple[float | None, float | None], ...],
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized logistic regression with box constraints via L-BFGS-B.

    Matches sklearn's LogisticRegression(C=c_val) objective with unpenalized intercept:
        sum(log(1 + exp(-y_signed * (X @ w + b)))) + (0.5 / C) * sum(w**2)
    """
    y_signed = 2.0 * y.astype(np.float64) - 1.0
    n_features = X.shape[1]
    inv_c = 1.0 / float(c_val)
    theta0 = np.zeros(n_features + 1, dtype=np.float64)
    bounds = [*weight_bounds, (None, None)]

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:n_features]
        b = theta[n_features]
        z = X @ w + b
        margin = -y_signed * z
        loss = float(np.sum(np.logaddexp(0.0, margin)) + 0.5 * inv_c * np.dot(w, w))
        dl_dz = -y_signed * sigmoid_np(margin)
        grad_w = X.T @ dl_dz + inv_c * w
        grad_b = float(np.sum(dl_dz))
        return loss, np.concatenate([grad_w, [grad_b]])

    res = minimize(
        obj_and_grad,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )
    return res.x[:n_features].copy(), float(res.x[n_features])


def _fit_fusion_head_on_cal(
    *,
    head_name: str,
    feats_cal: pd.DataFrame,
    y_cal: np.ndarray,
    companies_cal: np.ndarray,
    feature_names: tuple[str, ...],
    text_col_name: str,
    scaled_text_logits_cal: np.ndarray,
    stats: dict[str, dict[str, float]],
    sign_bounds: dict[str, tuple[float | None, float | None]] | None = None,
    c_grid: tuple[float, ...] = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
    n_splits: int = 5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Tune L2-regularized LogisticRegression and Platt scaling strictly via GroupKFold on cal.

    Standardizes ``text_col_name`` solely during L2 fitting (then rescales its coefficient
    back) so temperature scaling never unfairly over-penalizes the neural text signal.
    """
    X_raw = _build_design_matrix(
        feats_cal, feature_names, text_col_name, scaled_text_logits_cal, stats
    )
    text_idx = feature_names.index(text_col_name)
    text_std = float(np.std(X_raw[:, text_idx]))
    if not math.isfinite(text_std) or text_std < 1e-6:
        text_std = 1.0
    X_cal = X_raw.copy()
    X_cal[:, text_idx] = X_cal[:, text_idx] / text_std

    weight_bounds: tuple[tuple[float | None, float | None], ...] | None = None
    if sign_bounds is not None:
        weight_bounds = tuple(sign_bounds.get(name, (None, None)) for name in feature_names)

    def _fit_once(X_tr: np.ndarray, y_tr: np.ndarray, c_val: float) -> tuple[np.ndarray, float]:
        if weight_bounds is not None:
            return _fit_constrained_l2_logreg(X_tr, y_tr, c_val, weight_bounds)
        clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000)
        clf.fit(X_tr, y_tr)
        return clf.coef_[0].copy(), float(clf.intercept_[0])

    unique_groups = np.unique(companies_cal)
    actual_splits = min(n_splits, len(unique_groups))
    gkf = GroupKFold(n_splits=actual_splits)
    folds = list(gkf.split(X_cal, y_cal, groups=companies_cal))

    # Compare calibrated text-only baseline on the exact same GroupKFold splits on cal.
    text_only_oof = np.zeros(len(y_cal), dtype=np.float64)
    text_only_clf = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000)
    for tr_idx, va_idx in folds:
        if np.unique(y_cal[tr_idx]).size < 2:
            continue
        text_only_clf.fit(X_cal[tr_idx, text_idx : text_idx + 1], y_cal[tr_idx])
        text_only_oof[va_idx] = text_only_clf.decision_function(
            X_cal[va_idx, text_idx : text_idx + 1]
        )
    text_only_ll = float(log_loss(y_cal, np.clip(sigmoid_np(text_only_oof), 1e-7, 1 - 1e-7)))

    best_c = c_grid[0]
    best_ll = float("inf")
    best_oof: np.ndarray | None = None
    cv_curve: list[dict[str, float]] = []

    for c_val in c_grid:
        oof_linear = np.zeros(len(y_cal), dtype=np.float64)
        text_w_ok = True
        for tr_idx, va_idx in folds:
            if np.unique(y_cal[tr_idx]).size < 2:
                continue
            w_fold, b_fold = _fit_once(X_cal[tr_idx], y_cal[tr_idx], c_val)
            if w_fold[text_idx] <= 0.0:
                text_w_ok = False
            oof_linear[va_idx] = X_cal[va_idx] @ w_fold + b_fold
        ll = float(log_loss(y_cal, np.clip(sigmoid_np(oof_linear), 1e-7, 1 - 1e-7)))
        cv_curve.append({"C": float(c_val), "oof_log_loss": ll, "positive_text_weight": text_w_ok})
        if text_w_ok and ll < best_ll:
            best_ll = ll
            best_c = c_val
            best_oof = oof_linear

    used_text_only_fallback = False
    if best_oof is None:
        best_c = min(cv_curve, key=lambda r: r["oof_log_loss"])["C"]
        best_oof = np.zeros(len(y_cal), dtype=np.float64)
        for tr_idx, va_idx in folds:
            w_fold, b_fold = _fit_once(X_cal[tr_idx], y_cal[tr_idx], best_c)
            best_oof[va_idx] = X_cal[va_idx] @ w_fold + b_fold
        best_ll = float(log_loss(y_cal, np.clip(sigmoid_np(best_oof), 1e-7, 1 - 1e-7)))

    # If noisy metadata worsens company-grouped OOF log-loss on cal, keep clean text-only
    # weights rather than letting small-company-count metadata invert or collapse calibration.
    # LogisticRegression already fits calibrated intercept + slope MLE, so set platt_a=1, platt_b=0
    # to avoid double-shifting the intercept or over-shrinking slopes across varying fold rates.
    if text_only_ll + 1e-4 < best_ll:
        used_text_only_fallback = True
        best_oof = text_only_oof
        best_ll = text_only_ll
        text_only_clf.fit(X_cal[:, text_idx : text_idx + 1], y_cal)
        weights = {name: 0.0 for name in feature_names}
        weights[text_col_name] = float(text_only_clf.coef_[0, 0] / text_std)
        intercept = float(text_only_clf.intercept_[0])
        if weights[text_col_name] <= 0.0:
            platt_a, platt_b = fit_platt_on_logits(scaled_text_logits_cal, y_cal)
            weights[text_col_name] = platt_a
            intercept = platt_b
            best_oof = platt_a * scaled_text_logits_cal + platt_b
    else:
        # Fit final head weights on full cal split with selected C
        w_final, intercept = _fit_once(X_cal, y_cal, best_c)
        weights = {
            name: float(w_final[i] / (text_std if i == text_idx else 1.0))
            for i, name in enumerate(feature_names)
        }

    if sign_bounds is not None:
        for feat_name, (lo, hi) in sign_bounds.items():
            if feat_name not in weights:
                continue
            val = weights[feat_name]
            if lo is not None and val < lo - 1e-12:
                raise AssertionError(f"{head_name}.{feat_name}={val} violates lower bound {lo}")
            if hi is not None and val > hi + 1e-12:
                raise AssertionError(f"{head_name}.{feat_name}={val} violates upper bound {hi}")

    platt_a, platt_b = 1.0, 0.0
    oof_probs = np.clip(sigmoid_np(best_oof), 0.0, 1.0)
    opt_thr = find_optimal_f1_threshold(y_cal, oof_probs)

    if weights[text_col_name] <= 0.0:
        raise AssertionError(
            f"{head_name}: fitted weight for {text_col_name} must be > 0; "
            f"got {weights[text_col_name]}"
        )

    head_spec: dict[str, Any] = {
        "intercept": intercept,
        "weights": weights,
        "platt_a": platt_a,
        "platt_b": platt_b,
    }
    diagnostics: dict[str, Any] = {
        "selected_C": float(best_c),
        "used_text_only_fallback": used_text_only_fallback,
        "constrained_lbfgsb": weight_bounds is not None,
        "text_only_oof_log_loss": text_only_ll,
        "text_logit_std_cal": text_std,
        "n_cal": int(len(y_cal)),
        "n_folds": actual_splits,
        "oof_log_loss_pre_platt": best_ll if math.isfinite(best_ll) else None,
        "oof_calibrated_metrics": evaluate_binary_predictions(y_cal, oof_probs, 0.5),
        "optimal_f1_threshold_cal": opt_thr,
        "cv_curve": cv_curve,
    }
    print(
        f"  [{head_name}] C={best_c} text_only_fb={used_text_only_fallback} "
        f"constrained={weight_bounds is not None} "
        f"text_w={weights[text_col_name]:.4f} platt_a={platt_a:.4f} platt_b={platt_b:.4f} "
        f"ll={best_ll:.4f} (text_only={text_only_ll:.4f}) opt_thr={opt_thr:.3f}"
    )
    return head_spec, diagnostics


def _eval_by_ats_source(
    ats_df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    opt_thr: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src in sorted(ats_df["source"].astype(str).unique()):
        m = (ats_df["source"].astype(str) == src).to_numpy()
        out[src] = {
            "thr_05": evaluate_binary_predictions(y_true[m], probs[m], 0.5),
            "opt_f1": evaluate_binary_predictions(y_true[m], probs[m], opt_thr),
        }
    return out


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    return float(num / den)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit Phase 3 late fusion, calibrate, and export.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-report", type=Path, default=DEFAULT_BASELINE_REPORT)
    parser.add_argument("--teacher-report", type=Path, default=DEFAULT_TEACHER_REPORT)
    parser.add_argument("--distill-meta", type=Path, default=DEFAULT_DISTILL_META)
    parser.add_argument("--student-logits", type=Path, default=DEFAULT_STUDENT_LOGITS)
    parser.add_argument("--student-no-kd-logits", type=Path, default=DEFAULT_STUDENT_NO_KD_LOGITS)
    parser.add_argument("--meta-model-out", type=Path, default=DEFAULT_META_MODEL_OUT)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_DISTILL_REPORT_OUT)
    parser.add_argument("--emscad-plot", type=Path, default=DEFAULT_EMSCAD_PLOT)
    parser.add_argument("--ats-plot", type=Path, default=DEFAULT_ATS_PLOT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    seed_everything(args.seed)

    splits, split_meta = load_unified_splits(seed=args.seed)
    print("Extracting extension-aligned metadata features for train/cal/test...")
    feats = {name: extract_metadata_features(df) for name, df in splits.items()}

    # Compute standardization stats strictly on train split!
    train_df = splits["train"]
    train_feats = feats["train"]
    a_train_mask = (train_df["dataset"] == "ats").to_numpy()
    feature_stats: dict[str, dict[str, float]] = {}
    for col in STANDARDIZED_FEATURES:
        series = train_feats.loc[a_train_mask, col] if col == "days_open_log" else train_feats[col]
        mean_v = float(series.mean())
        std_v = float(series.std(ddof=0))
        feature_stats[col] = {
            "mean": mean_v,
            "std": std_v if std_v > 1e-6 else 1.0,
        }
    print("Feature stats (fit on train only):", feature_stats)

    s_logits = _align_logits(splits, args.student_logits)
    no_kd_logits = (
        _align_logits(splits, args.student_no_kd_logits)
        if args.student_no_kd_logits.exists()
        else None
    )

    cal_df = splits["cal"]
    test_df = splits["test"]
    e_cal = (cal_df["dataset"] == "emscad").to_numpy()
    a_cal = (cal_df["dataset"] == "ats").to_numpy()
    e_test = (test_df["dataset"] == "emscad").to_numpy()
    a_test = (test_df["dataset"] == "ats").to_numpy()

    y_scam_cal = cal_df.loc[e_cal, "y_scam"].to_numpy(dtype=np.int64)
    y_ghost_cal = cal_df.loc[a_cal, "y_ghost"].to_numpy(dtype=np.int64)
    y_scam_test = test_df.loc[e_test, "y_scam"].to_numpy(dtype=np.int64)
    y_ghost_test = test_df.loc[a_test, "y_ghost"].to_numpy(dtype=np.int64)

    # 1. Fit temperature strictly on cal student logits
    t_scam = fit_temperature(s_logits["cal"][e_cal, 0], y_scam_cal)
    t_ghost = fit_temperature(s_logits["cal"][a_cal, 1], y_ghost_cal)
    print(f"Student temperature scaling (fit on cal): T_scam={t_scam:.4f}, T_ghost={t_ghost:.4f}")

    # Text-only calibrated thresholds (strictly on cal)
    thr_scam_text = find_optimal_f1_threshold(
        y_scam_cal, sigmoid_np(s_logits["cal"][e_cal, 0] / t_scam)
    )
    thr_ghost_text = find_optimal_f1_threshold(
        y_ghost_cal, sigmoid_np(s_logits["cal"][a_cal, 1] / t_ghost)
    )
    # Standalone Platt calibration on raw neural logits (strictly on cal, for comparison)
    platt_scam_a, platt_scam_b = fit_platt_on_logits(s_logits["cal"][e_cal, 0], y_scam_cal)
    platt_ghost_a, platt_ghost_b = fit_platt_on_logits(s_logits["cal"][a_cal, 1], y_ghost_cal)
    thr_scam_text_platt = find_optimal_f1_threshold(
        y_scam_cal, sigmoid_np(platt_scam_a * s_logits["cal"][e_cal, 0] + platt_scam_b)
    )
    thr_ghost_text_platt = find_optimal_f1_threshold(
        y_ghost_cal, sigmoid_np(platt_ghost_a * s_logits["cal"][a_cal, 1] + platt_ghost_b)
    )

    # 2. Fit late-fusion heads strictly on cal via 5-fold company-grouped CV
    print("Fitting late-fusion heads on held-out cal split (5-fold company-grouped CV)...")
    scam_head, scam_diag = _fit_fusion_head_on_cal(
        head_name="scam_head",
        feats_cal=feats["cal"].loc[e_cal],
        y_cal=y_scam_cal,
        companies_cal=cal_df.loc[e_cal, "company"].astype(str).str.strip().str.lower().to_numpy(),
        feature_names=SCAM_HEAD_FEATURES,
        text_col_name="text_scam_logit",
        scaled_text_logits_cal=s_logits["cal"][e_cal, 0] / t_scam,
        stats=feature_stats,
        sign_bounds=SCAM_HEAD_SIGN_BOUNDS,
    )

    ghost_head, ghost_diag = _fit_fusion_head_on_cal(
        head_name="ghost_head_content_only",
        feats_cal=feats["cal"].loc[a_cal],
        y_cal=y_ghost_cal,
        companies_cal=cal_df.loc[a_cal, "company"].astype(str).str.strip().str.lower().to_numpy(),
        feature_names=GHOST_HEAD_FEATURES,
        text_col_name="text_ghost_logit",
        scaled_text_logits_cal=s_logits["cal"][a_cal, 1] / t_ghost,
        stats=feature_stats,
    )

    # Separate runtime ablation WITH days_open_log (NOT exported to meta_model.json!)
    ghost_head_ablation, ghost_ablation_diag = _fit_fusion_head_on_cal(
        head_name="ghost_head_runtime_with_days_open",
        feats_cal=feats["cal"].loc[a_cal],
        y_cal=y_ghost_cal,
        companies_cal=cal_df.loc[a_cal, "company"].astype(str).str.strip().str.lower().to_numpy(),
        feature_names=GHOST_HEAD_ABLATION_FEATURES,
        text_col_name="text_ghost_logit",
        scaled_text_logits_cal=s_logits["cal"][a_cal, 1] / t_ghost,
        stats=feature_stats,
    )

    # Documented runtime prior overrides (for features always 0 / constant / tautological offline)
    prior_overrides: dict[str, Any] = {
        "ats_missing": {
            "weight": 1.2,
            "reason": (
                "Always 0.0 offline; guarantees missing ATS posting increases ghost risk "
                "at runtime."
            ),
        },
        "days_open_log": {
            "weight": DAYS_OPEN_RUNTIME_PRIOR,
            "reason": (
                "Tautological with offline staleness proxy; conservative non-negative runtime "
                "prior so verified posting age contributes monotonically without offline leakage."
            ),
        },
    }
    ghost_head["weights"]["ats_missing"] = 1.2
    ghost_head["weights"]["days_open_log"] = DAYS_OPEN_RUNTIME_PRIOR

    repost_std_cal = float(feats["cal"].loc[a_cal, "repost_signal"].std(ddof=0))
    if repost_std_cal < 1e-9:
        ghost_head["weights"]["repost_signal"] = 0.6
        prior_overrides["repost_signal"] = {
            "weight": 0.6,
            "reason": (
                "Zero variance in single-snapshot ATS cal; documented runtime prior for "
                "reposted roles."
            ),
        }
    else:
        prior_overrides["repost_signal"] = {
            "weight": float(ghost_head["weights"]["repost_signal"]),
            "reason": f"Learned from ATS cal (std={repost_std_cal:.4f}); no override applied.",
        }

    meta_model_spec: dict[str, Any] = {
        "version": "1.0.0",
        "model_name": "all-minilm-l6-v2-ghost-scam-v1",
        "is_placeholder": False,
        "max_length": 512,
        "head_tokens": 256,
        "tail_tokens": 256,
        "temperature": {
            "scam": float(t_scam),
            "ghost": float(t_ghost),
        },
        "scam_head": scam_head,
        "ghost_head": ghost_head,
        "feature_stats": feature_stats,
        "thresholds": {"low": 0.35, "high": 0.65},
    }

    # Verify zero-diff parity between vectorized evaluator and exact TS-mirror Python scorer
    sample_idx = int(np.where(e_test)[0][0])
    sample_feat = {k: float(v) for k, v in feats["test"].iloc[sample_idx].to_dict().items()}
    sample_lg = {
        "scam": float(s_logits["test"][sample_idx, 0]),
        "ghost": float(s_logits["test"][sample_idx, 1]),
    }
    py_mirror_out = score_with_meta_model_py(meta_model_spec, sample_feat, sample_lg)

    # 3. Evaluate EVERYTHING on held-out TEST split
    # 3a. Student KD text-only (raw, temp-scaled, & standalone Platt-calibrated)
    p_scam_text_raw = sigmoid_np(s_logits["test"][e_test, 0])
    p_scam_text_cal = sigmoid_np(s_logits["test"][e_test, 0] / t_scam)
    p_scam_text_platt = sigmoid_np(platt_scam_a * s_logits["test"][e_test, 0] + platt_scam_b)
    p_ghost_text_raw = sigmoid_np(s_logits["test"][a_test, 1])
    p_ghost_text_cal = sigmoid_np(s_logits["test"][a_test, 1] / t_ghost)
    p_ghost_text_platt = sigmoid_np(platt_ghost_a * s_logits["test"][a_test, 1] + platt_ghost_b)

    student_text_only_test = {
        "emscad": {
            "raw_thr_05": evaluate_binary_predictions(y_scam_test, p_scam_text_raw, 0.5),
            "temp_scaled_thr_05": evaluate_binary_predictions(y_scam_test, p_scam_text_cal, 0.5),
            "temp_scaled_opt_f1": evaluate_binary_predictions(
                y_scam_test, p_scam_text_cal, thr_scam_text
            ),
            "platt_calibrated_thr_05": evaluate_binary_predictions(
                y_scam_test, p_scam_text_platt, 0.5
            ),
            "platt_calibrated_opt_f1": evaluate_binary_predictions(
                y_scam_test, p_scam_text_platt, thr_scam_text_platt
            ),
        },
        "ats": {
            "raw_thr_05": evaluate_binary_predictions(y_ghost_test, p_ghost_text_raw, 0.5),
            "temp_scaled_thr_05": evaluate_binary_predictions(y_ghost_test, p_ghost_text_cal, 0.5),
            "temp_scaled_opt_f1": evaluate_binary_predictions(
                y_ghost_test, p_ghost_text_cal, thr_ghost_text
            ),
            "platt_calibrated_thr_05": evaluate_binary_predictions(
                y_ghost_test, p_ghost_text_platt, 0.5
            ),
            "platt_calibrated_opt_f1": evaluate_binary_predictions(
                y_ghost_test, p_ghost_text_platt, thr_ghost_text_platt
            ),
        },
        "ats_by_source": _eval_by_ats_source(
            test_df.loc[a_test], y_ghost_test, p_ghost_text_cal, thr_ghost_text
        ),
    }

    # 3b. Student KD late-fusion calibrated (exact meta_model.json!)
    p_scam_fused = _score_matrix_with_head(
        meta_model_spec["scam_head"],
        feats["test"].loc[e_test],
        "text_scam_logit",
        s_logits["test"][e_test, 0] / t_scam,
        feature_stats,
    )
    # Neutralize days_open_log to train mean so offline days_open never leaks into metrics.
    ats_test_feats_neutral = feats["test"].loc[a_test].copy()
    ats_test_feats_neutral["days_open_log"] = feature_stats["days_open_log"]["mean"]
    p_ghost_fused = _score_matrix_with_head(
        meta_model_spec["ghost_head"],
        ats_test_feats_neutral,
        "text_ghost_logit",
        s_logits["test"][a_test, 1] / t_ghost,
        feature_stats,
    )
    # Comparison print with NEUTRAL_DAYS_OPEN_LOG = 2.5 (used when posting age is unknown).
    ats_test_feats_const = feats["test"].loc[a_test].copy()
    ats_test_feats_const["days_open_log"] = NEUTRAL_DAYS_OPEN_LOG
    p_ghost_fused_const = _score_matrix_with_head(
        meta_model_spec["ghost_head"],
        ats_test_feats_const,
        "text_ghost_logit",
        s_logits["test"][a_test, 1] / t_ghost,
        feature_stats,
    )
    m_const_05 = evaluate_binary_predictions(y_ghost_test, p_ghost_fused_const, 0.5)
    print(
        f"  [comparison] ATS fused w/ days_open_log={NEUTRAL_DAYS_OPEN_LOG}: "
        f"PR-AUC={m_const_05['pr_auc']:.4f} ROC-AUC={m_const_05['roc_auc']:.4f} "
        f"F1@0.5={m_const_05['macro_f1']:.4f} Brier={m_const_05['brier_score']:.4f} "
        f"ECE={m_const_05['ece']:.4f}"
    )
    # Cross-check scalar mirror matches vectorized evaluator on sample_idx
    vec_sample_scam = float(p_scam_fused[0])
    if abs(vec_sample_scam - py_mirror_out["scam_score"]) > 1e-9:
        raise AssertionError(
            f"Scorer mismatch: vec={vec_sample_scam} vs mirror={py_mirror_out['scam_score']}"
        )

    thr_scam_fused = float(scam_diag["optimal_f1_threshold_cal"])
    thr_ghost_fused = float(ghost_diag["optimal_f1_threshold_cal"])

    student_fused_test = {
        "emscad": {
            "thr_05": evaluate_binary_predictions(y_scam_test, p_scam_fused, 0.5),
            "opt_f1": evaluate_binary_predictions(y_scam_test, p_scam_fused, thr_scam_fused),
            "optimal_f1_threshold_cal": thr_scam_fused,
        },
        "ats": {
            "thr_05": evaluate_binary_predictions(y_ghost_test, p_ghost_fused, 0.5),
            "opt_f1": evaluate_binary_predictions(y_ghost_test, p_ghost_fused, thr_ghost_fused),
            "optimal_f1_threshold_cal": thr_ghost_fused,
        },
        "ats_by_source": _eval_by_ats_source(
            test_df.loc[a_test], y_ghost_test, p_ghost_fused, thr_ghost_fused
        ),
    }

    # 3c. Runtime ablation WITH days_open_log
    p_ghost_abl = _score_matrix_with_head(
        ghost_head_ablation,
        feats["test"].loc[a_test],
        "text_ghost_logit",
        s_logits["test"][a_test, 1] / t_ghost,
        feature_stats,
    )
    thr_ghost_abl = float(ghost_ablation_diag["optimal_f1_threshold_cal"])
    runtime_ablation = {
        "tautological_with_staleness_proxy": True,
        "exported_to_meta_model": False,
        "head_spec": ghost_head_ablation,
        "cal_diagnostics": ghost_ablation_diag,
        "metrics_test": {
            "thr_05": evaluate_binary_predictions(y_ghost_test, p_ghost_abl, 0.5),
            "opt_f1": evaluate_binary_predictions(y_ghost_test, p_ghost_abl, thr_ghost_abl),
        },
    }

    # 3d. Student NO-KD ablation metrics
    student_no_kd_summary: dict[str, Any] | None = None
    if no_kd_logits is not None:
        tn_scam = fit_temperature(no_kd_logits["cal"][e_cal, 0], y_scam_cal)
        tn_ghost = fit_temperature(no_kd_logits["cal"][a_cal, 1], y_ghost_cal)
        thr_nk_s = find_optimal_f1_threshold(
            y_scam_cal, sigmoid_np(no_kd_logits["cal"][e_cal, 0] / tn_scam)
        )
        thr_nk_g = find_optimal_f1_threshold(
            y_ghost_cal, sigmoid_np(no_kd_logits["cal"][a_cal, 1] / tn_ghost)
        )
        student_no_kd_summary = {
            "temperature": {"scam": tn_scam, "ghost": tn_ghost},
            "optimal_f1_threshold_cal": {"scam": thr_nk_s, "ghost": thr_nk_g},
            "metrics_test": {
                "emscad": {
                    "raw_thr_05": evaluate_binary_predictions(
                        y_scam_test, sigmoid_np(no_kd_logits["test"][e_test, 0]), 0.5
                    ),
                    "temp_scaled_thr_05": evaluate_binary_predictions(
                        y_scam_test, sigmoid_np(no_kd_logits["test"][e_test, 0] / tn_scam), 0.5
                    ),
                    "temp_scaled_opt_f1": evaluate_binary_predictions(
                        y_scam_test,
                        sigmoid_np(no_kd_logits["test"][e_test, 0] / tn_scam),
                        thr_nk_s,
                    ),
                },
                "ats": {
                    "raw_thr_05": evaluate_binary_predictions(
                        y_ghost_test, sigmoid_np(no_kd_logits["test"][a_test, 1]), 0.5
                    ),
                    "temp_scaled_thr_05": evaluate_binary_predictions(
                        y_ghost_test, sigmoid_np(no_kd_logits["test"][a_test, 1] / tn_ghost), 0.5
                    ),
                    "temp_scaled_opt_f1": evaluate_binary_predictions(
                        y_ghost_test,
                        sigmoid_np(no_kd_logits["test"][a_test, 1] / tn_ghost),
                        thr_nk_g,
                    ),
                },
            },
        }

    # 4. Load baseline, teacher, and distill metadata for unified report & KD retention
    baseline = (
        json.loads(args.baseline_report.read_text(encoding="utf-8"))
        if args.baseline_report.exists()
        else None
    )
    teacher = (
        json.loads(args.teacher_report.read_text(encoding="utf-8"))
        if args.teacher_report.exists()
        else None
    )
    distill_meta = (
        json.loads(args.distill_meta.read_text(encoding="utf-8"))
        if args.distill_meta.exists()
        else None
    )

    kd_retention: dict[str, Any] = {}
    if teacher is not None:
        t_em = teacher["metrics_test"]["emscad"]
        t_at = teacher["metrics_test"]["ats"]
        s_em = student_text_only_test["emscad"]
        s_at = student_text_only_test["ats"]
        kd_retention = {
            "emscad_pr_auc_text_only": _ratio(
                s_em["temp_scaled_thr_05"]["pr_auc"], t_em["temp_scaled_thr_05"]["pr_auc"]
            ),
            "emscad_f1_opt_text_only": _ratio(
                s_em["temp_scaled_opt_f1"]["macro_f1"], t_em["temp_scaled_opt_f1"]["macro_f1"]
            ),
            "emscad_pr_auc_fused": _ratio(
                student_fused_test["emscad"]["thr_05"]["pr_auc"],
                t_em["temp_scaled_thr_05"]["pr_auc"],
            ),
            "emscad_f1_opt_fused": _ratio(
                student_fused_test["emscad"]["opt_f1"]["macro_f1"],
                t_em["temp_scaled_opt_f1"]["macro_f1"],
            ),
            "ats_pr_auc_text_only": _ratio(
                s_at["temp_scaled_thr_05"]["pr_auc"], t_at["temp_scaled_thr_05"]["pr_auc"]
            ),
            "ats_f1_opt_text_only": _ratio(
                s_at["temp_scaled_opt_f1"]["macro_f1"], t_at["temp_scaled_opt_f1"]["macro_f1"]
            ),
            "ats_pr_auc_fused": _ratio(
                student_fused_test["ats"]["thr_05"]["pr_auc"],
                t_at["temp_scaled_thr_05"]["pr_auc"],
            ),
            "ats_f1_opt_fused": _ratio(
                student_fused_test["ats"]["opt_f1"]["macro_f1"],
                t_at["temp_scaled_opt_f1"]["macro_f1"],
            ),
        }

    # 5. Export meta_model.json and reliability diagrams
    save_json_report(meta_model_spec, args.meta_model_out)
    plot_reliability_diagram(
        student_fused_test["emscad"]["thr_05"]["reliability_bins"],
        title="Student MiniLM-L6-v2 — EMSCAD Scam Test Reliability (Late Fusion Calibrated)",
        output_path=args.emscad_plot,
        ece=student_fused_test["emscad"]["thr_05"]["ece"],
        brier=student_fused_test["emscad"]["thr_05"]["brier_score"],
    )
    plot_reliability_diagram(
        student_fused_test["ats"]["thr_05"]["reliability_bins"],
        title="Student MiniLM-L6-v2 — ATS Ghost Test Reliability (Late Fusion Calibrated)",
        output_path=args.ats_plot,
        ece=student_fused_test["ats"]["thr_05"]["ece"],
        brier=student_fused_test["ats"]["thr_05"]["brier_score"],
    )

    wall_clock_times: dict[str, Any] = {
        "teacher_seconds": teacher["wall_clock_seconds"] if teacher else None,
        "student_kd_seconds": (
            distill_meta["student_kd"]["wall_clock_seconds"]
            if distill_meta and distill_meta.get("student_kd")
            else None
        ),
        "student_no_kd_seconds": (
            distill_meta["student_no_kd"]["wall_clock_seconds"]
            if distill_meta and distill_meta.get("student_no_kd")
            else None
        ),
    }

    baseline_summary = None
    if baseline is not None:
        baseline_summary = {
            "emscad_test_uncal": baseline["tasks"]["emscad"]["metrics_test_uncalibrated"],
            "emscad_test_cal": baseline["tasks"]["emscad"]["metrics_test_calibrated"],
            "ats_test_uncal": baseline["tasks"]["ats"]["metrics_test_uncalibrated"],
            "ats_test_cal": baseline["tasks"]["ats"]["metrics_test_calibrated"],
        }

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "meta_model_path": str(args.meta_model_out),
        "reliability_plots": {
            "emscad": str(args.emscad_plot),
            "ats": str(args.ats_plot),
        },
        "split_invariants": split_meta["split_invariants"],
        "split_meta": split_meta,
        "feature_stats_train_only": feature_stats,
        "prior_overrides": prior_overrides,
        "baseline": baseline_summary,
        "teacher": (
            {
                "model_name": teacher["model_name"],
                "n_params": teacher["n_params"],
                "max_length": teacher["max_length"],
                "dtype": teacher["dtype"],
                "fallback_reason": teacher["fallback_reason"],
                "temperature": teacher["temperature"],
                "optimal_f1_threshold_cal": teacher["optimal_f1_threshold_cal"],
                "metrics_test": teacher["metrics_test"],
            }
            if teacher
            else None
        ),
        "student_no_kd": student_no_kd_summary,
        "student_kd_text_only": {
            "temperature": {"scam": t_scam, "ghost": t_ghost},
            "standalone_platt_raw_logits": {
                "scam": {"platt_a": platt_scam_a, "platt_b": platt_scam_b},
                "ghost": {"platt_a": platt_ghost_a, "platt_b": platt_ghost_b},
            },
            "optimal_f1_threshold_cal": {"scam": thr_scam_text, "ghost": thr_ghost_text},
            "optimal_f1_threshold_cal_platt": {
                "scam": thr_scam_text_platt,
                "ghost": thr_ghost_text_platt,
            },
            "metrics_test": student_text_only_test,
        },
        "student_kd_late_fusion_calibrated": {
            "scam_head_cal_diagnostics": scam_diag,
            "ghost_head_cal_diagnostics": ghost_diag,
            "metrics_test": student_fused_test,
        },
        "runtime_ablation_with_days_open": runtime_ablation,
        "kd_retention": kd_retention,
        "wall_clock_times": wall_clock_times,
        "feature_distribution_ats_cal": {
            col: {
                "mean": float(feats["cal"].loc[a_cal, col].mean()),
                "std": float(feats["cal"].loc[a_cal, col].std(ddof=0)),
            }
            for col in feats["cal"].columns
        },
    }
    report_path = save_json_report(report, args.report_out)

    print("\n=== FUSED META-MODEL TEST METRICS (NON-LEAKY) ===")
    em_f = student_fused_test["emscad"]
    at_f = student_fused_test["ats"]
    print(
        f"  EMSCAD @0.5: PR-AUC={em_f['thr_05']['pr_auc']:.4f} "
        f"ROC-AUC={em_f['thr_05']['roc_auc']:.4f} F1={em_f['thr_05']['macro_f1']:.4f} "
        f"Brier={em_f['thr_05']['brier_score']:.4f} ECE={em_f['thr_05']['ece']:.4f}"
    )
    print(f"  EMSCAD @opt({thr_scam_fused:.3f}): F1={em_f['opt_f1']['macro_f1']:.4f}")
    print(
        f"  ATS    @0.5: PR-AUC={at_f['thr_05']['pr_auc']:.4f} "
        f"ROC-AUC={at_f['thr_05']['roc_auc']:.4f} F1={at_f['thr_05']['macro_f1']:.4f} "
        f"Brier={at_f['thr_05']['brier_score']:.4f} ECE={at_f['thr_05']['ece']:.4f}"
    )
    print(f"  ATS    @opt({thr_ghost_fused:.3f}): F1={at_f['opt_f1']['macro_f1']:.4f}")
    print("  KD retention:", kd_retention)
    print(
        f"  Runtime ablation (days_open_log, TAUTOLOGICAL): "
        f"PR-AUC={runtime_ablation['metrics_test']['thr_05']['pr_auc']:.4f}"
    )
    print(f"Saved meta_model.json -> {args.meta_model_out}")
    print(f"Saved distillation.json -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
