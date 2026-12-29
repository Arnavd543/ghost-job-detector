"""Calibration, classification metrics, reliability plots, and report serialization."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)


def _as_1d_float(values: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional; got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_binary_labels(values: ArrayLike, name: str = "y_true") -> np.ndarray:
    arr = _as_1d_float(values, name)
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError(f"{name} must contain only binary values 0 or 1")
    return arr.astype(np.int64)


def _to_logits(
    scores: ArrayLike,
    *,
    is_probability: bool,
    eps: float = 1e-6,
) -> np.ndarray:
    arr = _as_1d_float(scores, "raw_scores")
    if is_probability:
        clipped = np.clip(arr, eps, 1.0 - eps)
        return np.asarray(logit(clipped), dtype=np.float64)
    return arr


def compute_ece(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float | int]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}")

    labels = _as_binary_labels(y_true, "y_true")
    probs = np.clip(_as_1d_float(y_prob, "y_prob"), 0.0, 1.0)
    if labels.shape != probs.shape:
        raise ValueError(f"Shape mismatch: y_true={labels.shape}, y_prob={probs.shape}")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    n_total = float(labels.size)
    ece = 0.0

    for i in range(n_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        mask = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(probs[mask].mean())
            avg_acc = float(labels[mask].mean())
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_total) * gap
        else:
            avg_conf = 0.0
            avg_acc = 0.0
            gap = 0.0

        bins.append(
            {
                "bin_lower": round(lo, 6),
                "bin_upper": round(hi, 6),
                "count": count,
                "avg_confidence": avg_conf,
                "avg_accuracy": avg_acc,
                "gap": gap,
            }
        )

    return float(ece), bins


def evaluate_binary_predictions(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Evaluate binary classification quality and probability calibration."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0, 1]; got {threshold}")

    labels = _as_binary_labels(y_true, "y_true")
    probs = np.clip(_as_1d_float(y_prob, "y_prob"), 0.0, 1.0)
    if labels.shape != probs.shape:
        raise ValueError(f"Shape mismatch: y_true={labels.shape}, y_prob={probs.shape}")

    preds = (probs >= threshold).astype(np.int64)
    has_both_classes = np.unique(labels).size == 2

    pr_auc: float | None = (
        float(average_precision_score(labels, probs)) if has_both_classes else None
    )
    roc_auc: float | None = float(roc_auc_score(labels, probs)) if has_both_classes else None
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    brier = float(brier_score_loss(labels, probs))
    ece, bins = compute_ece(labels, probs, n_bins=n_bins)

    n_samples = int(labels.size)
    n_positive = int(labels.sum())

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "macro_f1": macro_f1,
        "brier_score": brier,
        "ece": ece,
        "positive_rate": float(n_positive / n_samples),
        "n_samples": n_samples,
        "n_positive": n_positive,
        "threshold": float(threshold),
        "reliability_bins": bins,
    }


def fit_platt_scaler(
    raw_scores_cal: ArrayLike,
    y_cal: ArrayLike,
    *,
    is_probability: bool | None = None,
    eps: float = 1e-6,
) -> LogisticRegression:
    """Fit Platt scaling strictly on a held-out calibration split.

    Accepts either probabilities in ``[0, 1]`` (converted via clipped logit) or raw
    logits. When ``is_probability`` is ``None``, probabilities are inferred when all
    calibration scores lie in ``[0, 1]``, and the choice is stored on the fitted
    scaler for consistent reuse in :func:`apply_platt_scaler`.
    """
    arr = _as_1d_float(raw_scores_cal, "raw_scores_cal")
    labels = _as_binary_labels(y_cal, "y_cal")
    if arr.shape != labels.shape:
        raise ValueError(f"Shape mismatch: raw_scores_cal={arr.shape}, y_cal={labels.shape}")
    if np.unique(labels).size < 2:
        raise ValueError("y_cal must contain both classes 0 and 1 to fit Platt scaling")

    inferred_prob = (
        bool(np.all((arr >= 0.0) & (arr <= 1.0))) if is_probability is None else is_probability
    )
    logits = _to_logits(arr, is_probability=inferred_prob, eps=eps)

    scaler = LogisticRegression(C=1.0, solver="lbfgs")
    scaler.fit(logits.reshape(-1, 1), labels)
    scaler._platt_is_probability = inferred_prob  # type: ignore[attr-defined]
    scaler._platt_eps = eps  # type: ignore[attr-defined]
    return scaler


def apply_platt_scaler(
    scaler: LogisticRegression,
    raw_scores: ArrayLike,
    *,
    is_probability: bool | None = None,
    eps: float | None = None,
) -> np.ndarray:
    """Apply a fitted Platt scaler and return calibrated probabilities in ``[0, 1]``."""
    resolved_prob = (
        bool(getattr(scaler, "_platt_is_probability", False))
        if is_probability is None
        else is_probability
    )
    resolved_eps = float(getattr(scaler, "_platt_eps", 1e-6)) if eps is None else eps
    logits = _to_logits(raw_scores, is_probability=resolved_prob, eps=resolved_eps)
    return np.asarray(scaler.predict_proba(logits.reshape(-1, 1))[:, 1], dtype=np.float64)


def plot_reliability_diagram(
    bins: list[dict[str, float | int]],
    title: str,
    output_path: str | Path,
    ece: float | None = None,
    brier: float | None = None,
) -> Path:
    """Save a two-panel reliability diagram (accuracy vs confidence + bin counts)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    centers = np.array([(float(b["bin_lower"]) + float(b["bin_upper"])) / 2.0 for b in bins])
    widths = np.array([float(b["bin_upper"]) - float(b["bin_lower"]) for b in bins])
    accs = np.array([float(b["avg_accuracy"]) for b in bins])
    confs = np.array([float(b["avg_confidence"]) for b in bins])
    counts = np.array([int(b["count"]) for b in bins])

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(6.5, 6.2),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )

    ax_top.plot([0, 1], [0, 1], linestyle="--", color="#4b5563", linewidth=1.2, label="Perfect")
    non_empty = counts > 0
    if np.any(non_empty):
        ax_top.bar(
            centers[non_empty],
            accs[non_empty],
            width=widths[non_empty] * 0.88,
            color="#2563eb",
            alpha=0.80,
            edgecolor="#1e3a8a",
            linewidth=0.8,
            label="Empirical accuracy",
        )
        ax_top.scatter(
            confs[non_empty],
            accs[non_empty],
            color="#dc2626",
            s=22,
            zorder=4,
            label="Bin mean conf.",
        )

    annotation_lines: list[str] = []
    if ece is not None:
        annotation_lines.append(f"ECE = {ece:.4f}")
    if brier is not None:
        annotation_lines.append(f"Brier = {brier:.4f}")
    if annotation_lines:
        ax_top.text(
            0.03,
            0.95,
            "\n".join(annotation_lines),
            transform=ax_top.transAxes,
            va="top",
            ha="left",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    ax_top.set_ylim(0.0, 1.0)
    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_ylabel("Empirical Positive Rate")
    ax_top.set_title(title)
    ax_top.grid(axis="y", linestyle=":", alpha=0.5)
    ax_top.legend(loc="lower right", fontsize=8.5)

    ax_bot.bar(
        centers,
        counts,
        width=widths * 0.88,
        color="#64748b",
        alpha=0.85,
        edgecolor="#334155",
        linewidth=0.6,
    )
    ax_bot.set_xlabel("Predicted Probability")
    ax_bot.set_ylabel("Count")
    ax_bot.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Write a JSON evaluation report to disk, creating parent directories if needed."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=_json_default)
        fh.write("\n")
    return out
