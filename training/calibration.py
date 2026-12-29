"""Post-hoc calibration utilities fit strictly on the held-out calibration split."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import f1_score


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def _binary_nll_from_logits(logits: np.ndarray, y: np.ndarray) -> float:
    # Numerically stable BCE with logits: max(z, 0) - z*y + log(1 + exp(-|z|))
    loss = np.maximum(logits, 0.0) - logits * y + np.log1p(np.exp(-np.abs(logits)))
    return float(np.mean(loss))


def fit_temperature(
    logits_cal: ArrayLike,
    y_cal: ArrayLike,
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """Fit scalar temperature T > 0 minimizing binary NLL on held-out calibration logits."""
    z = np.asarray(logits_cal, dtype=np.float64)
    y = np.asarray(y_cal, dtype=np.float64)
    if z.ndim != 1 or y.ndim != 1 or z.shape != y.shape or z.size == 0:
        raise ValueError(f"Invalid shapes for fit_temperature: logits={z.shape}, y={y.shape}")
    if np.unique(y).size < 2:
        raise ValueError("y_cal must contain both classes 0 and 1")

    res = minimize_scalar(
        lambda t: _binary_nll_from_logits(z / t, y),
        bounds=bounds,
        method="bounded",
    )
    return float(np.clip(res.x, bounds[0], bounds[1]))


def fit_platt_on_logits(
    linear_scores_cal: ArrayLike,
    y_cal: ArrayLike,
    *,
    l2_reg: float = 1e-3,
    a_bounds: tuple[float, float] = (1e-4, 50.0),
    b_bounds: tuple[float, float] = (-20.0, 20.0),
) -> tuple[float, float]:
    """Fit monotonic Platt scaling (platt_a > 0, platt_b) minimizing regularized binary NLL."""
    s = np.asarray(linear_scores_cal, dtype=np.float64)
    y = np.asarray(y_cal, dtype=np.float64)
    if s.ndim != 1 or y.ndim != 1 or s.shape != y.shape or s.size == 0:
        raise ValueError(f"Invalid shapes for fit_platt_on_logits: s={s.shape}, y={y.shape}")
    if np.unique(y).size < 2:
        raise ValueError("y_cal must contain both classes 0 and 1")

    n = float(len(y))

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        z = a * s + b
        p = _sigmoid(z)
        nll = _binary_nll_from_logits(z, y) + 0.5 * l2_reg * ((a - 1.0) ** 2 + b**2) / n
        diff = (p - y) / n
        grad_a = float(np.dot(diff, s) + l2_reg * (a - 1.0) / n)
        grad_b = float(np.sum(diff) + l2_reg * b / n)
        return nll, np.array([grad_a, grad_b], dtype=np.float64)

    res = minimize(
        obj_and_grad,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[a_bounds, b_bounds],
    )
    platt_a = float(np.clip(res.x[0], a_bounds[0], a_bounds[1]))
    platt_b = float(np.clip(res.x[1], b_bounds[0], b_bounds[1]))
    return platt_a, platt_b


def find_optimal_f1_threshold(
    y_cal: ArrayLike,
    probs_cal: ArrayLike,
    *,
    n_grid: int = 181,
) -> float:
    """Grid-search macro-F1 optimal decision threshold strictly on the calibration split."""
    y = np.asarray(y_cal, dtype=np.int64)
    p = np.clip(np.asarray(probs_cal, dtype=np.float64), 0.0, 1.0)
    if y.shape != p.shape or y.size == 0:
        raise ValueError(f"Invalid shapes for find_optimal_f1_threshold: y={y.shape}, p={p.shape}")

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.05, 0.95, n_grid):
        preds = (p >= thr).astype(np.int64)
        score = float(f1_score(y, preds, average="macro", zero_division=0))
        if score > best_f1 + 1e-12:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 4)


def sigmoid_np(x: ArrayLike) -> np.ndarray:
    """Numerically stable NumPy sigmoid."""
    return _sigmoid(np.asarray(x, dtype=np.float64))
