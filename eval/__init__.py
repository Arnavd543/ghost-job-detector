"""Evaluation metrics, calibration routines, reliability diagrams, and report writers."""

from eval.metrics import (
    apply_platt_scaler,
    compute_ece,
    evaluate_binary_predictions,
    fit_platt_scaler,
    plot_reliability_diagram,
    save_json_report,
)

__all__ = [
    "apply_platt_scaler",
    "compute_ece",
    "evaluate_binary_predictions",
    "fit_platt_scaler",
    "plot_reliability_diagram",
    "save_json_report",
]
