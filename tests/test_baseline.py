"""Integration tests for end-to-end baseline execution and generated report artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from training.baseline import LEAKY_ATS_COLUMNS, train_tfidf_lgbm_baseline

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_REPORT_PATH = REPO_ROOT / "eval" / "reports" / "baseline.json"

pytestmark = pytest.mark.integration


def _make_split_frames(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    def _build(n: int, offset: int) -> pd.DataFrame:
        rows = []
        for i in range(n):
            y = int(rng.random() < 0.45)
            title = "Easy money urgent hiring now" if y else "Senior Software Engineer"
            desc = (
                "No experience required work from home wire transfer bonus."
                if y
                else "Build Python microservices, code review, and cloud infrastructure."
            )
            rows.append(
                {
                    "company": f"Co_{offset}_{i}",
                    "title": title,
                    "description_text": desc,
                    "description_len": len(desc),
                    "has_compensation": not bool(y),
                    "remote": bool(y),
                    "boilerplate_ratio": 0.7 if y else 0.1,
                    "title_vagueness": 0.9 if y else 0.1,
                    "target": y,
                }
            )
        return pd.DataFrame(rows)

    return _build(60, 0), _build(30, 1), _build(30, 2)


def test_train_tfidf_lgbm_baseline_smoke_and_plot(tmp_path: Path) -> None:
    train_df, cal_df, test_df = _make_split_frames()
    plot_path = tmp_path / "reliability.png"
    feats = [
        "description_len",
        "has_compensation",
        "remote",
        "boilerplate_ratio",
        "title_vagueness",
    ]

    result = train_tfidf_lgbm_baseline(
        train_df,
        cal_df,
        test_df,
        target_col="target",
        numeric_features=feats,
        task_name="smoke-test",
        reliability_plot_path=plot_path,
        min_df=1,
        seed=42,
    )

    assert result["features"]["tfidf"]["fit_on"] == "train"
    assert result["calibrator"]["fit_on"] == "cal"
    assert plot_path.exists()
    assert plot_path.stat().st_size > 1_000

    for key in ("metrics_test_uncalibrated", "metrics_test_calibrated"):
        m = result[key]
        assert len(m["reliability_bins"]) == 10
        assert m["n_samples"] == len(test_df)
        for metric_name in ("pr_auc", "roc_auc", "macro_f1", "brier_score", "ece"):
            val = m[metric_name]
            assert val is not None
            assert math.isfinite(val)
            assert 0.0 <= val <= 1.0


@pytest.mark.skipif(not BASELINE_REPORT_PATH.exists(), reason="baseline.json not generated")
def test_real_baseline_report_schema_and_calibration_invariants() -> None:
    report = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
    assert "generated_at" in report
    assert "seed" in report
    assert "tasks" in report
    assert "emscad" in report["tasks"]
    assert "ats" in report["tasks"]

    for task_key in ("emscad", "ats"):
        task = report["tasks"][task_key]
        assert task.get("status") != "skipped", f"Task {task_key} unexpectedly skipped"

        uncal = task["metrics_test_uncalibrated"]
        cal = task["metrics_test_calibrated"]
        assert uncal["n_samples"] == cal["n_samples"] > 0

        for m in (uncal, cal):
            assert len(m["reliability_bins"]) == 10
            for metric_name in ("pr_auc", "roc_auc", "macro_f1", "brier_score", "ece"):
                val = m[metric_name]
                assert val is not None, f"{task_key}.{metric_name} is None"
                assert math.isfinite(val), f"{task_key}.{metric_name} not finite: {val}"
                assert 0.0 <= val <= 1.0, f"{task_key}.{metric_name} out of [0,1]: {val}"

        # Platt scaling is strictly monotonic when coef > 0 and preserves AUC metrics.
        assert cal["roc_auc"] == pytest.approx(uncal["roc_auc"], abs=1e-9)
        assert cal["pr_auc"] == pytest.approx(uncal["pr_auc"], abs=1e-9)

        plot_rel = task["reliability_plot_path"]
        assert plot_rel is not None
        plot_path = Path(plot_rel)
        if not plot_path.is_absolute():
            plot_path = REPO_ROOT / plot_path
        assert plot_path.exists(), f"Missing reliability plot: {plot_path}"
        assert plot_path.stat().st_size > 1_000, f"Empty reliability plot: {plot_path}"

    ats_extra = report["tasks"]["ats"]["extra_info"]
    excluded = set(ats_extra["excluded_leaky_columns"])
    assert LEAKY_ATS_COLUMNS.issubset(excluded)
    if ats_extra.get("is_single_snapshot"):
        assert ats_extra.get("split_caveat")
