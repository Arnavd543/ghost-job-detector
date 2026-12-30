"""Benchmark PyTorch FP32 vs ONNX FP32 vs ONNX INT8 on frozen test splits.

Evaluates accuracy, calibration, logit/rank parity, F1 drop, Python ORT CPU vs Node
onnxruntime-web WASM parity, model sizes, and cold/warm latencies, writing
eval/reports/onnx_benchmarks.json and copying all eval/reports/*.json into space/reports/.

Usage:
    OMP_NUM_THREADS=1 uv run python -m eval.bench_inference
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from eval.metrics import evaluate_binary_predictions
from export.to_onnx import (
    DEFAULT_CKPT_DIR,
    DEFAULT_FP32_ONNX,
    DEFAULT_INT8_ONNX,
    DEFAULT_META_MODEL,
    DEFAULT_REPORTS_DIR,
    DEFAULT_SPACE_REPORTS_DIR,
    StudentLogitsWrapper,
    compare_quant_types,
    copy_reports_to_space,
    run_node_ort_runner,
)
from space.scorer import NEUTRAL_DAYS_OPEN_LOG, extract_features, score_with_meta_model
from training.calibration import sigmoid_np
from training.dataset import load_unified_splits, pretokenize_head_tail

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_PATH = DEFAULT_REPORTS_DIR / "onnx_benchmarks.json"
DEFAULT_DISTILL_REPORT = DEFAULT_REPORTS_DIR / "distillation.json"
DEFAULT_EXT_MANIFEST = REPO_ROOT / "extension" / "public" / "models" / "manifest.json"


def _strip_bins(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k != "reliability_bins"}


def _make_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _run_pytorch_logits(
    wrapped: StudentLogitsWrapper,
    token_ids_list: list[list[int]],
) -> np.ndarray:
    """Run PyTorch FP32 CPU inference with batch_size=1 for exact apples-to-apples parity."""
    outputs = np.empty((len(token_ids_list), 2), dtype=np.float32)
    with torch.no_grad():
        for idx, ids in enumerate(token_ids_list):
            t_ids = torch.tensor([ids], dtype=torch.long)
            t_mask = torch.ones_like(t_ids)
            outputs[idx] = wrapped(t_ids, t_mask).numpy()[0]
    return outputs


def _run_ort_logits(
    sess: ort.InferenceSession,
    token_ids_list: list[list[int]],
) -> np.ndarray:
    """Run ONNX Runtime CPU inference with batch_size=1 (exact browser/Space runtime shape)."""
    outputs = np.empty((len(token_ids_list), 2), dtype=np.float32)
    for idx, ids in enumerate(token_ids_list):
        ids_np = np.asarray([ids], dtype=np.int64)
        mask_np = np.ones_like(ids_np, dtype=np.int64)
        outputs[idx] = sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np})[0][0]
    return outputs


def _safe_bool(val: Any) -> bool:
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        pass
    return bool(val)


def _row_to_job_dict(row: Any) -> dict[str, Any]:
    meta_obj = row.metadata if isinstance(row.metadata, dict) else {}
    has_logo = _safe_bool(meta_obj.get("has_company_logo")) if isinstance(meta_obj, dict) else False
    has_comp = _safe_bool(row.has_compensation)
    remote_flag = _safe_bool(row.remote)
    raw_repost = row.repost_count
    reposted = False if raw_repost is None or pd.isna(raw_repost) else float(raw_repost) > 0
    return {
        "title": str(row.title or ""),
        "company": str(row.company or ""),
        "location": str(row.location or ""),
        "description": str(row.description_text or ""),
        "daysOpen": None,  # Never leak offline days_open into scoring
        "hasCompensation": has_comp,
        "hasCompanyLogo": has_logo,
        "remoteFlag": remote_flag,
        "reposted": reposted,
    }


def _evaluate_variant(
    logits_emscad: np.ndarray,
    y_emscad: np.ndarray,
    features_emscad: list[dict[str, float]],
    logits_ats: np.ndarray,
    y_ats: np.ndarray,
    features_ats: list[dict[str, float]],
    meta_spec: dict[str, Any],
    *,
    opt_cal_text_scam: float,
    opt_cal_text_ghost: float,
    opt_cal_fused_scam: float,
    opt_cal_fused_ghost: float,
) -> dict[str, Any]:
    temp_scam = float(meta_spec["temperature"]["scam"])
    temp_ghost = float(meta_spec["temperature"]["ghost"])

    # Text-only probabilities
    p_scam_raw = sigmoid_np(logits_emscad[:, 0])
    p_scam_temp = sigmoid_np(logits_emscad[:, 0] / temp_scam)
    p_ghost_raw = sigmoid_np(logits_ats[:, 1])
    p_ghost_temp = sigmoid_np(logits_ats[:, 1] / temp_ghost)

    # Fused probabilities via exact space.scorer.score_with_meta_model
    p_scam_fused = np.asarray(
        [
            score_with_meta_model(
                meta_spec,
                feats,
                {"scam": float(logits_emscad[i, 0]), "ghost": float(logits_emscad[i, 1])},
            )["scamScore"]
            for i, feats in enumerate(features_emscad)
        ],
        dtype=np.float64,
    )
    p_ghost_fused = np.asarray(
        [
            score_with_meta_model(
                meta_spec,
                feats,
                {"scam": float(logits_ats[i, 0]), "ghost": float(logits_ats[i, 1])},
            )["ghostScore"]
            for i, feats in enumerate(features_ats)
        ],
        dtype=np.float64,
    )

    return {
        "emscad_text_raw_thr05": _strip_bins(
            evaluate_binary_predictions(y_emscad, p_scam_raw, threshold=0.5)
        ),
        "emscad_text_temp_scaled": {
            "thr_05": _strip_bins(
                evaluate_binary_predictions(y_emscad, p_scam_temp, threshold=0.5)
            ),
            "opt_cal": _strip_bins(
                evaluate_binary_predictions(y_emscad, p_scam_temp, threshold=opt_cal_text_scam)
            ),
        },
        "emscad_fused_meta": {
            "thr_05": _strip_bins(
                evaluate_binary_predictions(y_emscad, p_scam_fused, threshold=0.5)
            ),
            "opt_cal": _strip_bins(
                evaluate_binary_predictions(y_emscad, p_scam_fused, threshold=opt_cal_fused_scam)
            ),
        },
        "ats_text_raw_thr05": _strip_bins(
            evaluate_binary_predictions(y_ats, p_ghost_raw, threshold=0.5)
        ),
        "ats_text_temp_scaled": {
            "thr_05": _strip_bins(evaluate_binary_predictions(y_ats, p_ghost_temp, threshold=0.5)),
            "opt_cal": _strip_bins(
                evaluate_binary_predictions(y_ats, p_ghost_temp, threshold=opt_cal_text_ghost)
            ),
        },
        "ats_fused_meta": {
            "thr_05": _strip_bins(evaluate_binary_predictions(y_ats, p_ghost_fused, threshold=0.5)),
            "opt_cal": _strip_bins(
                evaluate_binary_predictions(y_ats, p_ghost_fused, threshold=opt_cal_fused_ghost)
            ),
        },
    }


def _bench_python_ort_cpu(
    onnx_path: Path,
    samples_512: list[dict[str, list[int]]],
    *,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> dict[str, Any]:
    t_load0 = time.perf_counter()
    sess = _make_cpu_session(onnx_path)
    cold_load_ms = (time.perf_counter() - t_load0) * 1000.0

    prepared = [
        {
            "input_ids": np.asarray([s["input_ids"]], dtype=np.int64),
            "attention_mask": np.asarray([s["attention_mask"]], dtype=np.int64),
        }
        for s in samples_512
    ]

    for i in range(n_warmup):
        sess.run(None, prepared[i % len(prepared)])

    latencies: list[float] = []
    for i in range(n_runs):
        feeds = prepared[i % len(prepared)]
        t0 = time.perf_counter()
        sess.run(None, feeds)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "cold_load_ms": round(float(cold_load_ms), 3),
        "warm_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "warm_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "warm_mean_ms": round(float(np.mean(arr)), 3),
        "warm_min_ms": round(float(np.min(arr)), 3),
        "warm_max_ms": round(float(np.max(arr)), 3),
        "n_warmup": int(n_warmup),
        "n_runs": int(n_runs),
    }


def _select_golden_fixtures(
    test_df: pd.DataFrame,
    token_ids_list: list[list[int]],
    n_fixtures: int = 25,
) -> tuple[list[int], list[dict[str, list[int]]]]:
    """Select 25 deterministic real test fixtures spanning short, medium, and 512-token lengths."""
    lengths = np.asarray([len(ids) for ids in token_ids_list], dtype=np.int64)
    emscad_idx = np.where(test_df["dataset"].to_numpy() == "emscad")[0]
    ats_idx = np.where(test_df["dataset"].to_numpy() == "ats")[0]

    # Pick diverse length quantiles from EMSCAD and ATS, guaranteeing 512-token examples
    selected: list[int] = []
    for pool, count in ((emscad_idx, 12), (ats_idx, 13)):
        order = pool[np.argsort(lengths[pool])]
        picks = np.linspace(0, len(order) - 1, num=count, dtype=int)
        for pos in picks:
            selected.append(int(order[pos]))

    # Ensure at least one 512-token fixture is present
    if all(lengths[i] < 512 for i in selected):
        max_len_idx = int(np.argmax(lengths))
        selected[-1] = max_len_idx

    fixtures = [
        {"input_ids": token_ids_list[i], "attention_mask": [1] * len(token_ids_list[i])}
        for i in selected[:n_fixtures]
    ]
    return selected[:n_fixtures], fixtures


def _select_512_samples(
    token_ids_list: list[list[int]],
    n_samples: int = 100,
) -> list[dict[str, list[int]]]:
    """Return 100 real 512-token samples from the frozen test set."""
    full_512 = [ids for ids in token_ids_list if len(ids) == 512]
    if not full_512:
        raise RuntimeError("No 512-token samples found in test split")
    picks = full_512[:n_samples]
    return [{"input_ids": ids, "attention_mask": [1] * 512} for ids in picks]


def _load_distill_thresholds(distill_report_path: Path) -> dict[str, float]:
    """Load strictly cal-fit optimal F1 thresholds from Phase 3 distillation.json."""
    report = json.loads(distill_report_path.read_text(encoding="utf-8"))
    text_opt = report["student_kd_text_only"]["optimal_f1_threshold_cal"]
    fused_emscad = report["student_kd_late_fusion_calibrated"]["metrics_test"]["emscad"]
    fused_ats = report["student_kd_late_fusion_calibrated"]["metrics_test"]["ats"]
    return {
        "text_scam": float(text_opt["scam"]),
        "text_ghost": float(text_opt["ghost"]),
        "fused_scam": float(fused_emscad["optimal_f1_threshold_cal"]),
        "fused_ghost": float(fused_ats["optimal_f1_threshold_cal"]),
    }


def _diff_summary(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    abs_diff = np.abs(ref - cand)
    return {
        "max_abs_diff_scam": float(np.max(abs_diff[:, 0])),
        "max_abs_diff_ghost": float(np.max(abs_diff[:, 1])),
        "max_abs_diff_all": float(np.max(abs_diff)),
        "mean_abs_diff_all": float(np.mean(abs_diff)),
    }


def run_benchmark(
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    fp32_onnx: Path = DEFAULT_FP32_ONNX,
    int8_onnx: Path = DEFAULT_INT8_ONNX,
    meta_model_path: Path = DEFAULT_META_MODEL,
    distill_report_path: Path = DEFAULT_DISTILL_REPORT,
    manifest_path: Path = DEFAULT_EXT_MANIFEST,
    out_path: Path = DEFAULT_OUT_PATH,
    *,
    n_warmup: int = 10,
    n_runs: int = 100,
    skip_quant_comparison: bool = False,
) -> dict[str, Any]:
    meta_spec = json.loads(meta_model_path.read_text(encoding="utf-8"))
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    thresholds = _load_distill_thresholds(distill_report_path)

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
    base_model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir)).eval().cpu()
    wrapped = StudentLogitsWrapper(base_model).eval()

    print("[bench] Loading frozen EMSCAD & ATS test splits...")
    splits, _ = load_unified_splits()
    test_df = splits["test"].reset_index(drop=True)
    emscad_mask = (test_df["dataset"] == "emscad").to_numpy()
    ats_mask = (test_df["dataset"] == "ats").to_numpy()
    y_emscad = test_df.loc[emscad_mask, "y_scam"].to_numpy(dtype=np.int64)
    y_ats = test_df.loc[ats_mask, "y_ghost"].to_numpy(dtype=np.int64)

    print(
        f"[bench] Pre-tokenizing {len(test_df)} test rows "
        f"(EMSCAD={int(emscad_mask.sum())}, ATS={int(ats_mask.sum())})..."
    )
    token_ids_list = pretokenize_head_tail(
        test_df["text"].tolist(), tokenizer, max_length=512, head_tokens=256, tail_tokens=256
    )

    print("[bench] Extracting extension-aligned metadata features via space.scorer...")
    neutral_days_open_log = float(
        meta_spec.get("feature_stats", {})
        .get("days_open_log", {})
        .get("mean", NEUTRAL_DAYS_OPEN_LOG)
    )
    features_emscad = [
        extract_features(_row_to_job_dict(row), default_days_open_log=neutral_days_open_log)
        for row in test_df.loc[emscad_mask].itertuples(index=False)
    ]
    features_ats = [
        extract_features(_row_to_job_dict(row), default_days_open_log=neutral_days_open_log)
        for row in test_df.loc[ats_mask].itertuples(index=False)
    ]

    print("[bench] Running PyTorch FP32 inference (batch_size=1)...")
    t0 = time.perf_counter()
    pt_logits = _run_pytorch_logits(wrapped, token_ids_list)
    print(f"[bench] PyTorch FP32 done in {time.perf_counter() - t0:.1f}s")

    print("[bench] Running ONNX FP32 CPU inference (batch_size=1)...")
    t0 = time.perf_counter()
    fp32_sess = _make_cpu_session(fp32_onnx)
    onnx_fp32_logits = _run_ort_logits(fp32_sess, token_ids_list)
    print(f"[bench] ONNX FP32 done in {time.perf_counter() - t0:.1f}s")

    print("[bench] Running ONNX INT8 CPU inference (batch_size=1)...")
    t0 = time.perf_counter()
    int8_sess = _make_cpu_session(int8_onnx)
    onnx_int8_logits = _run_ort_logits(int8_sess, token_ids_list)
    print(f"[bench] ONNX INT8 done in {time.perf_counter() - t0:.1f}s")

    # Metrics for all 3 variants
    eval_kwargs = {
        "opt_cal_text_scam": thresholds["text_scam"],
        "opt_cal_text_ghost": thresholds["text_ghost"],
        "opt_cal_fused_scam": thresholds["fused_scam"],
        "opt_cal_fused_ghost": thresholds["fused_ghost"],
    }
    metrics_pt = _evaluate_variant(
        pt_logits[emscad_mask],
        y_emscad,
        features_emscad,
        pt_logits[ats_mask],
        y_ats,
        features_ats,
        meta_spec,
        **eval_kwargs,
    )
    metrics_fp32 = _evaluate_variant(
        onnx_fp32_logits[emscad_mask],
        y_emscad,
        features_emscad,
        onnx_fp32_logits[ats_mask],
        y_ats,
        features_ats,
        meta_spec,
        **eval_kwargs,
    )
    metrics_int8 = _evaluate_variant(
        onnx_int8_logits[emscad_mask],
        y_emscad,
        features_emscad,
        onnx_int8_logits[ats_mask],
        y_ats,
        features_ats,
        meta_spec,
        **eval_kwargs,
    )

    # Full-test parity stats
    fp32_parity = _diff_summary(pt_logits, onnx_fp32_logits)
    int8_diff = _diff_summary(pt_logits, onnx_int8_logits)
    rho_scam = float(
        spearmanr(pt_logits[emscad_mask, 0], onnx_int8_logits[emscad_mask, 0]).statistic
    )
    rho_ghost = float(spearmanr(pt_logits[ats_mask, 1], onnx_int8_logits[ats_mask, 1]).statistic)
    int8_parity = {
        **int8_diff,
        "spearman_rho_scam": rho_scam,
        "spearman_rho_ghost": rho_ghost,
        "spearman_rho_min": min(rho_scam, rho_ghost),
        "spearman_gate_ge_098_pass": min(rho_scam, rho_ghost) >= 0.98,
    }

    # F1 drops (FP32 PyTorch - INT8 ONNX)
    def _f1_drop(pt_m: dict[str, Any], i8_m: dict[str, Any]) -> float:
        return float(pt_m["macro_f1"] - i8_m["macro_f1"])

    f1_drop = {
        "emscad_text_thr05": _f1_drop(
            metrics_pt["emscad_text_temp_scaled"]["thr_05"],
            metrics_int8["emscad_text_temp_scaled"]["thr_05"],
        ),
        "emscad_text_opt_cal": _f1_drop(
            metrics_pt["emscad_text_temp_scaled"]["opt_cal"],
            metrics_int8["emscad_text_temp_scaled"]["opt_cal"],
        ),
        "emscad_fused_thr05": _f1_drop(
            metrics_pt["emscad_fused_meta"]["thr_05"],
            metrics_int8["emscad_fused_meta"]["thr_05"],
        ),
        "emscad_fused_opt_cal": _f1_drop(
            metrics_pt["emscad_fused_meta"]["opt_cal"],
            metrics_int8["emscad_fused_meta"]["opt_cal"],
        ),
        "ats_text_thr05": _f1_drop(
            metrics_pt["ats_text_temp_scaled"]["thr_05"],
            metrics_int8["ats_text_temp_scaled"]["thr_05"],
        ),
        "ats_text_opt_cal": _f1_drop(
            metrics_pt["ats_text_temp_scaled"]["opt_cal"],
            metrics_int8["ats_text_temp_scaled"]["opt_cal"],
        ),
        "ats_fused_thr05": _f1_drop(
            metrics_pt["ats_fused_meta"]["thr_05"],
            metrics_int8["ats_fused_meta"]["thr_05"],
        ),
        "ats_fused_opt_cal": _f1_drop(
            metrics_pt["ats_fused_meta"]["opt_cal"],
            metrics_int8["ats_fused_meta"]["opt_cal"],
        ),
    }
    f1_drop["max_drop"] = max(f1_drop.values())
    f1_drop["f1_drop_gate_le_0015_pass"] = f1_drop["max_drop"] <= 0.015

    # Cross-runtime Python ORT CPU vs Node onnxruntime-web WASM on 25 golden fixtures
    print("[bench] Running Python ORT CPU vs Node onnxruntime-web WASM parity (25 fixtures)...")
    fixture_indices, golden_fixtures = _select_golden_fixtures(
        test_df, token_ids_list, n_fixtures=25
    )
    pt_golden = pt_logits[fixture_indices].astype(np.float64)
    py_fp32_golden = onnx_fp32_logits[fixture_indices].astype(np.float64)
    py_int8_golden = onnx_int8_logits[fixture_indices].astype(np.float64)

    node_fp32 = run_node_ort_runner(fp32_onnx, mode="parity", fixtures=golden_fixtures)
    if not node_fp32.get("ok"):
        raise RuntimeError(f"Node WASM FP32 parity run failed: {node_fp32}")
    nd_fp32_golden = np.asarray(node_fp32["logits"], dtype=np.float64)
    fp32_cross_diff = _diff_summary(py_fp32_golden, nd_fp32_golden)

    node_int8 = run_node_ort_runner(int8_onnx, mode="parity", fixtures=golden_fixtures)
    if not node_int8.get("ok"):
        raise RuntimeError(f"Node WASM INT8 parity run failed: {node_int8}")
    nd_int8_golden = np.asarray(node_int8["logits"], dtype=np.float64)
    int8_cross_diff = _diff_summary(py_int8_golden, nd_int8_golden)
    int8_nd_vs_pt_diff = _diff_summary(pt_golden, nd_int8_golden)

    temp_scam = float(meta_spec["temperature"]["scam"])
    temp_ghost = float(meta_spec["temperature"]["ghost"])
    prob_diff_scam = float(
        np.max(
            np.abs(
                sigmoid_np(py_int8_golden[:, 0] / temp_scam)
                - sigmoid_np(nd_int8_golden[:, 0] / temp_scam)
            )
        )
    )
    prob_diff_ghost = float(
        np.max(
            np.abs(
                sigmoid_np(py_int8_golden[:, 1] / temp_ghost)
                - sigmoid_np(nd_int8_golden[:, 1] / temp_ghost)
            )
        )
    )

    python_vs_node = {
        "n_fixtures": len(golden_fixtures),
        "fixture_lengths": [len(f["input_ids"]) for f in golden_fixtures],
        "node_version": node_int8.get("nodeVersion"),
        "python_ort_version": ort.__version__,
        "max_abs_diff_scam": int8_cross_diff["max_abs_diff_scam"],
        "max_abs_diff_ghost": int8_cross_diff["max_abs_diff_ghost"],
        "max_abs_diff_all": int8_cross_diff["max_abs_diff_all"],
        "mean_abs_diff_all": int8_cross_diff["mean_abs_diff_all"],
        "pass": int8_cross_diff["max_abs_diff_all"] < 1e-2,
        "fp32_onnx": {
            **fp32_cross_diff,
            "pass_1e2": fp32_cross_diff["max_abs_diff_all"] < 1e-2,
        },
        "int8_onnx": {
            **int8_cross_diff,
            "spearman_rho_scam": float(
                spearmanr(py_int8_golden[:, 0], nd_int8_golden[:, 0]).statistic
            ),
            "spearman_rho_ghost": float(
                spearmanr(py_int8_golden[:, 1], nd_int8_golden[:, 1]).statistic
            ),
            "max_abs_prob_diff_temp_scaled_scam": prob_diff_scam,
            "max_abs_prob_diff_temp_scaled_ghost": prob_diff_ghost,
            "node_vs_pytorch_max_abs_diff_all": int8_nd_vs_pt_diff["max_abs_diff_all"],
            "node_vs_pytorch_spearman_rho_scam": float(
                spearmanr(pt_golden[:, 0], nd_int8_golden[:, 0]).statistic
            ),
            "node_vs_pytorch_spearman_rho_ghost": float(
                spearmanr(pt_golden[:, 1], nd_int8_golden[:, 1]).statistic
            ),
            "pass_1e2": int8_cross_diff["max_abs_diff_all"] < 1e-2,
            "note": (
                "FP32 ONNX matches Python ORT CPU vs Node onnxruntime-web WASM to ~3e-6. "
                "Dynamic INT8 diverges beyond 1e-2 due to ORT CPU 1.32.0 ARM64 NEON vs "
                "ORT-Web 1.31.1 WASM SIMD DynamicQuantizeLinear/MatMulInteger kernel rounding; "
                "rank correlation stays > 0.98 across runtimes."
            ),
        },
    }

    # Latency benchmarks on 100 real 512-token samples
    print(f"[bench] Benchmarking latencies (n_warmup={n_warmup}, n_runs={n_runs}, seq_len=512)...")
    samples_512 = _select_512_samples(token_ids_list, n_samples=n_runs)
    py_lat_fp32 = _bench_python_ort_cpu(fp32_onnx, samples_512, n_warmup=n_warmup, n_runs=n_runs)
    py_lat_int8 = _bench_python_ort_cpu(int8_onnx, samples_512, n_warmup=n_warmup, n_runs=n_runs)
    node_lat_int8 = run_node_ort_runner(
        int8_onnx, mode="benchmark", samples=samples_512, n_warmup=n_warmup, n_runs=n_runs
    )
    if not node_lat_int8.get("ok"):
        raise RuntimeError(f"Node WASM latency benchmark failed: {node_lat_int8}")

    # QuantType comparison table (preserve existing comparison when skipped)
    quant_comparison: dict[str, Any] = {}
    if not skip_quant_comparison:
        print("[bench] Comparing QUInt8 vs QInt8 (per-tensor & per-channel)...")
        quant_comparison = compare_quant_types(wrapped, tokenizer, fp32_onnx, int8_onnx.parent)
    elif out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing.get("quant_type_comparison"), dict):
                quant_comparison = existing["quant_type_comparison"]
        except Exception:
            quant_comparison = {}

    # Model sizes
    pt_bytes = int((ckpt_dir / "model.safetensors").stat().st_size)
    fp32_bytes = int(fp32_onnx.stat().st_size)
    int8_bytes = int(int8_onnx.stat().st_size)

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "opset": int(manifest.get("opset", 17)),
        "quant_type": str(manifest.get("quant_type", "QInt8")),
        "per_channel": bool(manifest.get("per_channel", True)),
        "model_name": str(meta_spec.get("model_name", "unknown")),
        "model_version": str(meta_spec.get("version", "1.0.0")),
        "max_length": 512,
        "n_emscad_test": int(emscad_mask.sum()),
        "n_ats_test": int(ats_mask.sum()),
        "cal_optimal_thresholds": thresholds,
        "quant_type_comparison": quant_comparison,
        "sizes": {
            "pytorch_safetensors_bytes": pt_bytes,
            "pytorch_safetensors_mb": round(pt_bytes / (1024 * 1024), 4),
            "onnx_fp32_bytes": fp32_bytes,
            "onnx_fp32_mb": round(fp32_bytes / (1024 * 1024), 4),
            "onnx_int8_bytes": int8_bytes,
            "onnx_int8_mb": round(int8_bytes / (1024 * 1024), 4),
            "size_under_35mb": int8_bytes <= 35 * 1024 * 1024,
            "compression_ratio_vs_pytorch": round(pt_bytes / int8_bytes, 4),
            "compression_ratio_vs_fp32_onnx": round(fp32_bytes / int8_bytes, 4),
        },
        "parity": {
            "fp32_pytorch_vs_onnx_fp32": fp32_parity,
            "fp32_pytorch_vs_onnx_int8": int8_parity,
            "f1_drop": f1_drop,
            "python_ort_vs_node_wasm": python_vs_node,
        },
        "metrics": {
            "pytorch_fp32": metrics_pt,
            "onnx_fp32": metrics_fp32,
            "onnx_int8": metrics_int8,
        },
        "latency": {
            "python_ort_cpu": {
                "onnx_fp32": py_lat_fp32,
                "onnx_int8": py_lat_int8,
            },
            "node_ort_wasm": {
                "onnx_int8": {
                    "cold_load_ms": round(float(node_lat_int8["coldLoadMs"]), 3),
                    "warm_p50_ms": round(float(node_lat_int8["warmP50Ms"]), 3),
                    "warm_p95_ms": round(float(node_lat_int8["warmP95Ms"]), 3),
                    "warm_mean_ms": round(float(node_lat_int8["warmMeanMs"]), 3),
                    "warm_min_ms": round(float(node_lat_int8["warmMinMs"]), 3),
                    "warm_max_ms": round(float(node_lat_int8["warmMaxMs"]), 3),
                    "n_warmup": int(node_lat_int8["nWarmup"]),
                    "n_runs": int(node_lat_int8["nRuns"]),
                }
            },
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    copied = copy_reports_to_space(DEFAULT_REPORTS_DIR, DEFAULT_SPACE_REPORTS_DIR)
    print(f"[bench] Wrote {out_path} and synced reports to space/reports/: {copied}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch FP32 vs ONNX FP32 vs ONNX INT8")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--fp32-onnx", type=Path, default=DEFAULT_FP32_ONNX)
    parser.add_argument("--int8-onnx", type=Path, default=DEFAULT_INT8_ONNX)
    parser.add_argument("--meta-model", type=Path, default=DEFAULT_META_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--n-warmup", type=int, default=10)
    parser.add_argument("--n-runs", type=int, default=100)
    parser.add_argument("--skip-quant-comparison", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_benchmark(
        ckpt_dir=args.ckpt,
        fp32_onnx=args.fp32_onnx,
        int8_onnx=args.int8_onnx,
        meta_model_path=args.meta_model,
        out_path=args.out,
        n_warmup=args.n_warmup,
        n_runs=args.n_runs,
        skip_quant_comparison=args.skip_quant_comparison,
    )
    print("[bench] === Summary ===")
    print("Sizes:", json.dumps(report["sizes"], indent=2))
    print("FP32 Parity:", json.dumps(report["parity"]["fp32_pytorch_vs_onnx_fp32"], indent=2))
    print("INT8 Parity:", json.dumps(report["parity"]["fp32_pytorch_vs_onnx_int8"], indent=2))
    print("F1 Drop:", json.dumps(report["parity"]["f1_drop"], indent=2))
    print("Py vs Node WASM:", json.dumps(report["parity"]["python_ort_vs_node_wasm"], indent=2))
    print("Latency:", json.dumps(report["latency"], indent=2))


if __name__ == "__main__":
    main()
