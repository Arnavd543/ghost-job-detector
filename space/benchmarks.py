"""Dynamic loader for honest evaluation metrics from eval/reports/*.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def discover_reports_dir(reports_dir: Path | str | None = None) -> Path | None:
    """Locate reports directory: explicit path, space/reports, or repo eval/reports."""
    if reports_dir is not None:
        candidate = Path(reports_dir)
        return candidate if candidate.is_dir() else None

    here = Path(__file__).resolve().parent
    for candidate in (here / "reports", here.parent / "eval" / "reports"):
        if candidate.is_dir():
            return candidate
    return None


def _safe_load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _fmt_float(value: Any, digits: int = 4) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.{digits}f}"
    return "—"


def _fmt_test_n(metrics: dict[str, Any]) -> str:
    n_samples = metrics.get("n_samples")
    n_positive = metrics.get("n_positive")
    if isinstance(n_samples, (int, float)) and isinstance(n_positive, (int, float)):
        return f"{int(n_samples)} ({int(n_positive)} pos)"
    if isinstance(n_samples, (int, float)):
        return f"{int(n_samples)}"
    return "—"


def _row_from_metrics(
    label: str,
    task_label: str,
    metrics: dict[str, Any] | None,
    pending_label: str,
    split_mode: str = "—",
) -> dict[str, str]:
    if not isinstance(metrics, dict) or not metrics:
        return {
            "Model": label,
            "Task": task_label,
            "Status": pending_label,
            "PR-AUC": pending_label,
            "Macro-F1": pending_label,
            "ECE": pending_label,
            "Brier": pending_label,
            "Test N": "—",
            "Split Mode": "—",
        }
    return {
        "Model": label,
        "Task": task_label,
        "Status": "Verified",
        "PR-AUC": _fmt_float(metrics.get("pr_auc")),
        "Macro-F1": _fmt_float(metrics.get("macro_f1")),
        "ECE": _fmt_float(metrics.get("ece")),
        "Brier": _fmt_float(metrics.get("brier_score")),
        "Test N": _fmt_test_n(metrics),
        "Split Mode": split_mode,
    }


def _nested_dict(obj: Any, *keys: str) -> dict[str, Any] | None:
    cur: Any = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur if isinstance(cur, dict) else None


def load_benchmark_summary(reports_dir: Path | str | None = None) -> dict[str, Any]:
    """Load real benchmark rows and methodology caveats from JSON reports."""
    resolved = discover_reports_dir(reports_dir)
    baseline = _safe_load_json(resolved / "baseline.json") if resolved else None
    teacher = _safe_load_json(resolved / "teacher.json") if resolved else None
    distillation = _safe_load_json(resolved / "distillation.json") if resolved else None
    onnx_data = _safe_load_json(resolved / "onnx_benchmarks.json") if resolved else None

    emscad_base = _nested_dict(baseline, "tasks", "emscad")
    ats_base = _nested_dict(baseline, "tasks", "ats")
    emscad_split = str((emscad_base or {}).get("split_mode") or "—")
    ats_split = str((ats_base or {}).get("split_mode") or "—")

    teacher_model = str((teacher or {}).get("model_name") or "Teacher Encoder")
    teacher_emscad = _nested_dict(teacher, "metrics_test", "emscad", "temp_scaled_thr_05")
    teacher_ats = _nested_dict(teacher, "metrics_test", "ats", "temp_scaled_thr_05")

    student_emscad = _nested_dict(
        distillation, "student_kd_text_only", "metrics_test", "emscad", "temp_scaled_thr_05"
    )
    student_ats = _nested_dict(
        distillation, "student_kd_text_only", "metrics_test", "ats", "temp_scaled_thr_05"
    )
    student_fused_emscad = _nested_dict(
        distillation, "student_kd_late_fusion_calibrated", "metrics_test", "emscad", "opt_f1"
    )
    student_fused_ats = _nested_dict(
        distillation, "student_kd_late_fusion_calibrated", "metrics_test", "ats", "opt_f1"
    )

    onnx_int8_emscad = _nested_dict(
        onnx_data, "metrics", "onnx_int8", "emscad_text_temp_scaled", "thr_05"
    )
    onnx_int8_ats = _nested_dict(
        onnx_data, "metrics", "onnx_int8", "ats_text_temp_scaled", "thr_05"
    )
    onnx_int8_fused_emscad = _nested_dict(
        onnx_data, "metrics", "onnx_int8", "emscad_fused_meta", "opt_cal"
    )
    onnx_int8_fused_ats = _nested_dict(
        onnx_data, "metrics", "onnx_int8", "ats_fused_meta", "opt_cal"
    )

    rows: list[dict[str, str]] = [
        _row_from_metrics(
            "TF-IDF + LightGBM Baseline",
            "EMSCAD Scam (Task A)",
            _nested_dict(emscad_base, "metrics_test_calibrated"),
            "Pending Phase 0",
            split_mode=emscad_split,
        ),
        _row_from_metrics(
            "TF-IDF + LightGBM Baseline",
            "ATS Ghost Proxy (Task B)",
            _nested_dict(ats_base, "metrics_test_calibrated"),
            "Pending Phase 0",
            split_mode=ats_split,
        ),
        _row_from_metrics(
            f"Teacher ({teacher_model})",
            "EMSCAD Scam (Task A)",
            teacher_emscad,
            "Pending Phase 3",
            split_mode=emscad_split,
        ),
        _row_from_metrics(
            f"Teacher ({teacher_model})",
            "ATS Ghost Proxy (Task B)",
            teacher_ats,
            "Pending Phase 3",
            split_mode=ats_split,
        ),
        _row_from_metrics(
            "Distilled Student (FP32, text)",
            "EMSCAD Scam (Task A)",
            student_emscad,
            "Pending Phase 3",
            split_mode=emscad_split,
        ),
        _row_from_metrics(
            "Distilled Student (FP32, text)",
            "ATS Ghost Proxy (Task B)",
            student_ats,
            "Pending Phase 3",
            split_mode=ats_split,
        ),
        _row_from_metrics(
            "Distilled Student (FP32, fused @cal-opt)",
            "EMSCAD Scam (Task A)",
            student_fused_emscad,
            "Pending Phase 3",
            split_mode=emscad_split,
        ),
        _row_from_metrics(
            "Distilled Student (FP32, fused @cal-opt)",
            "ATS Ghost Proxy (Task B)",
            student_fused_ats,
            "Pending Phase 3",
            split_mode=ats_split,
        ),
        _row_from_metrics(
            "Distilled Student (INT8 ONNX, text)",
            "EMSCAD Scam (Task A)",
            onnx_int8_emscad,
            "Pending Phase 4",
            split_mode=emscad_split,
        ),
        _row_from_metrics(
            "Distilled Student (INT8 ONNX, text)",
            "ATS Ghost Proxy (Task B)",
            onnx_int8_ats,
            "Pending Phase 4",
            split_mode=ats_split,
        ),
        _row_from_metrics(
            "Distilled Student (INT8 ONNX, fused @cal-opt)",
            "EMSCAD Scam (Task A)",
            onnx_int8_fused_emscad,
            "Pending Phase 4",
            split_mode=emscad_split,
        ),
        _row_from_metrics(
            "Distilled Student (INT8 ONNX, fused @cal-opt)",
            "ATS Ghost Proxy (Task B)",
            onnx_int8_fused_ats,
            "Pending Phase 4",
            split_mode=ats_split,
        ),
    ]

    caveats: list[str] = []
    if resolved is None:
        caveats.append(
            "No `eval/reports/` directory found. Run Phase 0 baseline evaluation "
            "to populate real metrics."
        )
    else:
        emscad_note = _nested_dict(emscad_base, "extra_info")
        if emscad_note and isinstance(emscad_note.get("note"), str):
            caveats.append(f"**EMSCAD (Task A):** {emscad_note['note'].strip()}")
        ats_note = _nested_dict(ats_base, "extra_info")
        if ats_note and isinstance(ats_note.get("split_caveat"), str):
            caveats.append(f"**ATS Ghost Proxy (Task B):** {ats_note['split_caveat'].strip()}")

    generated_at = (
        str(onnx_data.get("generated_at"))
        if onnx_data and onnx_data.get("generated_at")
        else (
            str(baseline.get("generated_at")) if baseline and baseline.get("generated_at") else None
        )
    )

    columns = [
        "Model",
        "Task",
        "Status",
        "PR-AUC",
        "Macro-F1",
        "ECE",
        "Brier",
        "Test N",
        "Split Mode",
    ]
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = ["| " + " | ".join(row[col] for col in columns) + " |" for row in rows]
    markdown_table = "\n".join([header, sep, *body])

    notes_lines = [
        "### Evaluation & Trade-off Notes",
        "- Only **real metrics** parsed from `eval/reports/*.json` are displayed above.",
        "- Uncompleted phases explicitly show their pending phase label.",
        "- Calibration (Temperature Scaling / Platt Scaling) and optimal F1 thresholds are fit "
        "**strictly on the held-out calibration split**.",
    ]
    if onnx_data:
        sizes = _nested_dict(onnx_data, "sizes") or {}
        i8_par = _nested_dict(onnx_data, "parity", "fp32_pytorch_vs_onnx_int8") or {}
        f1_drop = _nested_dict(onnx_data, "parity", "f1_drop") or {}
        py_lat = _nested_dict(onnx_data, "latency", "python_ort_cpu", "onnx_int8") or {}
        nd_lat = _nested_dict(onnx_data, "latency", "node_ort_wasm", "onnx_int8") or {}
        notes_lines.append(
            f"- **INT8 ONNX ({onnx_data.get('quant_type', 'INT8')}):** "
            f"`{_fmt_float(sizes.get('onnx_int8_mb'), 2)} MB` "
            f"(`{_fmt_float(sizes.get('compression_ratio_vs_pytorch'), 2)}x` smaller vs PyTorch), "
            f"min Spearman ρ = `{_fmt_float(i8_par.get('spearman_rho_min'), 4)}`, "
            f"max Macro-F1 drop = `{_fmt_float(f1_drop.get('max_drop'), 4)}`, "
            f"Python ORT CPU p50/p95 = `{_fmt_float(py_lat.get('warm_p50_ms'), 1)}/"
            f"{_fmt_float(py_lat.get('warm_p95_ms'), 1)} ms`, "
            f"Node ORT WASM p50/p95 = `{_fmt_float(nd_lat.get('warm_p50_ms'), 1)}/"
            f"{_fmt_float(nd_lat.get('warm_p95_ms'), 1)} ms` (512 tokens)."
        )
    if generated_at:
        notes_lines.append(f"- Latest report generated: `{generated_at}`")
    for caveat in caveats:
        notes_lines.append(f"- {caveat}")

    return {
        "reports_dir": str(resolved) if resolved else None,
        "generated_at": generated_at,
        "rows": rows,
        "markdown_table": markdown_table,
        "caveats": caveats,
        "markdown": f"{markdown_table}\n\n" + "\n".join(notes_lines),
    }
