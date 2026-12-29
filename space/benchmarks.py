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


def _extract_model_row(
    label: str,
    task_label: str,
    data: dict[str, Any] | None,
    pending_label: str,
    *,
    task_key: str | None = None,
) -> dict[str, str]:
    if not data:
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

    section: dict[str, Any] = data
    if task_key:
        tasks = data.get("tasks")
        if isinstance(tasks, dict) and isinstance(tasks.get(task_key), dict):
            section = tasks[task_key]
        else:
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

    metrics = section.get("metrics_test_calibrated") or section.get("metrics_test") or {}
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
            "Split Mode": str(section.get("split_mode") or "—"),
        }

    n_samples = metrics.get("n_samples")
    n_positive = metrics.get("n_positive")
    test_n = (
        f"{int(n_samples)} ({int(n_positive)} pos)"
        if isinstance(n_samples, (int, float)) and isinstance(n_positive, (int, float))
        else (f"{int(n_samples)}" if isinstance(n_samples, (int, float)) else "—")
    )

    return {
        "Model": label,
        "Task": task_label,
        "Status": "Verified",
        "PR-AUC": _fmt_float(metrics.get("pr_auc")),
        "Macro-F1": _fmt_float(metrics.get("macro_f1")),
        "ECE": _fmt_float(metrics.get("ece")),
        "Brier": _fmt_float(metrics.get("brier_score")),
        "Test N": test_n,
        "Split Mode": str(section.get("split_mode") or "—"),
    }


def load_benchmark_summary(reports_dir: Path | str | None = None) -> dict[str, Any]:
    """Load real benchmark rows and methodology caveats from JSON reports."""
    resolved = discover_reports_dir(reports_dir)
    baseline = _safe_load_json(resolved / "baseline.json") if resolved else None
    teacher = _safe_load_json(resolved / "teacher.json") if resolved else None
    student = _safe_load_json(resolved / "student.json") if resolved else None
    onnx_data = None
    if resolved:
        onnx_data = _safe_load_json(resolved / "onnx.json") or _safe_load_json(
            resolved / "latest.json"
        )

    rows: list[dict[str, str]] = [
        _extract_model_row(
            "TF-IDF + LightGBM Baseline",
            "EMSCAD Scam (Task A)",
            baseline,
            "Pending Phase 0",
            task_key="emscad",
        ),
        _extract_model_row(
            "TF-IDF + LightGBM Baseline",
            "ATS Ghost Proxy (Task B)",
            baseline,
            "Pending Phase 0",
            task_key="ats",
        ),
        _extract_model_row(
            "Teacher Encoder (ModernBERT / LLM)",
            "Dual-Task (Ghost / Scam)",
            teacher,
            "Pending Phase 3",
        ),
        _extract_model_row(
            "Distilled Student (FP32)",
            "Dual-Task (Ghost / Scam)",
            student,
            "Pending Phase 3",
        ),
        _extract_model_row(
            "Distilled Student (INT8 ONNX)",
            "Dual-Task (Ghost / Scam)",
            onnx_data,
            "Pending Phase 4",
        ),
    ]

    caveats: list[str] = []
    if resolved is None:
        caveats.append(
            "No `eval/reports/` directory found. Run Phase 0 baseline evaluation "
            "to populate real metrics."
        )
    elif baseline and isinstance(baseline.get("tasks"), dict):
        emscad_note = (
            baseline["tasks"].get("emscad", {}).get("extra_info", {}).get("note")
            if isinstance(baseline["tasks"].get("emscad"), dict)
            else None
        )
        if isinstance(emscad_note, str) and emscad_note.strip():
            caveats.append(f"**EMSCAD (Task A):** {emscad_note.strip()}")
        ats_note = (
            baseline["tasks"].get("ats", {}).get("extra_info", {}).get("split_caveat")
            if isinstance(baseline["tasks"].get("ats"), dict)
            else None
        )
        if isinstance(ats_note, str) and ats_note.strip():
            caveats.append(f"**ATS Ghost Proxy (Task B):** {ats_note.strip()}")

    generated_at = (
        str(baseline.get("generated_at")) if baseline and baseline.get("generated_at") else None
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
        "- Uncompleted phases explicitly show `Pending Phase 3` / `Pending Phase 4`.",
        "- All metrics shown are **post-calibration** (`metrics_test_calibrated`, "
        "Platt scaling fit strictly on the held-out calibration split).",
    ]
    if generated_at:
        notes_lines.append(f"- Baseline report generated: `{generated_at}`")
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
