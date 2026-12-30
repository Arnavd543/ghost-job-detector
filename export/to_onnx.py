"""Export distilled PyTorch student to single-file ONNX, INT8-quantize, and stage artifacts.

Usage:
    OMP_NUM_THREADS=1 uv run python -m export.to_onnx --compare-quant-types --stage
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_DIR = REPO_ROOT / "data" / "artifacts" / "student_fp32"
DEFAULT_FP32_ONNX = REPO_ROOT / "data" / "artifacts" / "student_fp32.onnx"
DEFAULT_INT8_ONNX = REPO_ROOT / "data" / "artifacts" / "student_int8.onnx"
DEFAULT_META_MODEL = REPO_ROOT / "data" / "artifacts" / "meta_model.json"
DEFAULT_REPORTS_DIR = REPO_ROOT / "eval" / "reports"
DEFAULT_EXT_MODELS_DIR = REPO_ROOT / "extension" / "public" / "models"
DEFAULT_SPACE_MODELS_DIR = REPO_ROOT / "space" / "models"
DEFAULT_SPACE_REPORTS_DIR = REPO_ROOT / "space" / "reports"
NODE_ORT_RUNNER = REPO_ROOT / "eval" / "node_ort_runner.mjs"

MAX_MODEL_BYTES = 35 * 1024 * 1024
STAGED_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "config.json")


class StudentLogitsWrapper(nn.Module):
    """Wraps BertForSequenceClassification to expose clean (input_ids, attention_mask) inputs."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token_type_ids = torch.zeros_like(input_ids)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return outputs.logits


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_node_ort_runner(
    model_path: Path,
    *,
    mode: str = "probe",
    fixtures: list[dict[str, list[int]]] | None = None,
    samples: list[dict[str, list[int]]] | None = None,
    n_warmup: int = 10,
    n_runs: int = 100,
    timeout: int = 300,
) -> dict[str, Any]:
    """Invoke eval/node_ort_runner.mjs against extension's local onnxruntime-web WASM."""
    payload: dict[str, Any] = {"modelPath": str(model_path.resolve()), "mode": mode}
    if fixtures is not None:
        payload["fixtures"] = fixtures
    if samples is not None:
        payload["samples"] = samples
        payload["nWarmup"] = n_warmup
        payload["nRuns"] = n_runs

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", encoding="utf-8", delete=False
    ) as tmp:
        json.dump(payload, tmp)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            ["node", str(NODE_ORT_RUNNER), "--input", str(tmp_path)],
            cwd=str(REPO_ROOT / "extension"),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    stdout = proc.stdout.strip()
    if not stdout:
        return {
            "ok": False,
            "error": f"Empty stdout (returncode={proc.returncode}): {proc.stderr.strip()}",
        }
    try:
        last_line = stdout.splitlines()[-1]
        data = json.loads(last_line)
        if not isinstance(data, dict):
            return {"ok": False, "error": f"Unexpected JSON type: {type(data).__name__}"}
        if proc.returncode != 0:
            data.setdefault("ok", False)
        return data
    except json.JSONDecodeError as exc:
        return {
            "ok": False,
            "error": f"Invalid JSON from node_ort_runner ({exc}): {stdout[:500]}",
            "stderr": proc.stderr.strip()[:500],
        }


def _make_ort_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def export_fp32_onnx(
    ckpt_dir: Path,
    fp32_out: Path,
    *,
    opset: int = 17,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load PyTorch student checkpoint and export a verified single-file FP32 ONNX graph."""
    fp32_out.parent.mkdir(parents=True, exist_ok=True)
    # Remove any stale external data sidecar before exporting
    sidecar = Path(f"{fp32_out}.data")
    if sidecar.exists():
        sidecar.unlink()

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
    base_model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir))
    base_model.eval()
    base_model.cpu()
    wrapped = StudentLogitsWrapper(base_model).eval()

    dummy_ids = torch.tensor([[101, 2023, 2003, 1037, 3231, 3105, 102]], dtype=torch.long)
    dummy_mask = torch.ones_like(dummy_ids)

    torch.onnx.export(
        wrapped,
        (dummy_ids, dummy_mask),
        str(fp32_out),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "attention_mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        dynamo=False,
    )

    if sidecar.exists():
        # Consolidate into a single self-contained ONNX file if sidecar was emitted
        loaded = onnx.load(str(fp32_out), load_external_data=True)
        onnx.save_model(loaded, str(fp32_out), save_as_external_data=False)
        sidecar.unlink()

    onnx_model = onnx.load(str(fp32_out))
    onnx.checker.check_model(onnx_model)

    # Verify numerical parity on 2 variable-length dummy inputs (including seq_len=512)
    sess = _make_ort_cpu_session(fp32_out)
    max_diff = 0.0
    for seq_len in (7, 128, 512):
        ids = torch.randint(100, 10000, (1, seq_len), dtype=torch.long)
        ids[0, 0] = tokenizer.cls_token_id or 101
        ids[0, -1] = tokenizer.sep_token_id or 102
        mask = torch.ones_like(ids)
        with torch.no_grad():
            pt_logits = wrapped(ids, mask).numpy()
        ort_logits = sess.run(
            None,
            {
                "input_ids": ids.numpy().astype(np.int64),
                "attention_mask": mask.numpy().astype(np.int64),
            },
        )[0]
        max_diff = max(max_diff, float(np.max(np.abs(pt_logits - ort_logits))))

    # Quick sanity check in Node ORT WASM
    node_probe = run_node_ort_runner(
        fp32_out,
        mode="probe",
        fixtures=[
            {
                "input_ids": dummy_ids[0].tolist(),
                "attention_mask": dummy_mask[0].tolist(),
            }
        ],
    )

    info = {
        "fp32_path": str(fp32_out),
        "fp32_size_bytes": int(fp32_out.stat().st_size),
        "opset": int(opset),
        "input_names": [inp.name for inp in sess.get_inputs()],
        "output_names": [out.name for out in sess.get_outputs()],
        "has_external_data": sidecar.exists(),
        "dummy_max_abs_diff": max_diff,
        "node_wasm_ok": bool(node_probe.get("ok")),
        "node_wasm_error": node_probe.get("error"),
    }
    if max_diff > 1e-4:
        raise RuntimeError(f"FP32 ONNX export drift {max_diff:.2e} exceeds 1e-4 gate")
    return wrapped, tokenizer, info


def quantize_onnx_dynamic_int8(
    fp32_path: Path,
    int8_out: Path,
    *,
    weight_type: str = "qint8",
    per_channel: bool = True,
) -> Path:
    """Apply ORT dynamic INT8 quantization to FP32 ONNX model."""
    int8_out.parent.mkdir(parents=True, exist_ok=True)
    wt_map = {"quint8": QuantType.QUInt8, "qint8": QuantType.QInt8}
    if weight_type.lower() not in wt_map:
        raise ValueError(f"Unsupported quant_type: {weight_type!r}; expected quint8 or qint8")
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_out),
        weight_type=wt_map[weight_type.lower()],
        per_channel=per_channel,
    )
    return int8_out


def _build_probe_fixtures(tokenizer: Any, n_samples: int = 32) -> list[dict[str, list[int]]]:
    """Build deterministic realistic job-posting fixtures for quant_type comparison."""
    from training.dataset import load_unified_splits, pretokenize_head_tail

    splits, _ = load_unified_splits()
    test_df = splits["test"]
    emscad = test_df.loc[test_df["dataset"] == "emscad"].head(n_samples // 2)
    ats = test_df.loc[test_df["dataset"] == "ats"].head(n_samples - len(emscad))
    sample_texts = emscad["text"].tolist() + ats["text"].tolist()
    token_lists = pretokenize_head_tail(
        sample_texts, tokenizer, max_length=512, head_tokens=256, tail_tokens=256
    )
    return [
        {"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in token_lists if len(ids) > 0
    ]


def evaluate_quant_candidate(
    wrapped_pt: nn.Module,
    fp32_onnx: Path,
    candidate_onnx: Path,
    fixtures: list[dict[str, list[int]]],
    label: str,
    *,
    per_channel: bool = False,
) -> dict[str, Any]:
    """Evaluate a quantized ONNX candidate on Python ORT CPU, Node WASM, size, and rho."""
    size_bytes = int(candidate_onnx.stat().st_size)
    result: dict[str, Any] = {
        "quant_type": label,
        "per_channel": per_channel,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 4),
        "size_under_35mb": size_bytes <= MAX_MODEL_BYTES,
        "python_ort_ok": False,
        "node_wasm_ok": False,
    }

    pt_logits_list: list[np.ndarray] = []
    for fix in fixtures:
        ids = torch.tensor([fix["input_ids"]], dtype=torch.long)
        mask = torch.tensor([fix["attention_mask"]], dtype=torch.long)
        with torch.no_grad():
            pt_logits_list.append(wrapped_pt(ids, mask).numpy()[0])
    pt_logits = np.stack(pt_logits_list, axis=0)

    try:
        sess = _make_ort_cpu_session(candidate_onnx)
        ort_list: list[np.ndarray] = []
        for fix in fixtures:
            ids_np = np.asarray([fix["input_ids"]], dtype=np.int64)
            mask_np = np.asarray([fix["attention_mask"]], dtype=np.int64)
            out = sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np})[0]
            ort_list.append(out[0])
        ort_logits = np.stack(ort_list, axis=0)
        rho_scam = float(spearmanr(pt_logits[:, 0], ort_logits[:, 0]).statistic)
        rho_ghost = float(spearmanr(pt_logits[:, 1], ort_logits[:, 1]).statistic)
        diffs = np.abs(pt_logits - ort_logits)
        result["python_ort_ok"] = bool(np.all(np.isfinite(ort_logits)))
        result["max_abs_diff_all"] = float(np.max(diffs))
        result["mean_abs_diff_all"] = float(np.mean(diffs))
        result["spearman_rho_scam"] = rho_scam
        result["spearman_rho_ghost"] = rho_ghost
        result["spearman_rho_min"] = min(rho_scam, rho_ghost)
    except Exception as exc:
        result["python_ort_error"] = f"{type(exc).__name__}: {exc}"

    node_res = run_node_ort_runner(candidate_onnx, mode="parity", fixtures=fixtures[:25])
    result["node_wasm_ok"] = bool(node_res.get("ok"))
    if not result["node_wasm_ok"]:
        result["node_wasm_error"] = node_res.get("error")
    else:
        node_logits = np.asarray(node_res["logits"], dtype=np.float64)
        pt_subset = pt_logits[: len(node_logits)]
        py_subset = ort_logits[: len(node_logits)] if result["python_ort_ok"] else None
        result["node_vs_pt_max_abs_diff"] = float(np.max(np.abs(pt_subset - node_logits)))
        result["node_spearman_rho_scam"] = float(
            spearmanr(pt_subset[:, 0], node_logits[:, 0]).statistic
        )
        result["node_spearman_rho_ghost"] = float(
            spearmanr(pt_subset[:, 1], node_logits[:, 1]).statistic
        )
        if py_subset is not None:
            result["python_vs_node_max_abs_diff"] = float(np.max(np.abs(py_subset - node_logits)))
            result["python_vs_node_mean_abs_diff"] = float(np.mean(np.abs(py_subset - node_logits)))

    return result


def compare_quant_types(
    wrapped_pt: nn.Module,
    tokenizer: Any,
    fp32_onnx: Path,
    work_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Quantize and compare QUInt8 and QInt8 (per-tensor & per-channel) on ORT CPU & Node WASM."""
    fixtures = _build_probe_fixtures(tokenizer, n_samples=48)
    comparison: dict[str, dict[str, Any]] = {}
    candidates = (
        ("quint8_per_tensor", "quint8", "QUInt8", False),
        ("quint8_per_channel", "quint8", "QUInt8", True),
        ("qint8_per_tensor", "qint8", "QInt8", False),
        ("qint8_per_channel", "qint8", "QInt8", True),
    )
    for key, qtype, label, per_ch in candidates:
        tmp_path = work_dir / f".candidate_{key}.onnx"
        try:
            quantize_onnx_dynamic_int8(fp32_onnx, tmp_path, weight_type=qtype, per_channel=per_ch)
            comparison[key] = evaluate_quant_candidate(
                wrapped_pt, fp32_onnx, tmp_path, fixtures, label, per_channel=per_ch
            )
        except Exception as exc:
            comparison[key] = {
                "quant_type": label,
                "per_channel": per_ch,
                "python_ort_ok": False,
                "node_wasm_ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            tmp_path.unlink(missing_ok=True)
    return comparison


def copy_reports_to_space(
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    space_reports_dir: Path = DEFAULT_SPACE_REPORTS_DIR,
) -> list[str]:
    """Copy all eval/reports/*.json files into space/reports/."""
    space_reports_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for report_file in sorted(reports_dir.glob("*.json")):
        shutil.copy2(report_file, space_reports_dir / report_file.name)
        copied.append(report_file.name)
    return copied


def stage_artifacts(
    int8_onnx: Path,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    meta_model_path: Path = DEFAULT_META_MODEL,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    *,
    ext_models_dir: Path = DEFAULT_EXT_MODELS_DIR,
    space_models_dir: Path = DEFAULT_SPACE_MODELS_DIR,
    space_reports_dir: Path = DEFAULT_SPACE_REPORTS_DIR,
    opset: int = 17,
    quant_type: str = "QInt8",
    per_channel: bool = True,
    include_extension: bool = True,
) -> dict[str, Any]:
    """Stage INT8 ONNX, minified tokenizer, config, meta_model.json, manifest.json, and reports."""
    meta = json.loads(meta_model_path.read_text(encoding="utf-8"))
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))

    sources: dict[str, Path] = {
        "student_int8.onnx": int8_onnx,
        "meta_model.json": meta_model_path,
    }
    for name in STAGED_TOKENIZER_FILES:
        src = ckpt_dir / name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required checkpoint file: {src}")
        sources[name] = src

    target_dirs = (ext_models_dir, space_models_dir) if include_extension else (space_models_dir,)
    # Minify tokenizer.json once so manifest sha256/size match the staged file.
    minified_tok = json.dumps(
        json.loads(sources["tokenizer.json"].read_text(encoding="utf-8")),
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    files_manifest: dict[str, dict[str, Any]] = {}
    for target_dir in target_dirs:
        target_dir.mkdir(parents=True, exist_ok=True)
        for fname, src in sources.items():
            dst = target_dir / fname
            if fname == "tokenizer.json":
                dst.write_bytes(minified_tok)
            else:
                shutil.copy2(src, dst)
            if fname not in files_manifest:
                files_manifest[fname] = {
                    "sha256": sha256_file(dst),
                    "size_bytes": int(dst.stat().st_size),
                }

    manifest: dict[str, Any] = {
        "model_version": str(meta.get("version", "1.0.0")),
        "model_name": str(meta.get("model_name", "unknown")),
        "opset": int(opset),
        "quant_type": quant_type,
        "per_channel": bool(per_channel),
        "source_ckpt": str(ckpt_dir.relative_to(REPO_ROOT))
        if ckpt_dir.is_relative_to(REPO_ROOT)
        else str(ckpt_dir),
        "generated_at": datetime.now(UTC).isoformat(),
        "id2label": cfg.get("id2label", {"0": "scam", "1": "ghost"}),
        "files": files_manifest,
    }

    manifest_text = json.dumps(manifest, indent=2) + "\n"
    for target_dir in target_dirs:
        (target_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")

    copied_reports = copy_reports_to_space(reports_dir, space_reports_dir)
    return {"manifest": manifest, "copied_reports": copied_reports}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export student PyTorch checkpoint to ONNX & INT8")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--fp32-out", type=Path, default=DEFAULT_FP32_ONNX)
    parser.add_argument("--int8-out", type=Path, default=DEFAULT_INT8_ONNX)
    parser.add_argument("--meta-model", type=Path, default=DEFAULT_META_MODEL)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--quant-type",
        choices=("quint8", "qint8"),
        default="qint8",
        help="Dynamic INT8 weight quantization type (default: qint8).",
    )
    parser.add_argument(
        "--per-channel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use per-channel weight quantization (default: True).",
    )
    parser.add_argument(
        "--compare-quant-types",
        action="store_true",
        help="Probe both QUInt8 and QInt8 for Python ORT CPU + Node WASM parity & size.",
    )
    parser.add_argument(
        "--stage",
        action="store_true",
        help="Copy staged artifacts & manifest.json to extension/public/models/ and space/models/.",
    )
    parser.add_argument(
        "--stage-only",
        action="store_true",
        help="Skip ONNX export/quantization and only stage existing artifacts.",
    )
    parser.add_argument(
        "--skip-extension",
        action="store_true",
        help="When staging, skip extension/public/models/ and write only to space/models/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    quant_label = "QUInt8" if args.quant_type == "quint8" else "QInt8"

    if args.stage_only:
        staged = stage_artifacts(
            args.int8_out,
            ckpt_dir=args.ckpt,
            meta_model_path=args.meta_model,
            opset=args.opset,
            quant_type=quant_label,
            per_channel=args.per_channel,
            include_extension=not args.skip_extension,
        )
        print(f"[export] Staged manifest: {json.dumps(staged['manifest'], indent=2)}")
        print(f"[export] Copied reports to space/reports/: {staged['copied_reports']}")
        return

    wrapped_pt, tokenizer, fp32_info = export_fp32_onnx(args.ckpt, args.fp32_out, opset=args.opset)
    print(f"[export] FP32 ONNX: {json.dumps(fp32_info, indent=2)}")

    comparison: dict[str, dict[str, Any]] | None = None
    if args.compare_quant_types:
        comparison = compare_quant_types(wrapped_pt, tokenizer, args.fp32_out, args.int8_out.parent)
        print(f"[export] QuantType comparison: {json.dumps(comparison, indent=2)}")

    quantize_onnx_dynamic_int8(
        args.fp32_out,
        args.int8_out,
        weight_type=args.quant_type,
        per_channel=args.per_channel,
    )
    size_bytes = int(args.int8_out.stat().st_size)
    size_mb = size_bytes / (1024 * 1024)
    print(
        f"[export] INT8 ({quant_label}, per_channel={args.per_channel}) ONNX saved to "
        f"{args.int8_out} ({size_bytes} bytes / {size_mb:.2f} MB)"
    )
    if size_bytes > MAX_MODEL_BYTES:
        raise RuntimeError(f"INT8 model {size_mb:.2f} MB exceeds 35 MB budget")

    if args.stage:
        staged = stage_artifacts(
            args.int8_out,
            ckpt_dir=args.ckpt,
            meta_model_path=args.meta_model,
            opset=args.opset,
            quant_type=quant_label,
            per_channel=args.per_channel,
            include_extension=not args.skip_extension,
        )
        print(f"[export] Staged manifest: {json.dumps(staged['manifest'], indent=2)}")
        print(f"[export] Copied reports to space/reports/: {staged['copied_reports']}")


if __name__ == "__main__":
    main()
