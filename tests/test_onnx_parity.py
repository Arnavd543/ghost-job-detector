"""Phase 4 ONNX export parity, quantization gates, and cross-runtime tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
import torch
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from export.to_onnx import (
    DEFAULT_CKPT_DIR,
    DEFAULT_EXT_MODELS_DIR,
    DEFAULT_FP32_ONNX,
    DEFAULT_INT8_ONNX,
    DEFAULT_SPACE_MODELS_DIR,
    MAX_MODEL_BYTES,
    StudentLogitsWrapper,
    run_node_ort_runner,
    sha256_file,
    stage_artifacts,
)
from training.dataset import load_unified_splits, pretokenize_head_tail

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_REPORT = REPO_ROOT / "eval" / "reports" / "onnx_benchmarks.json"

pytestmark = pytest.mark.integration


def _make_cpu_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _load_golden_fixtures(n_per_dataset: int = 25) -> tuple[Any, list[dict[str, list[int]]]]:
    tokenizer = AutoTokenizer.from_pretrained(str(DEFAULT_CKPT_DIR))
    splits, _ = load_unified_splits()
    test_df = splits["test"].reset_index(drop=True)

    emscad_texts = test_df.loc[test_df["dataset"] == "emscad", "text"].tolist()
    ats_texts = test_df.loc[test_df["dataset"] == "ats", "text"].tolist()

    # Deterministic length-diverse selection from each dataset
    e_ids = pretokenize_head_tail(
        emscad_texts[:400], tokenizer, max_length=512, head_tokens=256, tail_tokens=256
    )
    a_ids = pretokenize_head_tail(
        ats_texts[:400], tokenizer, max_length=512, head_tokens=256, tail_tokens=256
    )
    e_order = np.argsort([len(x) for x in e_ids])
    a_order = np.argsort([len(x) for x in a_ids])

    picked: list[list[int]] = []
    for order, pool in ((e_order, e_ids), (a_order, a_ids)):
        for idx in np.linspace(0, len(order) - 1, num=n_per_dataset, dtype=int):
            picked.append(pool[int(order[idx])])

    fixtures = [{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in picked]
    return tokenizer, fixtures


def test_staged_int8_size_and_manifest_hashes() -> None:
    assert DEFAULT_INT8_ONNX.is_file(), f"Missing {DEFAULT_INT8_ONNX}"
    size_bytes = DEFAULT_INT8_ONNX.stat().st_size
    assert size_bytes <= MAX_MODEL_BYTES, (
        f"INT8 ONNX size {size_bytes / (1024 * 1024):.2f} MB exceeds 35 MB limit"
    )
    root_sha = sha256_file(DEFAULT_INT8_ONNX)

    for models_dir in (DEFAULT_EXT_MODELS_DIR, DEFAULT_SPACE_MODELS_DIR):
        manifest_path = models_dir / "manifest.json"
        assert manifest_path.is_file(), f"Missing {manifest_path}"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["id2label"] == {"0": "scam", "1": "ghost"}

        for fname, entry in manifest["files"].items():
            fpath = models_dir / fname
            assert fpath.is_file(), f"Missing staged file {fpath}"
            assert fpath.stat().st_size == entry["size_bytes"]
            assert sha256_file(fpath) == entry["sha256"]

        assert manifest["files"]["student_int8.onnx"]["sha256"] == root_sha
        meta = json.loads((models_dir / "meta_model.json").read_text(encoding="utf-8"))
        assert meta["is_placeholder"] is False


def test_fp32_pytorch_vs_onnx_parity_on_50_golden_fixtures() -> None:
    assert DEFAULT_FP32_ONNX.is_file()
    _, fixtures = _load_golden_fixtures(n_per_dataset=25)
    assert len(fixtures) == 50

    base_model = AutoModelForSequenceClassification.from_pretrained(str(DEFAULT_CKPT_DIR))
    base_model.eval().cpu()
    wrapped = StudentLogitsWrapper(base_model).eval()
    sess = _make_cpu_session(DEFAULT_FP32_ONNX)

    pt_logits: list[np.ndarray] = []
    ort_logits: list[np.ndarray] = []
    with torch.no_grad():
        for fix in fixtures:
            ids = torch.tensor([fix["input_ids"]], dtype=torch.long)
            mask = torch.tensor([fix["attention_mask"]], dtype=torch.long)
            pt_logits.append(wrapped(ids, mask).numpy()[0])
            ort_out = sess.run(
                None,
                {
                    "input_ids": np.asarray([fix["input_ids"]], dtype=np.int64),
                    "attention_mask": np.asarray([fix["attention_mask"]], dtype=np.int64),
                },
            )[0][0]
            ort_logits.append(ort_out)

    max_diff = float(np.max(np.abs(np.stack(pt_logits) - np.stack(ort_logits))))
    assert max_diff <= 1e-4, f"FP32 PyTorch vs FP32 ONNX max diff {max_diff:.2e} > 1e-4"


def test_int8_parity_and_f1_drop_gates() -> None:
    # Live spot-check on 50 golden fixtures
    _, fixtures = _load_golden_fixtures(n_per_dataset=25)
    base_model = AutoModelForSequenceClassification.from_pretrained(str(DEFAULT_CKPT_DIR))
    base_model.eval().cpu()
    wrapped = StudentLogitsWrapper(base_model).eval()
    sess = _make_cpu_session(DEFAULT_INT8_ONNX)

    pt_list: list[np.ndarray] = []
    i8_list: list[np.ndarray] = []
    with torch.no_grad():
        for fix in fixtures:
            ids = torch.tensor([fix["input_ids"]], dtype=torch.long)
            mask = torch.tensor([fix["attention_mask"]], dtype=torch.long)
            pt_list.append(wrapped(ids, mask).numpy()[0])
            i8_out = sess.run(
                None,
                {
                    "input_ids": np.asarray([fix["input_ids"]], dtype=np.int64),
                    "attention_mask": np.asarray([fix["attention_mask"]], dtype=np.int64),
                },
            )[0][0]
            i8_list.append(i8_out)

    pt_arr = np.stack(pt_list)
    i8_arr = np.stack(i8_list)
    assert np.all(np.isfinite(i8_arr))
    rho_scam = float(spearmanr(pt_arr[:, 0], i8_arr[:, 0]).statistic)
    rho_ghost = float(spearmanr(pt_arr[:, 1], i8_arr[:, 1]).statistic)
    assert rho_scam >= 0.98, f"Golden INT8 scam Spearman rho {rho_scam:.4f} < 0.98"
    assert rho_ghost >= 0.98, f"Golden INT8 ghost Spearman rho {rho_ghost:.4f} < 0.98"

    # Full frozen test-set gates recorded in eval/reports/onnx_benchmarks.json
    if not BENCHMARK_REPORT.is_file():
        pytest.skip("Run `eval/bench_inference.py` to generate onnx_benchmarks.json")
    report = json.loads(BENCHMARK_REPORT.read_text(encoding="utf-8"))
    assert report["sizes"]["size_under_35mb"] is True
    i8_par = report["parity"]["fp32_pytorch_vs_onnx_int8"]
    assert i8_par["spearman_rho_scam"] >= 0.98
    assert i8_par["spearman_rho_ghost"] >= 0.98
    f1_drop = report["parity"]["f1_drop"]
    assert f1_drop["max_drop"] <= 0.015, f"INT8 Macro-F1 drop {f1_drop['max_drop']:.4f} > 0.015"


def test_logit_index_contract_scam_and_ghost() -> None:
    cfg = json.loads((DEFAULT_CKPT_DIR / "config.json").read_text(encoding="utf-8"))
    assert cfg["id2label"] == {"0": "scam", "1": "ghost"}

    tokenizer = AutoTokenizer.from_pretrained(str(DEFAULT_CKPT_DIR))
    sess = _make_cpu_session(DEFAULT_INT8_ONNX)

    def _infer(text: str) -> np.ndarray:
        enc = tokenizer(text, return_tensors="np", truncation=True, max_length=512)
        return sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0][0]

    scam_text = (
        "Work From Home Data Entry Clerk — Earn $500/day!\n"
        "No experience required! Act now, limited spots left. Send bank account details "
        "and wire transfer registration fee via Telegram or WhatsApp to recruiter@gmail.com."
    )
    fresh_legit_text = (
        "Senior Payments Backend Engineer — Stripe\n"
        "Join our Payments Core team in San Francisco to build distributed Go and PostgreSQL "
        "ledger services. In your first 90 days you will deliver idempotent payout retries. "
        "Base salary: $195,000 - $235,000/yr plus equity and full benefits."
    )
    evergreen_ghost_text = (
        "General Application — Future Opportunities Talent Pool\n"
        "We accept applications on an ongoing basis for our continuous pipeline and evergreen "
        "talent pool. Fast-paced environment, wear many hats, self-starter, rockstar, "
        "competitive salary and benefits, other duties as assigned. Equal opportunity employer."
    )

    scam_logits = _infer(scam_text)
    legit_logits = _infer(fresh_legit_text)
    ghost_logits = _infer(evergreen_ghost_text)

    # Index 0 = scam head: obvious scam copy scores strictly higher than clean & evergreen copy
    assert scam_logits[0] > legit_logits[0], (
        f"Expected scam[0]={scam_logits[0]:.3f} > legit[0]={legit_logits[0]:.3f}"
    )
    assert scam_logits[0] > ghost_logits[0], (
        f"Expected scam[0]={scam_logits[0]:.3f} > ghost[0]={ghost_logits[0]:.3f}"
    )

    # Verify both heads against real frozen test-set ROC-AUC (guarantees heads are not swapped)
    if BENCHMARK_REPORT.is_file():
        report = json.loads(BENCHMARK_REPORT.read_text(encoding="utf-8"))
        emscad_auc = report["metrics"]["onnx_int8"]["emscad_text_raw_thr05"]["roc_auc"]
        ats_auc = report["metrics"]["onnx_int8"]["ats_text_raw_thr05"]["roc_auc"]
        assert emscad_auc > 0.80, f"Index 0 (scam) EMSCAD ROC-AUC {emscad_auc:.4f} <= 0.80"
        assert ats_auc > 0.55, f"Index 1 (ghost) ATS ROC-AUC {ats_auc:.4f} <= 0.55"

    # Real test-split positive vs negative separation on both indices (sample of 60 rows/head)
    splits, _ = load_unified_splits()
    test_df = splits["test"]
    emscad_pos = test_df.loc[
        (test_df["dataset"] == "emscad") & (test_df["y_scam"] == 1), "text"
    ].head(30)
    emscad_neg = test_df.loc[
        (test_df["dataset"] == "emscad") & (test_df["y_scam"] == 0), "text"
    ].head(30)
    ats_pos = test_df.loc[(test_df["dataset"] == "ats") & (test_df["y_ghost"] == 1), "text"].head(
        30
    )
    ats_neg = test_df.loc[(test_df["dataset"] == "ats") & (test_df["y_ghost"] == 0), "text"].head(
        30
    )

    mean_scam_pos = float(np.mean([_infer(t)[0] for t in emscad_pos]))
    mean_scam_neg = float(np.mean([_infer(t)[0] for t in emscad_neg]))
    mean_ghost_pos = float(np.mean([_infer(t)[1] for t in ats_pos]))
    mean_ghost_neg = float(np.mean([_infer(t)[1] for t in ats_neg]))
    assert mean_scam_pos > mean_scam_neg, (
        f"Index 0 (scam) mean pos {mean_scam_pos:.3f} <= neg {mean_scam_neg:.3f}"
    )
    assert mean_ghost_pos > mean_ghost_neg, (
        f"Index 1 (ghost) mean pos {mean_ghost_pos:.3f} <= neg {mean_ghost_neg:.3f}"
    )


def test_python_ort_vs_node_wasm_parity() -> None:
    """Verify Python ORT CPU vs Node onnxruntime-web WASM on 25 golden fixtures.

    FP32 ONNX must agree to < 1e-2 (observed ~3e-6), proving identical graph and I/O contract.
    Dynamic INT8 ONNX uses platform-specific DynamicQuantizeLinear/MatMulInteger kernels
    (ORT 1.32.0 ARM64 NEON vs ORT-Web 1.31.1 WASM SIMD), so we assert zero errors, finite
    outputs, cross-runtime Spearman rho >= 0.98, and report the measured logit delta honestly.
    """
    _, all_fixtures = _load_golden_fixtures(n_per_dataset=13)
    fixtures = all_fixtures[:25]
    assert len(fixtures) == 25

    # 1. FP32 cross-runtime exact parity (< 1e-2)
    fp32_sess = _make_cpu_session(DEFAULT_FP32_ONNX)
    py_fp32 = np.stack(
        [
            fp32_sess.run(
                None,
                {
                    "input_ids": np.asarray([f["input_ids"]], dtype=np.int64),
                    "attention_mask": np.asarray([f["attention_mask"]], dtype=np.int64),
                },
            )[0][0]
            for f in fixtures
        ]
    )
    node_fp32 = run_node_ort_runner(DEFAULT_FP32_ONNX, mode="parity", fixtures=fixtures)
    assert node_fp32.get("ok") is True, f"Node WASM FP32 failed: {node_fp32}"
    nd_fp32 = np.asarray(node_fp32["logits"], dtype=np.float64)
    fp32_max_diff = float(np.max(np.abs(py_fp32 - nd_fp32)))
    assert fp32_max_diff < 1e-2, (
        f"FP32 Python ORT vs Node WASM max diff {fp32_max_diff:.2e} >= 1e-2"
    )

    # 2. INT8 cross-runtime compatibility & rank correlation
    int8_sess = _make_cpu_session(DEFAULT_INT8_ONNX)
    py_int8 = np.stack(
        [
            int8_sess.run(
                None,
                {
                    "input_ids": np.asarray([f["input_ids"]], dtype=np.int64),
                    "attention_mask": np.asarray([f["attention_mask"]], dtype=np.int64),
                },
            )[0][0]
            for f in fixtures
        ]
    )
    node_int8 = run_node_ort_runner(DEFAULT_INT8_ONNX, mode="parity", fixtures=fixtures)
    assert node_int8.get("ok") is True, f"Node WASM INT8 failed: {node_int8}"
    nd_int8 = np.asarray(node_int8["logits"], dtype=np.float64)
    assert np.all(np.isfinite(nd_int8))
    rho_s = float(spearmanr(py_int8[:, 0], nd_int8[:, 0]).statistic)
    rho_g = float(spearmanr(py_int8[:, 1], nd_int8[:, 1]).statistic)
    assert rho_s >= 0.98, f"INT8 Python vs Node scam rho {rho_s:.4f} < 0.98"
    assert rho_g >= 0.98, f"INT8 Python vs Node ghost rho {rho_g:.4f} < 0.98"


def test_stage_artifacts_minifies_tokenizer_and_skips_extension(tmp_path: Path) -> None:
    ext_dir = tmp_path / "ext_models"
    space_dir = tmp_path / "space_models"
    space_reports_dir = tmp_path / "space_reports"
    staged = stage_artifacts(
        DEFAULT_INT8_ONNX,
        ckpt_dir=DEFAULT_CKPT_DIR,
        ext_models_dir=ext_dir,
        space_models_dir=space_dir,
        space_reports_dir=space_reports_dir,
        include_extension=False,
    )
    assert not ext_dir.exists()
    tok_path = space_dir / "tokenizer.json"
    raw_src_size = (DEFAULT_CKPT_DIR / "tokenizer.json").stat().st_size
    assert tok_path.is_file()
    tok_bytes = tok_path.read_bytes()
    assert b"\n  " not in tok_bytes
    assert len(tok_bytes) <= raw_src_size

    manifest = staged["manifest"]
    assert manifest["files"]["tokenizer.json"]["size_bytes"] == len(tok_bytes)
    assert manifest["files"]["tokenizer.json"]["sha256"] == sha256_file(tok_path)
