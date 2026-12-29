---
name: export-and-verify-onnx
description: Export a trained student PyTorch checkpoint to dynamic INT8 ONNX, enforce parity/size gates, and stage verified artifacts into extension/public/models/ and space/models/.
---

# Export & Verify INT8 ONNX Artifacts

> **Phase 4 status note:** `export/to_onnx.py` and `tests/test_onnx_parity.py` are created during **Phase 4**. Do not fabricate outputs or mark placeholder weights as calibrated until those scripts and real checkpoints exist.

## Pre-Conditions

- Phase 3 student checkpoint trained on the strict **company-grouped + chronological** split.
- Temperature scaling and Platt scaling fit **strictly on the held-out calibration split** (never train or test).
- Final `meta_model.json` exported with `"is_placeholder": false`.

## Steps

1. **Export PyTorch student checkpoint to dynamic INT8 ONNX:**
   ```bash
   uv run python export/to_onnx.py --ckpt <path-to-student-ckpt> --quant int8
   ```
   Confirm logit head ordering matches `meta_model.json`: index `0` = `text_scam_logit`, index `1` = `text_ghost_logit`.

2. **Run quantization & cross-runtime parity gates:**
   ```bash
   uv run pytest tests/test_onnx_parity.py -q
   ```
   All Phase 4 gates must pass before staging:
   - Model size: `student_int8.onnx` **<= 35 MB**
   - FP32 PyTorch vs. FP32 ONNX: `atol=1e-4`
   - FP32 PyTorch vs. INT8 ONNX: **Spearman rho >= 0.98**, **F1 drop <= 1.5%**
   - Python `onnxruntime` vs. Node/browser `onnxruntime-web` parity on 50 golden fixtures

3. **Stage verified artifacts (keep `.onnx` weights out of Git):**
   Copy the verified bundle into both runtime targets:
   - `extension/public/models/` (`student_int8.onnx`, `tokenizer.json`, calibrated `meta_model.json`)
   - `space/models/` (`student_int8.onnx`, `tokenizer.json`, calibrated `meta_model.json`)

   Remember: never commit multi-MB `.onnx` weights to Git; upload Space weights directly to Hugging Face Hub or stage at deploy time.

4. **Record benchmark report & verify Space scorer:**
   - Save real latency/size/parity metrics to `eval/reports/latest.json` (or `eval/reports/onnx.json`).
   - Run the Space test suite against the staged artifacts:
     ```bash
     uv run pytest space/tests/ -q
     ```
   - Verify `space/benchmarks.py` displays real verified numbers with no fabricated values.
