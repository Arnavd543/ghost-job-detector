---
title: Ghost-Job & Scam Posting Detector
emoji: 👻
colorFrom: indigo
colorTo: slate
sdk: gradio
sdk_version: "5.29.0"
app_file: app.py
pinned: false
license: mit
short_description: Calibrated ONNX detector for ghost jobs & employment scams
---

# Ghost-Job & Scam Posting Detector

Interactive demo for the **Ghost-Job & Scam Posting Detector** — a calibrated, late-fusion ML system that scores job postings for both **ghost-job risk** (stale, evergreen, or inactive requisitions) and **employment scam risk**.

This Space reuses the exact scoring math, feature extraction, and calibration spec (`meta_model.json`) shipped in the companion Chrome MV3 extension.

## Run Locally

```bash
pip install -r space/requirements.txt
python space/app.py
```

By default, if `space/models/student_int8.onnx` and `space/models/tokenizer.json` are not yet staged, the app degrades cleanly to **metadata-only fallback scoring** with a visible status banner.

## Staging Phase 4 ONNX Artifacts

Once Phase 4 export and parity checks pass (`tests/test_onnx_parity.py`), stage the verified artifacts into `space/models/`:

- `space/models/student_int8.onnx` (≤ 35 MB dynamic INT8 student encoder)
- `space/models/tokenizer.json` (matching fast tokenizer config)
- `space/models/meta_model.json` (calibrated late-fusion weights, temperatures, Platt params, with `"is_placeholder": false`)

Do **not** commit multi-MB `.onnx` weights directly to Git; upload them to the Hugging Face Space/Model repository or stage them at deploy time.

## Benchmarks

The **Model Benchmarks & Trade-offs** tab reads live metrics from `eval/reports/*.json` (or `space/reports/*.json` when packaged standalone) and marks uncompleted phases as `Pending Phase 3/4`. No metrics are fabricated.

## Privacy

- All scoring runs on CPU inside this Space (or 100% locally in your browser via the Chrome MV3 extension's `chrome.offscreen` WebGPU/WASM runtime).
- Submitted job descriptions are **not** stored, logged to disk, or sent to third-party LLM APIs.
- When you paste a **Greenhouse, Lever, or Ashby** URL, only that public ATS JSON endpoint is queried (6s timeout) to verify liveness, posting age, and disclosed compensation.
