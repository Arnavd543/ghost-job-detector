# Ghost-Job & Scam Posting Detector

> **100% local, privacy-preserving Chrome Extension (ONNX / WebGPU) + Hugging Face Space that flags ghost jobs and employment scams in real time—powered by longitudinal ATS tracking, knowledge distillation, late-fusion modeling, and calibrated risk scoring.**

[![Status](https://img.shields.io/badge/status-phases%200%E2%80%935%20complete%20%7C%20space%20ready%20locally-brightgreen)]()
[![Runtime](https://img.shields.io/badge/inference-ONNX%20%7C%20WebGPU%20%7C%20WASM-green)]()
[![Model](https://img.shields.io/badge/INT8%20ONNX-22.09%20MB-blue)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey)]()

---

## Why This Exists

Roughly **1 in 5 online job postings** fail to translate into active hiring—either because they are **ghost jobs** (evergreen talent pools, frozen budgets, stale requisitions) or **employment scams** harvesting PII. Existing browser tools rely on brittle keyword heuristics or send your browsing data to paid cloud LLMs.

This project solves both the **data problem** and the **inference problem**:
1. **Objective Longitudinal Signals:** Tracks public ATS JSON boards (**Greenhouse, Lever, Ashby**) into Parquet (`22,860` real postings across 128 companies in the current snapshot) to capture objective requisition lifecycles (`days_open`, staleness proxy `days_open >= 90`, repost cycles, live ATS verification) alongside **EMSCAD** (`17,880` postings, employment-scam benchmark).
2. **Distilled On-Device ML:** Distills `distilroberta-base` (82.1M params) into a **22.7M-parameter `all-MiniLM-L6-v2` student encoder (22.09 MB QInt8 per-channel ONNX)** fused with structured ATS/page metadata via a calibrated late-fusion meta-model.
3. **Zero-Backend, Private Inference:** Runs entirely inside the browser via a **Chrome Manifest V3 Offscreen Document** (`WebGPU` with automatic `WASM` fallback)—zero API keys, zero server cost, zero external CDN URLs, zero browsing data leaving your machine.

---

## Architecture Overview

```mermaid
flowchart LR
    DOM["Job Posting Page<br/>(LinkedIn / Greenhouse / Lever / Ashby)"] --> CS["Content Script<br/>DOM Extractor"]
    CS --> SW["MV3 Service Worker<br/>Router + Session Cache"]
    SW --> ATS["Public ATS API<br/>(Optional Liveness Check)"]
    SW --> OS["Offscreen Document<br/>ONNX Runtime Web (WebGPU / WASM)"]
    OS --> Enc["Distilled INT8 Student Encoder<br/>(22.09 MB, Text Logits)"]
    Enc --> Meta["Calibrated Late-Fusion Meta-Model<br/>(Text + ATS Metadata)"]
    ATS --> Meta
    Meta --> UI["Badge + Calibrated Risk Score<br/>+ Top Contributing Reasons"]
```

For full architectural trade-offs, research citations, and evaluation methodology, see [PLAN.md](./PLAN.md).

---

## Benchmarks & Trade-offs

All metrics below are measured on the **exact same frozen company-grouped test splits** (zero company overlap across train/cal/test): **EMSCAD `n=2,602` (`172` pos, 6.61%)** and **ATS `n=3,344` (`1,371` pos, 41.00%, single-snapshot `days_open >= 90` proxy)**. Temperature scaling, Platt scaling, and optimal-F1 thresholds are fit **strictly on the held-out calibration split**.

Source reports: [baseline.json](./eval/reports/baseline.json) · [teacher.json](./eval/reports/teacher.json) · [distillation.json](./eval/reports/distillation.json) · [onnx_benchmarks.json](./eval/reports/onnx_benchmarks.json)

| Model / Variant | Context | Size | Ghost PR-AUC | Ghost ECE (↓) | Scam PR-AUC | Scam ECE (↓) | Scam Macro-F1 | Warm p95 (512 tok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + LightGBM (Baseline, calibrated)¹ | 512 words (H+T) | — | 0.5081 | 0.0648 | **0.7084** | 0.0279 | 0.7844 | — |
| Offline Teacher (`distilroberta-base`, 82.1M, bf16)² | 256 (H+T) | ~164 MB (bf16) | **0.5265** | **0.0331** | 0.5970 | 0.0804 | 0.7671 | — |
| Student No-KD (`all-MiniLM-L6-v2`, 22.7M, temp-scaled) | 512 (H+T) | 86.66 MB | 0.4723 | 0.0685 | 0.6512 | 0.0503 | **0.8149** | — |
| Distilled Student (FP32 PyTorch, text temp-scaled)³ | 512 (H+T) | 86.66 MB | 0.5010 | 0.0774 | 0.6328 | **0.0254** | 0.7954 | — |
| Distilled Student (FP32 PyTorch, fused meta @cal-opt)⁴ | 512 (H+T) | 86.66 MB | 0.5010 | 0.0747 | 0.6237 | 0.0367 | 0.7879 | — |
| Distilled Student (FP32 ONNX, Python ORT CPU) | 512 (H+T) | 86.79 MB | 0.5010 | 0.0774 | 0.6328 | **0.0254** | 0.7954 | 37.4 ms (cold 80.3 ms) |
| **Distilled Student (INT8 ONNX, Python ORT CPU)** | 512 (H+T) | **22.09 MB** | 0.5024 | 0.0775 | 0.6328 | **0.0254** | 0.7954 | **36.7 ms** (cold **40.0 ms**) |
| **Distilled Student (INT8 ONNX, fused meta @cal-opt)** | 512 (H+T) | **22.09 MB** | 0.5024 | 0.0745 | 0.6227 | 0.0367 | 0.7851 | — |
| **Distilled Student (INT8 ONNX, Node WASM 1-thread)⁵** | 512 (H+T) | **22.09 MB** | *(same graph)* | *(same graph)* | *(same graph)* | *(same graph)* | *(same graph)* | 349.1 ms (cold 193.0 ms) |
| Distilled Student (INT8 ONNX, Browser WebGPU) | 512 (H+T) | **22.09 MB** | — | — | — | — | — | *Not yet benchmarked in headless Node* |

¹ Uncalibrated TF-IDF + LightGBM baseline achieved EMSCAD `Macro-F1 = 0.8280`, `ECE = 0.0280`, `Brier = 0.0314` and ATS `Macro-F1 = 0.5248`, `ECE = 0.1144`, `Brier = 0.2490` at `thr=0.5`.
² Teacher fell back from `ModernBERT-base` (16 GB M4 OOM at `bsz=32 len=768`, 3.69 s/step at `bsz=16 len=512 bf16`) and `deberta-v3-small` (missing `sentencepiece`/`tiktoken`) to `distilroberta-base` (28.9M trainable params, `freeze_bottom_layers=2`, 2 epochs).
³ Re-evaluated with `batch_size=1` in `eval/bench_inference.py` (`onnx_benchmarks.json`) for exact apples-to-apples parity with ONNX (`distillation.json` batched evaluation: EMSCAD `PR-AUC=0.6322, ECE=0.0253`; ATS `PR-AUC=0.5008, ECE=0.0775`).
⁴ Cal-optimal decision thresholds loaded strictly from `distillation.json` (`emscad=0.175`, `ats=0.35` fused; `emscad=0.94`, `ats=0.52` text temp-scaled). Fused INT8 post-audit metrics: EMSCAD `PR-AUC=0.6227`, `ROC-AUC=0.8915`, `Macro-F1@opt=0.7851`, `ECE=0.0367`; ATS `PR-AUC=0.5024`, `Macro-F1@opt=0.5617`, `ECE=0.0745`, `Brier=0.2418`. Fused FP32 row uses `batch_size=1` (`onnx_benchmarks.json`) for parity with INT8. File sizes use binary MiB (`22.09 MiB` = `23.17 MB` decimal = `23,167,096 B`).
⁵ Single-threaded `onnxruntime-web@1.31.1` WASM SIMD in Node `v24.9.0` (`n_warmup=10`, `n_runs=100` real 512-token samples; `p50=293.2 ms`, `p95=349.1 ms`, cold `193.0 ms`). WebGPU and 4-thread COOP/COEP WASM require a browser context and are not yet benchmarked.

### ONNX Quantization, Compression & Parity Summary

Selected quantization: **`QuantType.QInt8` with `per_channel=True`** (opset 17, single-file, zero external `.onnx.data`). `qint8_per_channel` reduced PyTorch→ORT max logit drift **4.6×** vs default `quint8_per_tensor` (`0.1072` vs `0.4903` on 48 golden fixtures) at identical size (`22.09 MB`) and latency.

| Check | Measured Value | Target / Gate | Status |
| :--- | :--- | :---: | :---: |
| INT8 ONNX file size | **22.09 MB** (`23,167,096 B`, **3.92×** vs PyTorch / **3.93×** vs FP32 ONNX) | `<= 35 MB` | PASS |
| FP32 PyTorch ↔ FP32 ONNX (`n=5,946`) | max abs diff `8.66e-6` scam / `4.05e-6` ghost (mean `9.88e-7`) | `<= 1e-4` | PASS |
| INT8 ONNX ↔ FP32 PyTorch (`n=5,946`) | Spearman ρ **`0.9992`** scam / **`0.9994`** ghost (mean diff `0.0233`) | `>= 0.98` | PASS |
| INT8 Macro-F1 drop (8 checks: text/fused × thr0.5/opt) | **`0.0028` max drop** (range `-0.0061` to `0.0028`) | `<= 0.015` | PASS |
| FP32 Python ORT (`1.32.0`) ↔ Node WASM (`1.31.1`, `n=25`) | max abs diff **`3.81e-6`** (mean `8.51e-7`) | `< 1e-2` | PASS |
| INT8 Python ORT (`1.32.0`) ↔ Node WASM (`1.31.1`, `n=25`) | max abs diff `0.761` (mean `0.075`), ρ `0.9985` scam / `0.9823` ghost | `< 1e-2` | FAIL* |
| EMSCAD test ECE (INT8 text / fused meta) | **`0.0254`** / **`0.0367`** | `<= 0.05` | PASS |
| ATS test ECE (INT8 text / fused meta, single snapshot) | `0.0775` / `0.0745` (Brier `0.2435` / `0.2418`) | `<= 0.05` | PARTIAL** |
| Single-thread Node WASM INT8 warm p95 (512 tok) | `349.1 ms` (Python ORT CPU p95: **`36.7 ms`**) | `<= 200 ms` | PARTIAL*** |

\* Expected platform kernel variance across `onnxruntime 1.32.0` (ARM64 NEON) vs `onnxruntime-web 1.31.1` (WASM SIMD `mlas`) `DynamicQuantizeLinear`/`MatMulInteger` rounding; FP32 ONNX matches to `3.81e-6`, proving graph and I/O parity.
\** Single-snapshot ATS proxy (`days_open >= 90`) has substantial label noise & platform confounding (see below); multi-snapshot longitudinal data is required for lower ghost-head ECE.
\*** Measured single-threaded in headless Node; Chrome WebGPU and multi-threaded WASM are not yet benchmarked.

---

## What Worked, What Didn't & Key Trade-offs

* **Knowledge Distillation Lift on ATS vs Sparse Baseline Strength on EMSCAD:** Distilling from `distilroberta-base` improved student ATS PR-AUC by **`+2.85 pp`** over training without KD (`0.5008` vs `0.4723` text-only; `kd_retention` vs teacher = `0.9511` PR-AUC / `1.0127` fused opt-F1). Conversely, on 2012–2014 EMSCAD fraud, sparse TF-IDF + LightGBM (`0.7084` PR-AUC) beat both the 256-tok teacher (`0.5970`) and 512-tok student (`0.6328`), showing exact lexical fraud phrases remain a strong signal on that benchmark.
* **Teacher Hardware Trade-off (`ModernBERT-base` OOM → `distilroberta-base`):** On a 16 GB Apple M4, `ModernBERT-base` OOMed at `bsz=32, len=768` (`20.07 GiB` allocated) and ran at `3.69 s/step` at `bsz=16, len=512 bf16` (~110 min/epoch); `deberta-v3-small` lacked `sentencepiece`/`tiktoken`. Switching to `distilroberta-base` (82.1M, 3.6× student, `len=256` H+T, `bf16`, `freeze_bottom_layers=2`) brought training to `~10 min/epoch`.
* **Platform Confounding & Missing Salary Disclosure in ATS Data:** Across the `22,860`-row ATS snapshot, `has_compensation` is **`0.00%`** on Greenhouse (`14,397` rows), `19.49%` on Lever (`2,052` rows), and `56.98%` on Ashby (`6,411` rows), while the `days_open >= 90` stale proxy rate is **`74.85%`** on Lever vs `32.10%` on Greenhouse and `34.78%` on Ashby. Treating missing salary or ATS age naively without per-platform context risks learning board-level artifacts.
* **Single-Snapshot `days_open` Leakage Avoidance:** With one ATS snapshot, `days_open = snapshot_ts - posted_at` is strictly monotonic with `posted_at`, so chronological splitting leaves 0 positives in cal/test. Offline training uses strict company-grouped splits and **excludes `days_open`** from the offline ghost meta-head, keeping `repost_signal` (`+0.6`) and `ats_missing` (`+1.2`) as documented runtime priors until multi-snapshot history accrues.
* **Double-Platt Calibration Collapse Fix:** Fitting a second Platt layer on top of already-calibrated probabilities compressed predictions toward the base rate. Keeping a single temperature-scaling / Platt pass fit strictly on the held-out calibration split (`platt_a=1.0, platt_b=0.0` in `meta_model.json`) resolved it.
* **Zero-CDN MV3 Offscreen Bundling & Pure-TS Tokenizer:** Replaced `@huggingface/transformers` completely with a zero-dependency pure-TS WordPiece tokenizer (`extension/src/wordpiece.ts`), bundled only the JSEP ORT WASM/MJS runtime under `dist/transformers/` (deduplicated via `dedupeOrtWasmPlugin`), and eliminated all external CDN literals. Total extension `dist/` dropped from `111.06 MiB` to **`51.21 MiB`** (`53.70 MB` decimal; `offscreen.js` dropped from `1.24 MB` to **`426.2 KiB`**; model itself is `22.09 MiB`, JSEP WASM is `28.15 MiB`).
* **Dynamic INT8 Cross-Runtime Rounding:** Every `quantize_dynamic` configuration tested diverges `> 1e-2` between ARM64 NEON Python ORT and WASM SIMD `onnxruntime-web` (while FP32 matches to `3.81e-6`). We selected `QInt8` per-channel for 4.6× lower quantization drift vs `QUInt8` while logging the cross-runtime delta honestly.

---

## Live Demo & Quickstart

* **Web Demo (`space/`):** Local Gradio app complete and tested (`space/app.py`, loads staged `space/models/student_int8.onnx` with real `space/reports/*.json`). *Public Hugging Face Space URL pending push.*
* **Chrome Extension (`extension/`):** MV3 extension builds cleanly with zero CDN URLs and passes real `onnxruntime-web` WASM inference tests against `dist/models/student_int8.onnx`.

### Commands
```bash
# 1. Python setup, lint, and full test suite (always set OMP_NUM_THREADS=1 on macOS)
uv sync
uv run ruff check . && uv run ruff format --check .
OMP_NUM_THREADS=1 uv run pytest tests/ space/tests/ -q

# 2. Export INT8 ONNX, stage into extension/ & space/, and run full benchmarks
OMP_NUM_THREADS=1 uv run python -m export.to_onnx --stage
OMP_NUM_THREADS=1 uv run python -m eval.bench_inference

# 3. Chrome MV3 extension (typecheck, build dist/, and run Vitest + WASM integration tests)
cd extension && npm install && npm run typecheck && npm run build && npm test

# 4. Run local Gradio demo (reuses staged space/models/ & space/reports/)
uv run python space/app.py
```

---

## Roadmap

- [x] **Phase 0:** Repo scaffolding, schema contracts, CI/linting, EMSCAD & ATS TF-IDF + LightGBM baseline
- [x] **Phase 1:** ToS-compliant ATS poller (Greenhouse, Lever, Ashby) + lifecycle tracker (`22,860` real postings snapshotted)
- [x] **Phase 2:** Teacher soft-labeling (`distilroberta-base`) and leakage-free company-grouped splits (zero overlap)
- [x] **Phase 3:** Knowledge distillation (`all-MiniLM-L6-v2`) + late-fusion meta-model + calibration (temperature/Platt)
- [x] **Phase 4:** Single-file ONNX export, `QInt8` per-channel quantization (`22.09 MB`), parity & latency benchmark suite
- [x] **Phase 5:** Chrome MV3 extension (`chrome.offscreen` + WebGPU/WASM fallback + zero-CDN local build + WASM tests)
- [ ] **Phase 6:** Hugging Face Space app (`space/`) & benchmarks complete locally; public HF Space URL deployment pending push

---

## Documentation

* [PLAN.md](./PLAN.md) — Cited research, system diagrams, design trade-offs, and evaluation gates
* [AGENTS.md](./AGENTS.md) — North star goal, engineering guardrails, testing practices, troubleshooting log, and phased execution plan
