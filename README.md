# Ghost-Job & Scam Posting Detector

> **100% local, privacy-preserving Chrome Extension (ONNX / WebGPU) + Hugging Face Space that flags ghost jobs and employment scams in real time—powered by longitudinal ATS tracking, LLM-to-SLM knowledge distillation, late-fusion modeling, and calibrated risk scoring.**

[![Status](https://img.shields.io/badge/status-in%20development-blue)]()
[![Runtime](https://img.shields.io/badge/inference-ONNX%20%7C%20WebGPU%20%7C%20WASM-green)]()
[![License](https://img.shields.io/badge/license-MIT-lightgrey)]()

---

## Why This Exists

Roughly **1 in 5 online job postings** fail to translate into active hiring—either because they are **ghost jobs** (evergreen talent pools, frozen budgets, stale requisitions) or **employment scams** harvesting PII. Existing browser tools rely on brittle keyword heuristics or send your browsing data to paid cloud LLMs.

This project solves both the **data problem** and the **inference problem**:
1. **Objective Longitudinal Signals:** Tracks public ATS JSON boards (**Greenhouse, Lever, Ashby**) over time to capture real requisition lifecycles (staleness, delete-and-repost cycles, content-hash churn, live ATS verification) alongside the **EMSCAD** employment-scam benchmark.
2. **Distilled On-Device ML:** Distills a large teacher model into a **~22M-parameter student encoder (~23 MB INT8 ONNX)** fused with structured ATS metadata via a calibrated late-fusion meta-model.
3. **Zero-Backend, Private Inference:** Runs entirely inside the browser via a **Chrome Manifest V3 Offscreen Document** (`WebGPU` with automatic `WASM` fallback)—zero API keys, zero server cost, zero browsing data leaving your machine.

---

## Architecture Overview

```mermaid
flowchart LR
    DOM["Job Posting Page<br/>(LinkedIn / Greenhouse / Lever / Ashby)"] --> CS["Content Script<br/>DOM Extractor"]
    CS --> SW["MV3 Service Worker<br/>Router + Session Cache"]
    SW --> ATS["Public ATS API<br/>(Optional Liveness Check)"]
    SW --> OS["Offscreen Document<br/>ONNX Runtime Web (WebGPU / WASM)"]
    OS --> Enc["Distilled INT8 Student Encoder<br/>(Text Logits)"]
    Enc --> Meta["Calibrated Late-Fusion Meta-Model<br/>(Text + ATS Metadata)"]
    ATS --> Meta
    Meta --> UI["Badge + Calibrated Risk Score<br/>+ Top Contributing Reasons"]
```

For full architectural trade-offs, research citations, and evaluation methodology, see [PLAN.md](./PLAN.md).

---

## Benchmarks & Trade-offs *(Populated as Phases Complete)*

| Model / Variant | Context | Model Size | Ghost PR-AUC | Scam PR-AUC | ECE (↓) | Warm p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + LightGBM (Baseline) | Full | ~5 MB | *TBD* | *TBD* | *TBD* | *TBD* |
| ModernBERT-base (Offline Teacher) | 8,192 | ~300 MB | *TBD* | *TBD* | *TBD* | *TBD* |
| Distilled Student (FP32 PyTorch) | 512 (H+T) | ~90 MB | *TBD* | *TBD* | *TBD* | *TBD* |
| **Distilled Student (INT8 ONNX WebGPU)** | 512 (H+T) | **~23 MB** | *TBD* | *TBD* | *TBD* | *TBD* |
| **Distilled Student (INT8 ONNX WASM)** | 512 (H+T) | **~23 MB** | *TBD* | *TBD* | *TBD* | *TBD* |

---

## Live Demo & Quickstart

* **Web Demo (No Install):** *Hugging Face Space link — coming in Phase 6*
* **Chrome Extension (Local Dev):** *Build instructions will be added in Phase 5 (`extension/`)*

### Development Setup *(Planned)*
```bash
# Python ML pipeline & eval harness
uv sync
uv run pytest

# Chrome MV3 extension
cd extension && pnpm install && pnpm build
```

---

## Roadmap

- [ ] **Phase 0:** Repo scaffolding, schema contracts, CI/linting, EMSCAD baseline
- [ ] **Phase 1:** ToS-compliant ATS poller (Greenhouse, Lever, Ashby) + longitudinal lifecycle tracker
- [ ] **Phase 2:** Teacher soft-labeling, disagreement filtering, and company/time-grouped splits
- [ ] **Phase 3:** Knowledge distillation (student encoder) + late-fusion meta-model + calibration (ECE/Brier)
- [ ] **Phase 4:** ONNX export, INT8/Q4 quantization, parity & latency benchmark suite
- [ ] **Phase 5:** Chrome MV3 extension (`chrome.offscreen` + WebGPU/WASM fallback + UI explanations)
- [ ] **Phase 6:** Hugging Face Space live demo, ablation write-up, and release polish

---

## Documentation

* [PLAN.md](./PLAN.md) — Cited research, system diagrams, design trade-offs, and evaluation gates
* [AGENTS.md](./AGENTS.md) — North star goal, engineering guardrails, testing practices, troubleshooting log, and phased execution plan
