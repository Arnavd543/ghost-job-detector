# Ghost-Job & Scam Posting Detector — Technical Plan

> **Project Goal:** Build an open-source, privacy-preserving, in-browser ML system (Chrome MV3 extension + Hugging Face Space demo) that detects **ghost jobs** (stale, evergreen, or non-hiring requisitions) and **employment scams** in real time using **ATS ground-truth verification, LLM-to-SLM knowledge distillation, late-fusion tabular+text modeling, probability calibration, and quantized ONNX/WebGPU browser inference**.

---

## 1. Problem Grounding & Empirical Evidence

Online job boards have decoupled from real hiring demand:
* **ATS Platform Data (Greenhouse):** Internal Greenhouse platform data reports that **18%–22%** of hosted job openings in a given quarter behave as ghost postings or close without resulting in a hire—driven largely by evergreen pipelines, frozen budgets, and stale requisitions left open by HR teams. [[1]](#references)
* **Macro Labor Disconnect (Revelio Labs / Bloomberg):** Workforce analytics from Revelio Labs documented a structural decline in the US **hires-to-postings ratio from ~0.75 in 2018 to below 0.5**, proving that advertised openings no longer map 1:1 to active hiring. [[2]](#references)
* **Academic Estimates (arXiv):** Recent empirical work (*"Why is it so hard to find a job now? Enter Ghost Jobs"*) combining Glassdoor reviews with LLM-BERT classifiers estimates up to **21% of job ads** are ghost jobs, distorting job-search duration and labor metrics. [[3]](#references)
* **Employment Scams (EMSCAD):** Vidros et al. (*Future Internet*, 2017) introduced the **Employment Scam Aegean Dataset (EMSCAD)**—17,880 real job postings (17,014 legitimate, 866 fraudulent)—establishing that textual syntax + structural metadata strongly separate recruitment fraud from legitimate roles. [[4]](#references)

**Why existing solutions fall short:**
1. **Cloud LLM wrappers** leak browsing/resume context, incur per-page API cost, and suffer 2–5s latency.
2. **Heuristic-only browser extensions** only check posting age or keyword blocklists, missing nuanced boilerplate, cross-board reposting, and subtle scam copy.
3. **Academic EMSCAD-only models** train on 2012–2014 data and only detect *scams*—they cannot detect modern *ghost jobs* (legitimate companies leaving frozen/evergreen requisitions open for months).

---

## 2. System Architecture

### 2.1 End-to-End Offline Training & Distillation Pipeline

```mermaid
flowchart LR
    subgraph Ingestion ["1. Longitudinal Data Ingestion (ToS-Compliant)"]
        GH["Greenhouse JSON API"] --> ETL["Snapshot Poller (Daily/Weekly)"]
        LV["Lever JSON API"] --> ETL
        AS["Ashby JSON API"] --> ETL
        EM["EMSCAD Dataset (17.8k)"] --> Norm["Unified Parquet Schema"]
        ETL --> Track["Lifecycle Tracker (first_seen, reposts, hash diffs)"]
        Track --> Norm
    end

    subgraph Labeling ["2. Hybrid Ground-Truth & Teacher Distillation"]
        Norm --> Obj["Objective Signals (staleness, repost cycles, ATS liveness)"]
        Norm --> Teacher["Teacher Ensemble (Frontier LLM / ModernBERT-Large)"]
        Teacher --> Disagree["Disagreement Filter + Soft Logits"]
        Obj --> FusionLabels["Weak + Objective Label Store"]
        Disagree --> FusionLabels
    end

    subgraph Training ["3. Student Distillation & Late Fusion"]
        FusionLabels --> Split["Time + Company-Grouped Split (Train / Cal / Test)"]
        Split --> Student["Distilled Student Encoder (MiniLM-L6 / 22M)"]
        Split --> Tab["Structured Metadata Features"]
        Student --> OOF["Out-of-Fold Text Logits"]
        OOF --> Meta["Late-Fusion Meta-Model (LightGBM / Logistic)"]
        Tab --> Meta
        Meta --> Cal["Post-Hoc Calibration (Temp Scaling / Platt on Cal Split)"]
    end

    subgraph Export ["4. Quantization & Parity Gate"]
        Student --> ONNX["ONNX Export + Dynamic INT8 / Q4"]
        Meta --> MetaExport["Compact JSON / ONNX Meta-Scorer"]
        ONNX --> Parity["Parity & Latency Gate (F1 drop <= 1.5%, ECE <= 0.05)"]
        MetaExport --> Parity
    end
```

### 2.2 In-Browser Chrome MV3 Runtime Architecture

Chrome Manifest V3 (MV3) terminates background Service Workers after ~30 seconds of inactivity, causing multi-second cold-reload penalties for ONNX models, and restricts `navigator.gpu` (WebGPU) access inside Service Workers. [[8]](#references) [[9]](#references) We therefore use the **Chrome Offscreen Document Pattern**:

```mermaid
sequenceDiagram
    participant Page as Job Board DOM (LinkedIn / Greenhouse / Lever / Ashby)
    participant CS as Content Script (DOM Extractor)
    participant SW as MV3 Service Worker (Thin Router + Cache)
    participant ATS as Public ATS JSON API (Optional Liveness Check)
    participant OS as Offscreen Document (chrome.offscreen)
    participant ORT as ONNX Runtime Web (WebGPU -> WASM)

    Page->>CS: User opens job posting
    CS->>CS: Extract title, JD text, company, posted date, URL
    CS->>SW: sendMessage(EXTRACT_AND_SCORE)
    SW->>SW: Check chrome.storage.session cache (by content hash)
    par Optional Live ATS Verification
        SW->>ATS: GET public board JSON (Greenhouse/Lever/Ashby)
        ATS-->>SW: Active/Missing + posted_at + compensation flags
    and On-Device ML Inference
        SW->>OS: Ensure offscreen.html active & forward payload
        OS->>ORT: Run INT8/Q4 Student Encoder + Meta-Fusion + Calibration
        ORT-->>OS: Calibrated P(ghost), P(scam), top reason signals, latency_ms
        OS-->>SW: Structured ScoreResult
    end
    SW-->>CS: Render non-intrusive badge + expandable reason breakdown
```

---

## 3. Design Decisions, Alternatives Considered & Cited Rationale

Every architectural choice below is grounded in empirical benchmarks and platform documentation rather than defaults.

### Decision 1: Longitudinal Public ATS APIs + EMSCAD (vs. Scraping LinkedIn/Indeed Directly)
* **Chosen:** Daily/weekly snapshots of **Greenhouse, Lever, and Ashby public JSON Job Board APIs** combined with **EMSCAD** (for scam detection transfer) and a small manually audited gold test set.
  * Greenhouse: `GET https://boards-api.greenhouse.io/v1/boards/{board_token}/jobs?content=true` (no auth required). [[11]](#references)
  * Lever: `GET https://api.lever.co/v0/postings/{site}?mode=json` (no auth; ~10 req/s sustained rate limit). [[12]](#references)
  * Ashby: `GET https://api.ashbyhq.com/posting-api/job-board/{board_name}?includeCompensation=true` (no auth; edge-cached). [[13]](#references)
* **Rejected Alternatives:**
  * *Scraping LinkedIn/Indeed HTML directly:* Violates platform ToS, breaks constantly with anti-bot DOM obfuscation, and lacks stable requisition IDs.
  * *EMSCAD alone:* 2012–2014 dataset focused on recruitment fraud; cannot represent modern evergreen/frozen ghost jobs. [[4]](#references)
* **Why this wins:** Public ATS APIs are explicitly designed for external consumption, yield clean JSON, and give **objective longitudinal ground truth** (exact requisition duration, content-hash stability, delete-and-repost cycles, compensation transparency)—avoiding circular "LLM judging LLM" labels.

### Decision 2: Teacher→Student Distillation into a 22M-Param Encoder (vs. Cloud API or In-Browser 1B+ LLM)
* **Chosen:** Offline **Teacher** (frontier LLM / `ModernBERT-large` for long-context 8,192-token JDs) distilling soft probability distributions + reason tags into a compact **Student Encoder** (`all-MiniLM-L6-v2` / `DeBERTa-v3-xsmall`, ~22M params, **~23 MB INT8 ONNX**), with head+tail truncation (first 256 + last 256 tokens) so requirements + boilerplate/legal footers are both captured.
* **Benchmark & Paper Backing:**
  * **ModernBERT** (Warner et al., 2024) handles 8,192 tokens natively with RoPE and FlashAttention-2 (2–3× faster on GPU than legacy encoders), making it ideal as an offline long-context teacher/upper-bound baseline, but at 149M–395M params (~150–400 MB even quantized) it is heavy for instant Chrome extension cold-starts. [[5]](#references)
  * **MiniLM** (Wang et al., 2020; ~22M–33M params) is specifically engineered via deep self-attention distillation for minimal latency and tiny memory footprints on edge/CPU/WASM targets. [[6]](#references)
  * **Soft-label knowledge distillation** (Hinton et al., 2015) transfers teacher uncertainty ("dark knowledge") to small students, routinely retaining 95%+ of teacher classification performance at 10–50× lower latency. [[7]](#references)
* **Required Ablation:** We explicitly benchmark **Teacher (ModernBERT-base 8k / LLM) vs. Student FP32 vs. Student INT8 ONNX vs. Student Q4 ONNX** on the same time-split test set to publish an honest **Accuracy/F1 vs. Latency vs. Bundle Size Pareto curve**.

### Decision 3: Two-Stage Late Fusion (vs. Concatenating Raw Embeddings into LightGBM)
* **Chosen:** **Two-Stage Late Fusion (Stacking)** — out-of-fold calibrated logits from the text student encoder are combined with structured metadata features (posting age, repost count, ATS liveness flag, compensation presence, JD-to-template similarity, title/level vagueness) inside a regularized **LightGBM** or **Logistic Regression** meta-model.
* **Rejected Alternative:** *Early fusion* (concatenating 384-d or 768-d dense transformer embeddings directly with ~15 sparse tabular columns inside LightGBM).
* **Why this wins:** Industry benchmarks and tabular-multimodal literature consistently show that raw high-dimensional dense embeddings overwhelm sparse tabular features during tree splitting, causing overfitting and slow training. [[14]](#references) Late fusion also keeps the browser runtime modular: the text encoder produces 3–5 interpretable sub-scores + logits, and the lightweight meta-model executes in **<1 ms** in JavaScript/ONNX with full feature attribution (SHAP / linear contributions) for user-facing explanations.

### Decision 4: Held-Out Time-Split Probability Calibration (Temperature Scaling + Platt Scaling)
* **Chosen:** **Temperature Scaling** on neural text logits + **Platt Scaling (Logistic Calibration)** on the final fused risk score, fit **strictly on a chronological held-out calibration split** (never on train or test), evaluated via **Expected Calibration Error (ECE)**, **Brier Score**, and **Reliability Diagrams**.
* **Rejected Alternative:** *Isotonic Regression* as the default calibrator.
* **Why this wins:** Neural networks and GBDTs are notoriously overconfident. [[15]](#references) Temperature scaling (Guo et al., ICML 2017) is a single-parameter monotonic rescaling that preserves ROC-AUC while sharply reducing ECE. [[15]](#references) Non-parametric isotonic regression overfits aggressively on smaller validation sets (<2,000–5,000 samples), producing jagged reliability curves; we only enable isotonic calibration if our calibration fold exceeds 5,000 labeled examples and beats Platt scaling on unseen test Brier score. [[16]](#references)

### Decision 5: Chrome MV3 Offscreen Document + Locally Bundled ONNX/WASM + WebGPU Fallback
* **Chosen:** Run `@huggingface/transformers` (ONNX Runtime Web) inside a `chrome.offscreen` document with **WebGPU → WASM graceful fallback**, bundling all `ort-wasm*.wasm` and `.mjs` files locally under `dist/transformers/` via `web_accessible_resources`.
* **Rejected Alternatives:**
  * *Running inference in `background.js` (Service Worker):* Terminated after ~30s idle (forcing 2–4s model reloads) and lacks reliable `navigator.gpu` access. [[8]](#references) [[9]](#references)
  * *Fetching WASM/ONNX runtime from a CDN:* Blocked by Chrome MV3 Content Security Policy (CSP). [[10]](#references)
* **Companion Demo:** Deploy the exact same ONNX model + fusion pipeline to a free **Hugging Face Space** so recruiters/hiring managers can paste any job posting URL or text and test it in 10 seconds without installing a Chrome extension.

---

## 4. Evaluation Harness & Success Metrics

A project only stands out to MLE hiring managers if it measures **failure modes, calibration, and systems constraints**—not just headline accuracy.

| Category | Metric | Target / Gate |
| :--- | :--- | :--- |
| **Classification Quality** | Macro-F1 & PR-AUC (separate for *Ghost* vs. *Scam*) | Beat TF-IDF + LightGBM baseline by ≥ +5% PR-AUC |
| **Calibration** | Expected Calibration Error (ECE, 10 bins) & Brier Score | ECE ≤ 0.05 on chronological held-out test set |
| **Distillation Retention** | Student F1 / Teacher F1 ratio | ≥ 94% of teacher F1 |
| **Quantization Parity** | Max logit drift & F1 drop (FP32 PyTorch → INT8 ONNX) | F1 drop ≤ 1.5%, rank correlation ρ ≥ 0.98 |
| **Browser Inference Latency** | Cold load & warm p50 / p95 inference latency | Cold load ≤ 3s; Warm p95 ≤ 80 ms (WebGPU) / ≤ 200 ms (WASM) |
| **Bundle & Memory Footprint** | Quantized model size & offscreen tab RAM | Model ≤ 35 MB (INT8); Peak RAM ≤ 250 MB |
| **Leakage Prevention** | Split discipline | Strict **company-grouped + chronological split** (zero same-company leakage across train/test) |

---

## 5. Repository Layout (Target)

```text
ghost-job-detector/
├── PLAN.md                     # Architecture, cited rationale, benchmarks, roadmap
├── README.md                   # Executive summary, live demo, Pareto tables
├── AGENTS.md                   # North star, rules, testing, troubleshooting, skills
├── pyproject.toml              # Python dependencies (uv/pip), ruff, mypy, pytest
├── data/                       # Gitignored raw/processed parquet snapshots + datasheets
├── pipeline/                   # ATS pollers (Greenhouse/Lever/Ashby), EMSCAD loader, lifecycle tracker
├── training/                   # Teacher labeling, KD student training, late fusion, calibration
├── eval/                       # Chronological eval harness, ECE/Brier plots, Pareto benchmark scripts
├── export/                     # PyTorch -> ONNX export, INT8/Q4 quantization, parity tests
├── extension/                  # Chrome MV3 extension (TypeScript + Vite + Transformers.js + Offscreen)
├── space/                      # Hugging Face Space demo (Gradio/FastAPI using same ONNX artifacts)
└── tests/                      # Unit, schema/contract, ML invariant, quantization parity, E2E tests
```

---

## 6. References

1. **Greenhouse Software (2024–2025).** *Candidate Experience & Ghost Jobs Platform Reports* (18%–22% quarterly ghost-posting rate). https://www.greenhouse.com/
2. **Revelio Labs & Bloomberg (2024).** *Workforce Intelligence: Hires-to-Postings Ratio Analysis* (decline from 0.75 in 2018 to <0.5). https://www.reveliolabs.com/
3. **arXiv (2024–2025).** *Why is it so hard to find a job now? Enter Ghost Jobs* (Glassdoor + LLM-BERT prevalence estimate up to 21%). https://arxiv.org/
4. **Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017).** *Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset (EMSCAD).* Future Internet, 9(1), 6. DOI: https://doi.org/10.3390/fi9010006
5. **Warner, B., et al. (2024).** *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference (ModernBERT).* arXiv:2412.13663.
6. **Wang, W., et al. (2020).** *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.* NeurIPS 2020. arXiv:2002.10957.
7. **Hinton, G., Vinyals, O., & Dean, J. (2015).** *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531.
8. **Chrome Developers Documentation.** *Manifest V3 Service Worker Lifecycle & `chrome.offscreen` API.* https://developer.chrome.com/docs/extensions/reference/api/offscreen
9. **Hugging Face Transformers.js v3 Documentation.** *WebGPU & Chrome Extension Offscreen Document Architecture.* https://huggingface.co/docs/transformers.js
10. **ONNX Runtime Web Documentation.** *Local WASM Asset Bundling & CSP Compliance.* https://onnxruntime.ai/docs/tutorials/web/
11. **Greenhouse Job Board API Docs.** `boards-api.greenhouse.io/v1/boards/{token}/jobs`. https://developers.greenhouse.io/job-board.html
12. **Lever Postings API Docs.** `api.lever.co/v0/postings/{site}`. https://github.com/lever/postings-api
13. **Ashby Public Job Board API Docs.** `api.ashbyhq.com/posting-api/job-board/{name}`. https://developers.ashbyhq.com/docs/public-job-posting-api
14. **AutoGluon / Multimodal Tabular-Text Fusion Best Practices.** Late fusion & dimensionality bottlenecks for GBDTs on dense embeddings. https://auto.gluon.ai/
15. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017. arXiv:1706.04599.
16. **Scikit-Learn Probability Calibration Guide.** *Platt Scaling vs. Isotonic Regression & Brier Score Decomposition.* https://scikit-learn.org/stable/modules/calibration.html
