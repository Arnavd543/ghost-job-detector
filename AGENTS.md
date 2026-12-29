# AGENTS.md — Ghost-Job & Scam Posting Detector

> Machine-first standing instructions for coding agents working in this repository. Follow the **principle of minimal context**: keep rules concrete, verifiable via commands/tests, and grounded in observed repo constraints. Never duplicate prose that belongs in [PLAN.md](./PLAN.md) or tool configs.

---

## 1. North Star Goal

Ship a **verifiably calibrated, sub-100ms in-browser Ghost-Job & Scam Detector** (Chrome MV3 extension + Hugging Face Space) backed by **objective longitudinal ATS data, reproducible LLM→SLM distillation, and quantized ONNX parity benchmarks**.

Every PR, experiment, or refactor must move at least one of these forward without regressing the others:
1. **Honest Evaluation:** Zero company/temporal leakage; every model change reports PR-AUC, Macro-F1, ECE, and Brier score on the frozen chronological test split.
2. **Edge Feasibility:** The browser bundle stays lightweight (≤ 35 MB INT8 model), runs 100% locally via `chrome.offscreen` (WebGPU → WASM fallback), and never violates MV3 CSP.
3. **Production Engineering Rigor:** Modular Python/TypeScript, typed schemas, deterministic seeds, automated tests, and documented trade-offs—no monolithic Jupyter notebooks.

---

## 2. Core Commands *(Update as Scaffolding Lands)*

```bash
# Python (pipeline / training / eval / export)
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest tests/ -q

# Extension (TypeScript / Vite / MV3)
cd extension && pnpm install && pnpm typecheck && pnpm test && pnpm build
```

---

## 3. Non-Obvious Guardrails & Building Rules

1. **Never scrape LinkedIn or Indeed directly in training pipelines.** Use public ATS JSON endpoints (Greenhouse, Lever, Ashby) with polite rate limiting (≤ 5 req/s, exponential backoff on HTTP 429) + EMSCAD.
2. **Never split randomly.** Always split by **company group AND chronology** (train on earlier timestamps/companies, calibrate on middle window, test on latest unseen window). Any random `train_test_split` in training/eval code is a bug.
3. **Never fit calibrators on train or test.** Temperature scaling / Platt scaling must be fit *strictly* on the held-out calibration split or out-of-fold CV predictions.
4. **Never run ONNX/Transformers.js inside `background.js` (MV3 Service Worker).** All inference must run in `offscreen.html` (`chrome.offscreen`) with local `.wasm`/`.mjs` assets mapped via `web_accessible_resources` (no CDN fetches).
5. **Never trust a quantized model without a parity check.** Every ONNX export must pass `tests/test_onnx_parity.py` (max logit drift check, rank correlation ρ ≥ 0.98, F1 drop ≤ 1.5% vs. FP32 PyTorch).
6. **Never commit raw credentials, PII, or multi-MB model weights to Git.** Store weights/datasets in `data/` or Hugging Face Hub and track manifests/hashes in Git.
7. **Toolchain over prose:** If an agent repeatedly breaks a convention, add a `ruff` rule, `mypy`/TypeScript type, or `pytest` assertion rather than adding another paragraph here.

---

## 4. Testing Practices

Every phase must add or maintain tests across five tiers:

| Tier | Scope | What Must Be Asserted | When to Run |
| :--- | :--- | :--- | :--- |
| **1. Unit & Schema Contracts** | `pipeline/`, `training/`, `extension/src/` | Pydantic/Zod schema validation on ATS JSON payloads, HTML-to-text cleaning, head+tail truncation, feature engineering edge cases (missing salary, null dates, unicode). | Every commit (`pytest -m unit`, `pnpm test`) |
| **2. ML Invariants & Leakage** | `tests/test_ml_invariants.py` | Zero company overlap across train/cal/test; chronological ordering (`max(train.ts) < min(test.ts)`); deterministic seeding; calibration reduces or maintains ECE without inverting AUC; monotonic sanity checks (e.g., 180-day unchanged repost ≥ 3-day fresh req). | Before any training/eval merge |
| **3. Quantization & Export Parity** | `tests/test_onnx_parity.py` | FP32 PyTorch vs. FP32 ONNX (`atol=1e-4`), FP32 PyTorch vs. INT8 ONNX (Spearman ρ ≥ 0.98, F1 drop ≤ 1.5%), and Python ONNX Runtime vs. Node/Browser `onnxruntime-web` output equivalence on 50 golden fixtures. | On every model export |
| **4. Latency & Memory Regression** | `eval/bench_inference.py` | Warm p50/p95 latency, cold load time, and peak RSS/VRAM recorded to JSON; fail CI if p95 regresses > 20% against baseline. | Before extension/Space release |
| **5. Extension E2E (Playwright)** | `extension/tests/` | MV3 extension loads cleanly without CSP errors, `offscreen.html` initializes WebGPU/WASM fallback, mock job page DOM extracts fields and renders a calibrated badge. | Before extension builds/releases |

---

## 5. Bugs & Troubleshooting Log

> **Rule:** Whenever you hit a non-obvious bug (API quirk, ONNX op mismatch, MV3 CSP block, calibration failure), log the **symptom → root cause → verified fix** here in 3–4 lines so future sessions never debug it twice.

### Known Pre-Emptive Gotchas (Verify & Update as Encountered)
* **MV3 Service Worker Kills Model / Missing `navigator.gpu`:**
  * *Symptom:* Repeated 3s cold loads or `navigator.gpu is undefined` in background script.
  * *Fix:* Route all inference to `chrome.offscreen` (`reasons: ['WORKERS']` or `['BLOBS']`) and guard `createDocument` with a singleton promise to prevent race conditions.
* **Transformers.js / ONNX Runtime Web CSP Violation in Chrome MV3:**
  * *Symptom:* `Refused to load script from https://cdn.jsdelivr.net/...` or WASM instantiate failure.
  * *Fix:* Copy `ort-wasm*.wasm` and `.mjs` into `dist/transformers/`, declare under `web_accessible_resources`, and set `env.backends.onnx.wasm.wasmPaths = chrome.runtime.getURL('transformers/')`.
* **Greenhouse / Lever / Ashby Rate Limits (HTTP 429):**
  * *Symptom:* Poller fails mid-run with 429 or empty responses.
  * *Fix:* Enforce per-host token bucket (≤ 5 req/s), honor `Retry-After`, and persist checkpoints per company board so runs resume cleanly.
* **Isotonic Calibration Overfitting on Small Validation Sets:**
  * *Symptom:* Reliability diagram becomes jagged; test Brier score worsens vs. uncalibrated.
  * *Fix:* Default to Temperature Scaling + Platt Scaling; only switch to Isotonic Regression if calibration fold has ≥ 5,000 samples and strictly improves unseen test Brier score.

*(Append newly discovered bugs below this line with date and commit hash.)*

---

## 6. Creating Skills for Repeated Tool Chains

When you notice yourself (or a user) repeating the **same multi-step chain of 3+ tool calls** across sessions (e.g., polling ATS boards + validating schemas + updating DuckDB stats, or exporting PyTorch → INT8 ONNX → running parity tests → copying artifacts into `extension/public/models/`), extract it into a **project-local Skill** rather than bloating `AGENTS.md`.

### Where to Put Project Skills
Create a directory under `.agents/skills/<skill-name>/SKILL.md` (with optional helper scripts in `.agents/skills/<skill-name>/scripts/`).

### Rules for Authoring High-Signal Skills
1. **Trigger criterion:** Only create a skill after a workflow has been executed and verified at least twice, *or* when it has fragile ordering/flags that agents repeatedly get wrong.
2. **Ground in real repo artifacts:** Reference actual scripts, schemas, error payloads, and exact CLI flags from this repo—never write generic LLM prose.
3. **Include explicit verification:** Every skill must end with a deterministic check (exit code, test command, or output invariant) proving the chain succeeded.
4. **Keep `SKILL.md` tight (< 120 lines):**
   ```markdown
   ---
   name: export-and-verify-onnx
   description: Export trained student PyTorch checkpoint to INT8 ONNX, run parity & latency gates, and stage artifacts for the Chrome extension and HF Space.
   ---
   # Steps
   1. Run `uv run python export/to_onnx.py --ckpt <path> --quant int8`
   2. Run `uv run pytest tests/test_onnx_parity.py -q`
   3. Copy verified `.onnx` + `tokenizer.json` to `extension/public/models/` and `space/models/`
   4. Verify bundle size <= 35 MB and record metrics in `eval/reports/latest.json`
   ```
5. **Candidate skills to create as phases mature:**
   * `poll-ats-snapshot` (Phase 1: run ATS pollers + validate parquet schema + log coverage diff)
   * `run-eval-suite` (Phase 3: run chronological eval + generate ECE reliability plot + update benchmark table)
   * `export-and-verify-onnx` (Phase 4: PyTorch → ONNX → INT8 → parity & latency gate → stage for extension)
   * `build-verify-extension` (Phase 5: Vite build + copy WASM assets + Playwright MV3 smoke test)

---

## 7. Phased Implementation Plan (Executing `PLAN.md`)

Do **not** build everything at once. Complete each phase's exit gate before starting the next.

### Phase 0 — Repo Scaffolding & EMSCAD Baseline
* **Build:** `pyproject.toml` (`uv`, `ruff`, `pytest`), directory skeleton, unified Pydantic job-posting schema, EMSCAD loader, and a simple **TF-IDF + LightGBM baseline** with company/time-grouped split logic.
* **Exit Gate:** `uv run pytest` passes; baseline PR-AUC, Macro-F1, and ECE logged to `eval/reports/baseline.json`.

### Phase 1 — Compliant Longitudinal ATS Poller & Lifecycle Tracker
* **Build:** Async pollers for **Greenhouse, Lever, and Ashby** public JSON APIs across a curated seed list of 150–300 tech/enterprise boards, plus a daily/weekly lifecycle tracker computing `first_seen`, `last_seen`, `days_open`, `repost_count`, `content_hash_changes`, and `has_compensation`.
* **Exit Gate:** At least 5,000+ real postings snapshotted into Parquet with unit tests covering API schema drift and HTTP 429 backoff.

### Phase 2 — Hybrid Ground-Truth Labeling & Teacher Distillation Dataset
* **Build:** Combine objective lifecycle signals (stale/evergreen reqs, repost cycles) + EMSCAD scam labels + offline **Teacher** (LLM / `ModernBERT-base`) soft logits with multi-prompt disagreement filtering; create a small manually audited gold test set (200–300 postings).
* **Exit Gate:** Leakage test passes (zero company overlap across train/cal/test); teacher upper-bound metrics logged.

### Phase 3 — Student Distillation, Late Fusion & Calibration
* **Build:** Distill teacher soft logits into `all-MiniLM-L6-v2` (or `DeBERTa-v3-xsmall`) using KL-divergence + task loss with head+tail 512-token truncation; train out-of-fold late-fusion meta-model (text logits + ATS metadata); fit Temperature Scaling + Platt Scaling on the calibration split.
* **Exit Gate:** Student retains ≥ 94% of teacher F1, beats TF-IDF baseline by ≥ +5% PR-AUC, and achieves **ECE ≤ 0.05** with saved reliability diagram.

### Phase 4 — ONNX Export, Quantization & Parity Gate
* **Build:** Export student encoder + meta-model to ONNX, apply dynamic INT8 (and evaluate Q4), run `tests/test_onnx_parity.py` (PyTorch vs. ONNX Runtime Python vs. Node/Web) and latency/size benchmarks.
* **Exit Gate:** Model ≤ 35 MB, F1 drop ≤ 1.5%, Spearman ρ ≥ 0.98, Pareto table updated in `README.md`.

### Phase 5 — Chrome MV3 Extension (Offscreen WebGPU/WASM)
* **Build:** TypeScript + Vite Chrome MV3 extension with:
  * Content scripts for LinkedIn, Greenhouse, Lever, and Ashby job pages
  * Thin Service Worker router + `chrome.storage.session` cache + optional live ATS check
  * `offscreen.html` running `@huggingface/transformers` with locally bundled `.wasm` assets and WebGPU → WASM fallback
  * Clean inline risk badge + expandable top-3 contributing reasons
* **Exit Gate:** Playwright E2E smoke test passes with zero CSP errors; warm inference p95 ≤ 80 ms (WebGPU) / ≤ 200 ms (WASM).

### Phase 6 — Hugging Face Space Demo & Portfolio Polish
* **Build:** Free Hugging Face Space reusing the exact quantized ONNX artifacts (paste URL or JD text → instant calibrated risk score + reason breakdown + latency display), final README Pareto tables, architecture diagram, and 2-minute demo GIF/video.
* **Exit Gate:** Live public URL works in < 10 seconds; all benchmarks in `README.md` match `eval/reports/`.
