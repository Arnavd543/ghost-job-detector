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

## 2. Core Commands

```bash
# Python (pipeline / training / eval / export) — always set OMP_NUM_THREADS=1 on macOS
uv sync
uv run ruff check . && uv run ruff format --check .
OMP_NUM_THREADS=1 uv run pytest tests/ space/tests/ -q
OMP_NUM_THREADS=1 uv run python -m export.to_onnx --stage
OMP_NUM_THREADS=1 uv run python -m eval.bench_inference
uv run python space/app.py

# Extension (TypeScript / Vite / MV3) — use npm (not pnpm)
cd extension && npm install && npm run typecheck && npm run build && npm test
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
| **1. Unit & Schema Contracts** | `pipeline/`, `training/`, `extension/src/` | Pydantic/Zod schema validation on ATS JSON payloads, HTML-to-text cleaning, head+tail truncation, feature engineering edge cases (missing salary, null dates, unicode). | Every commit (`pytest -m unit`, `npm test`) |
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

### Verified Bugs & Gotchas Log
* **MV3 CDN Literal in `@huggingface/transformers` (2026-12-29):**
  * *Symptom:* `dist/` fails MV3 no-CDN check due to embedded `https://cdn.jsdelivr.net/npm/@huggingface/transformers@...` fallback strings.
  * *Root cause:* Library bundles a hardcoded CDN default for `wasmPaths`.
  * *Fix:* `stripCdnUrlsPlugin` in `extension/vite.config.ts` rewrites CDN literals to `""` and `inference.ts` explicitly points `ort.env.wasm.wasmPaths` to `chrome.runtime.getURL('transformers/')`.
* **Duplicate ORT WASM Binaries in `dist/assets/` (2026-12-29):**
  * *Symptom:* Vite emits duplicate hashed `ort-wasm*.wasm` copies under `dist/assets/` alongside `dist/transformers/`, bloating the bundle and risking mismatched assets.
  * *Root cause:* `onnxruntime-web` references its `.wasm` files as Vite assets.
  * *Fix:* `stripCdnUrlsPlugin.generateBundle` deletes `assets/ort-wasm*.wasm`, rewrites references to `transformers/ort-wasm-simd-threaded.jsep.wasm`, and `build_artifacts.test.ts` asserts zero duplicates in `dist/assets/`.
* **Hex HTML Entities (`&#x...;`) in Job Descriptions (2026-12-29):**
  * *Symptom:* Raw HTML fragments from Greenhouse/Ashby APIs leave literal `&#x21;` / `&#39;` entities in extracted text.
  * *Root cause:* Basic named-entity replace regexes omit numeric hex/decimal entities.
  * *Fix:* Added explicit decimal/hex entity decoding (+ `html.unescape` fallback in `space/scorer.py`) matching `extension/src/extractors/utils.ts`.
* **macOS LightGBM + PyTorch OpenMP `SIGSEGV` (2026-12-29):**
  * *Symptom:* Combining LightGBM and PyTorch in the same Python/pytest process segfaults on macOS ARM64.
  * *Root cause:* Conflicting OpenMP runtimes (`libomp` / thread pool contention).
  * *Fix:* Always run pytest and mixed ML scripts with `OMP_NUM_THREADS=1`.
* **MPS Dynamic-Length Fragmentation / `ModernBERT-base` 16 GB OOM (2026-12-29):**
  * *Symptom:* `ModernBERT-base` OOMed on 16 GB Apple M4 at `bsz=32, len=768` (`20.07 GiB` allocated) and ran at `3.69 s/step` at `bsz=16, len=512 bf16`; `deberta-v3-small` failed tokenizer load (no `sentencepiece`/`tiktoken`).
  * *Root cause:* Unpadded dynamic MPS allocations fragment memory and 149M/8k attention exceeds 16 GB budget.
  * *Fix:* Selected `distilroberta-base` (82.1M, `len=256` H+T, `bf16`, `freeze_bottom_layers=2`, `~10 min/epoch`) and rounded dynamic padding lengths up to multiples of 8.
* **Double-Platt Calibration Collapse (2026-12-29):**
  * *Symptom:* Probabilities compressed tightly toward the base rate with degraded test Macro-F1.
  * *Root cause:* Fitting a second Platt scaling layer on top of already temperature/Platt-calibrated outputs.
  * *Fix:* Fit a single temperature-scaling / Platt pass strictly on the held-out `cal` split (`meta_model.json` stores `platt_a=1.0, platt_b=0.0` when fused logit is already calibrated).
* **Single-Snapshot `days_open` Monotonicity Leakage (2026-12-29):**
  * *Symptom:* Chronological splitting on a single ATS snapshot places 0 positives (`days_open >= 90`) in cal/test.
  * *Root cause:* `days_open = snapshot_ts - posted_at` is strictly monotonic with `posted_at` without longitudinal history.
  * *Fix:* Use strict company-grouped splits in single-snapshot mode, exclude `days_open` from offline text/meta training, and keep `repost_signal`/`ats_missing` as documented runtime priors. Multi-snapshot data auto-switches to chronological splits.
* **Greenhouse / Lever Platform Confounding (2026-12-29):**
  * *Symptom:* `has_compensation` is `0.00%` on Greenhouse (`14,397` rows), `19.49%` on Lever (`2,052`), and `56.98%` on Ashby (`6,411`); `days_open >= 90` rate is `74.85%` on Lever vs `32.10%` Greenhouse / `34.78%` Ashby.
  * *Root cause:* Public board API schemas and enterprise recruiting practices differ sharply across ATS vendors.
  * *Fix:* Track per-source metrics (`ats_by_source`) in reports and avoid naive global salary/staleness thresholds without platform context.
* **JS `Math.round` Half-Up vs Python Banker's Rounding (2026-12-29):**
  * *Symptom:* Minor 0.001 feature parity mismatches on `compute_urgent_language_score` / `compute_boilerplate_ratio` tie boundaries.
  * *Root cause:* Python's built-in `round()` uses round-half-to-even; JS `Math.round()` uses half-up.
  * *Fix:* Use `math.floor(x * 1000.0 + 0.5) / 1000.0` in `training/dataset.py` and `space/scorer.py`.
* **PyTorch 2.16 `torch.onnx.export` Split External Data (2026-12-29):**
  * *Symptom:* Default `torch.onnx.export` (new `torch.export` dynamo exporter) can emit opset 18 graphs with external `.onnx.data` sidecars incompatible with single-file browser bundling.
  * *Root cause:* PyTorch 2.9+ defaults to `dynamo=True`.
  * *Fix:* Pass `dynamo=False, opset_version=17` in `export/to_onnx.py` and consolidate if a `.data` sidecar appears; verified single-file `student_fp32.onnx` (`has_external_data: false`, `8.66e-6` max diff vs PyTorch).
* **`quant_pre_process` Symbolic Shape Inference Failure & `.data` Leak (2026-12-29):**
  * *Symptom:* `onnxruntime.quantization.shape_inference.quant_pre_process` raises `Exception: Incomplete symbolic shape inference` and leaves a 90 MB temp `.data` file in CWD.
  * *Root cause:* Incomplete symbolic inference on BERT opset-17 graph exported from `sdpa` attention.
  * *Fix:* Skip `quant_pre_process` in `export/to_onnx.py` (`skip_symbolic_shape=True` produced identical parity); use `quantize_dynamic(..., weight_type=QuantType.QInt8, per_channel=True)` directly.
* **Dynamic INT8 Cross-Runtime Rounding Delta (2026-12-29):**
  * *Symptom:* Dynamic INT8 differs `0.761` max (`0.075` mean; ρ `0.9985/0.9823`) between Python ORT CPU `1.32.0` (ARM64 NEON) and `onnxruntime-web 1.31.1` (WASM SIMD `mlas`) on 25 fixtures, while FP32 matches to `3.81e-6`.
  * *Root cause:* Platform-specific `DynamicQuantizeLinear`/`MatMulInteger` rounding kernels.
  * *Fix:* Documented honestly in `eval/reports/onnx_benchmarks.json` (`pass_1e2: false` for INT8, `true` for FP32). Selected `QInt8` (`per_channel=True`) for 4.6× lower drift vs `QUInt8` (`0.1072` vs `0.4903`).
* **Vitest `jsdom` vs Node Environment for `onnxruntime-web` (2026-12-29):**
  * *Symptom:* Running `onnxruntime-web` WASM tests inside Vitest's default `jsdom` environment breaks typed-array/WASM loading.
  * *Root cause:* `extension/vitest.config.ts` defaults to `environment: 'jsdom'`.
  * *Fix:* Add `// @vitest-environment node` at the top of `extension/tests/onnx_integration.test.ts` and configure `wasmPaths` to `pathToFileURL(dist/transformers/)`.
* **Train-Serve Text Formatting & `cls_token_id` Truncation Parity (2026-12-30):**
  * *Symptom:* Browser/Space text inputs diverged from training text format (`company` header and `8,000`-char cap) and risked dropping `[CLS]`/`[SEP]` when special token IDs were not passed.
  * *Root cause:* `training/dataset.py` formats strictly as `f"{title.strip()}\n{description.strip()}"` up to `32,000` chars; `truncate_head_tail_token_ids` only preserves special tokens when `cls_token_id`/`sep_token_id` are supplied.
  * *Fix:* Aligned `extension/src/inference.ts` and `space/scorer.py` to `${title.trim()}\n${description.trim()}` (max `32,000` chars, no company prefix) and always pass `cls_token_id`/`sep_token_id` from the active tokenizer.
* **`has_compensation` Sign Constraint & Unknown `days_open_log` Neutralization (2026-12-30):**
  * *Symptom:* Unconstrained logistic meta-regression can assign a positive weight to `has_compensation` (confounded by ATS vendor salary-disclosure rates), and defaulting unknown `daysOpen` to hardcoded `2.5` against a real train mean of `4.2026` injected a `-0.596` ghost-score bias.
  * *Root cause:* Vendor confounding in `meta_model.json` and stale fallback constant mismatched with `feature_stats.days_open_log.mean`.
  * *Fix:* Enforce `has_compensation <= 0.0` (and scam-head sign constraints) in `training/fusion.py`, and neutralize unknown `daysOpen` to `active_spec.feature_stats.days_open_log.mean` in both `space/scorer.py` and `extension/src/inference.ts` (exact `0.0` z-score contribution).
* **WebGPU / ONNX Runtime `session.run()` Concurrency & Tensor Leaks (2026-12-30):**
  * *Symptom:* Concurrent tab messages hitting the offscreen document risk overlapping `session.run()` calls on shared WebGPU/WASM execution buffers and leaking `BigInt64Array` / GPU tensors.
  * *Root cause:* `onnxruntime-web` `InferenceSession.run()` is not safely re-entrant across concurrent calls, and input/output tensors require explicit `.dispose()`.
  * *Fix:* Wrap `session.run()` in a promise-chain mutex (`withInferMutex`) in `extension/src/inference.ts` and call `tensor.dispose?.()` on every feed and output tensor in `finally`.
* **JSEP-Only WASM Bundling & `dedupeOrtWasmPlugin` (2026-12-30):**
  * *Symptom:* Bundling all 4 ORT WASM variants plus Vite's duplicate `assets/ort-wasm*.wasm` copy inflated `extension/dist/` to `111.06 MiB` and `offscreen.js` to `1.24 MB`.
  * *Root cause:* `@huggingface/transformers` dependency bloat and `onnxruntime-web` referencing `.wasm` via `new URL(..., import.meta.url)`.
  * *Fix:* Removed `@huggingface/transformers`, copied only `ort-wasm-simd-threaded.jsep.{wasm,mjs}` in `extension/scripts/build.mjs`, and kept `dedupeOrtWasmPlugin` in `extension/vite.config.ts` to redirect references to `transformers/ort-wasm-simd-threaded.jsep.wasm` (`dist/` now `51.21 MiB`, `offscreen.js` `426.2 KiB`).
* **Pure-TS WordPiece `added_tokens` & `\f`/`\v` Control-Char Parity (2026-12-30):**
  * *Symptom:* Naive JS regex tokenization splits `added_tokens` incorrectly and treats `\f`/`\v` as whitespace (since JS `\s` matches them), diverging from Rust `tokenizers` `BertNormalizer`.
  * *Root cause:* `BertNormalizer` classifies `\f`/`\v` as Unicode `Cc` control chars (stripped, keeping only `\t`, `\n`, `\r`) and matches `added_tokens` longest-first prior to normalization.
  * *Fix:* `extension/src/wordpiece.ts` splits `added_tokens` longest-first before `normalize()` and strips all `[\p{Cc}\p{Cf}]` except `\t`/`\n`/`\r`, verified by `extension/tests/wordpiece_parity.test.ts`.
* **Lever `lists` & Greenhouse `min_cents` Extraction Quirks (2026-12-30):**
  * *Symptom:* Lever postings omit key requirements/compensation stored inside the `lists` array, and Greenhouse pay-range payloads report salary in `min_cents`/`max_cents` integers.
  * *Root cause:* Vendor JSON schema differences between board list and detail endpoints.
  * *Fix:* Concatenate Lever `lists` section text/items and divide Greenhouse `min_cents` by `100.0` in both `pipeline/ats_poller.py` and `space/ats_fetch.py`.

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

### Phase 0 — Repo Scaffolding & EMSCAD Baseline *(Complete)*
* **Build:** `pyproject.toml` (`uv`, `ruff`, `pytest`), directory skeleton, unified Pydantic job-posting schema, EMSCAD loader, and a simple **TF-IDF + LightGBM baseline** with company/time-grouped split logic.
* **Exit Gate:** `uv run pytest` passes; baseline PR-AUC, Macro-F1, and ECE logged to `eval/reports/baseline.json`.

### Phase 1 — Compliant Longitudinal ATS Poller & Lifecycle Tracker *(Complete — single snapshot `22,860` postings)*
* **Build:** Async pollers for **Greenhouse, Lever, and Ashby** public JSON APIs across a curated seed list of 150–300 tech/enterprise boards, plus a daily/weekly lifecycle tracker computing `first_seen`, `last_seen`, `days_open`, `repost_count`, `content_hash_changes`, and `has_compensation`.
* **Exit Gate:** At least 5,000+ real postings snapshotted into Parquet with unit tests covering API schema drift and HTTP 429 backoff.

### Phase 2 — Hybrid Ground-Truth Labeling & Teacher Distillation Dataset *(Complete)*
* **Build:** Combine objective lifecycle signals (stale/evergreen reqs, repost cycles) + EMSCAD scam labels + offline **Teacher** (`distilroberta-base`, 82.1M) soft logits; company-grouped leakage-free splits.
* **Exit Gate:** Leakage test passes (zero company overlap across train/cal/test); teacher upper-bound metrics logged to `eval/reports/teacher.json`.

### Phase 3 — Student Distillation, Late Fusion & Calibration *(Complete)*
* **Build:** Distill teacher soft logits into `all-MiniLM-L6-v2` (22.7M) using KL-divergence + task loss with head+tail 512-token truncation; train out-of-fold late-fusion meta-model (text logits + ATS metadata); fit Temperature Scaling + Platt Scaling on the calibration split.
* **Exit Gate:** Logged to `eval/reports/distillation.json` + reliability diagrams. EMSCAD ECE `0.0254` text / `0.0360` fused (beats `0.05` target); ATS single-snapshot ECE `0.0745`.

### Phase 4 — ONNX Export, Quantization & Parity Gate *(Complete)*
* **Build:** Single-file opset-17 ONNX export + dynamic `QInt8` per-channel quantization (`22.09 MB`), `tests/test_onnx_parity.py`, and `eval/bench_inference.py` (`eval/reports/onnx_benchmarks.json`).
* **Exit Gate:** Size `22.09 MB <= 35 MB`, F1 max drop `0.0000 <= 1.5%`, Spearman ρ `0.9992 / 0.9994 >= 0.98`, `README.md` Pareto table updated.

### Phase 5 — Chrome MV3 Extension (Offscreen WebGPU/WASM) *(Complete — local build & tests verified)*
* **Build:** TypeScript + Vite Chrome MV3 extension with:
  * Content scripts for LinkedIn, Greenhouse, Lever, and Ashby job pages
  * Thin Service Worker router + `chrome.storage.session` cache + optional live ATS check
  * `offscreen.html` running `@huggingface/transformers` + `onnxruntime-web` with locally bundled `.wasm` assets (`dist/transformers/`, zero CDN URLs) and WebGPU → WASM fallback
  * Clean inline risk badge + expandable top-3 contributing reasons
* **Exit Gate:** `npm run typecheck && npm run build && npm test` passes (`81/81`, real WASM integration test against `dist/models/student_int8.onnx`).

### Phase 6 — Hugging Face Space Demo & Portfolio Polish *(Local complete; public HF Space push pending)*
* **Build:** Free Hugging Face Space app (`space/`) reusing the exact staged quantized ONNX artifacts and `space/reports/*.json` benchmarks (`space/app.py` tested locally, 26 passed).
* **Exit Gate:** Public HF Space URL deployment pending user push; all benchmarks in `README.md` match `eval/reports/*.json`.
