---
name: build-verify-extension
description: Typecheck, test, build the Chrome MV3 extension with npm, and verify local ORT WASM bundling plus strict no-CDN, background zero-ONNX, and content IIFE guardrails.
---

# Build & Verify Chrome MV3 Extension

Use `npm` (not `pnpm`) in this environment. The Vite build pipeline (`extension/scripts/build.mjs`) builds three isolated targets and runs automated MV3 guardrails.

## Steps

1. **Install dependencies (only if `extension/node_modules/` is missing):**
   ```bash
   cd extension && npm install
   ```

2. **Typecheck, run unit tests, and build `dist/`:**
   ```bash
   cd extension && npm run typecheck && npm test && npm run build
   ```
   What `npm run build` (`extension/scripts/build.mjs`) performs in order:
   1. Ensures icons exist under `public/icons/icon-{16,48,128}.png` (runs `scripts/generate-icons.mjs` if missing).
   2. Builds popup + offscreen pages (`vite.config.ts`).
   3. Builds self-contained MV3 background service worker (`vite.background.config.ts` -> `dist/background.js`).
   4. Builds self-contained IIFE content script (`vite.content.config.ts` -> `dist/content.js`).
   5. Copies matching `ort-wasm*.{wasm,mjs}` assets from `node_modules/onnxruntime-web/dist` into `dist/transformers/`.
   6. Enforces MV3 guardrails across `dist/`:
      - **No-CDN check:** rejects `cdn.jsdelivr.net` and `unpkg.com` in `.js/.mjs/.cjs/.html/.css/.json`.
      - **Background zero-ONNX check:** rejects `onnxruntime-web`, `InferenceSession`, `PreTrainedTokenizer`, and `@huggingface/transformers` in `dist/background.js`.
      - **Content IIFE check:** rejects ES `import`/`export` statements and dynamic `import(` in `dist/content.js`.

3. **Run artifact verification suite against the fresh `dist/`:**
   ```bash
   cd extension && npx vitest run tests/build_artifacts.test.ts
   ```
   Confirms valid MV3 `manifest.json` CSP (`'self'` and `'wasm-unsafe-eval'`, no `http(s)://`), `dist/transformers/ort-wasm*.{wasm,mjs}` present, zero duplicate WASM files in `dist/assets/`, valid `dist/models/meta_model.json`, and zero inline `<script>` bodies in `popup.html`/`offscreen.html`.
