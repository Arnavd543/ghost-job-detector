import { execFileSync } from 'node:child_process';
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
} from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, '..');
const distDir = resolve(rootDir, 'dist');
const transformersDistDir = resolve(distDir, 'transformers');
const ortDistDir = resolve(rootDir, 'node_modules/onnxruntime-web/dist');

function runNode(scriptPath, args = []) {
  execFileSync(process.execPath, [scriptPath, ...args], {
    cwd: rootDir,
    stdio: 'inherit',
  });
}

// 1. Ensure icons exist
const iconsReady = ['16', '48', '128'].every((s) =>
  existsSync(resolve(rootDir, `public/icons/icon-${s}.png`)),
);
if (!iconsReady) {
  console.log('[build] Generating MV3 extension icons...');
  runNode(resolve(__dirname, 'generate-icons.mjs'));
}

// 2. Build Vite targets (pages first with emptyOutDir, then self-contained background & content)
const viteBin = resolve(rootDir, 'node_modules/vite/bin/vite.js');
console.log('[build] Building popup + offscreen pages...');
runNode(viteBin, ['build', '--config', 'vite.config.ts']);

console.log('[build] Building self-contained MV3 background service worker...');
runNode(viteBin, ['build', '--config', 'vite.background.config.ts']);

console.log('[build] Building self-contained IIFE content script...');
runNode(viteBin, ['build', '--config', 'vite.content.config.ts']);

// 3. Copy matching onnxruntime-web WASM + MJS runtime assets to dist/transformers/
mkdirSync(transformersDistDir, { recursive: true });
const ortFiles = readdirSync(ortDistDir).filter((name) =>
  /^ort-wasm.*\.(wasm|mjs)$/.test(name),
);
if (ortFiles.length === 0) {
  throw new Error(`No ort-wasm*.{wasm,mjs} files found in ${ortDistDir}`);
}
for (const fileName of ortFiles) {
  copyFileSync(join(ortDistDir, fileName), join(transformersDistDir, fileName));
}
console.log(`[build] Copied ${ortFiles.length} ORT WASM/MJS assets to dist/transformers/`);

// 4. Verify MV3 / No-CDN guardrails across dist/
function walkFiles(dir) {
  const results = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const stat = statSync(full);
    if (stat.isDirectory()) {
      results.push(...walkFiles(full));
    } else {
      results.push(full);
    }
  }
  return results;
}

const allDistFiles = walkFiles(distDir);
const forbiddenPatterns = [
  { name: 'cdn.jsdelivr.net', re: /cdn\.jsdelivr\.net/i },
  { name: 'unpkg.com', re: /unpkg\.com/i },
];

for (const filePath of allDistFiles) {
  if (!/\.(js|mjs|cjs|html|css|json)$/.test(filePath)) continue;
  const content = readFileSync(filePath, 'utf8');
  for (const pat of forbiddenPatterns) {
    if (pat.re.test(content)) {
      throw new Error(`MV3 no-CDN check failed: found "${pat.name}" in ${filePath}`);
    }
  }
}

// Verify background.js has zero ONNX / Transformers runtime imports
const bgCode = readFileSync(resolve(distDir, 'background.js'), 'utf8');
for (const forbidden of ['onnxruntime-web', 'InferenceSession', 'PreTrainedTokenizer', '@huggingface/transformers']) {
  if (bgCode.includes(forbidden)) {
    throw new Error(`MV3 background guardrail failed: found "${forbidden}" in dist/background.js`);
  }
}

// Verify content.js is a self-contained IIFE with no ES import/export statements
const contentCode = readFileSync(resolve(distDir, 'content.js'), 'utf8');
if (/^\s*(import|export)\s/m.test(contentCode) || /\bimport\s*\(/.test(contentCode)) {
  throw new Error('MV3 content script guardrail failed: ES import/export detected in dist/content.js');
}

// 5. Print summary of built file sizes
console.log('[build] Build verification passed! Output summary:');
let totalBytes = 0;
for (const filePath of allDistFiles.sort()) {
  const bytes = statSync(filePath).size;
  totalBytes += bytes;
  const rel = filePath.slice(distDir.length + 1);
  const mb = (bytes / (1024 * 1024)).toFixed(2);
  const kb = (bytes / 1024).toFixed(1);
  console.log(`  ${rel.padEnd(52)} ${bytes >= 1024 * 1024 ? `${mb} MB` : `${kb} KB`}`);
}
console.log(`[build] Total dist size: ${(totalBytes / (1024 * 1024)).toFixed(2)} MB`);
