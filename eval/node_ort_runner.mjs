import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, '..');
const ortDistDir = resolve(repoRoot, 'extension/node_modules/onnxruntime-web/dist');
const ort = await import(pathToFileURL(resolve(ortDistDir, 'ort.node.min.mjs')).href);

function parseArgs(argv) {
  let inputFile = null;
  for (let i = 2; i < argv.length; i += 1) {
    if (argv[i] === '--input' && i + 1 < argv.length) {
      inputFile = argv[i + 1];
      i += 1;
    }
  }
  return { inputFile };
}

function readPayload(inputFile) {
  const raw = inputFile
    ? readFileSync(inputFile, 'utf-8')
    : readFileSync(0, 'utf-8');
  return JSON.parse(raw);
}

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  const idx = (sorted.length - 1) * (p / 100);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  const weight = idx - lo;
  return sorted[lo] * (1 - weight) + sorted[hi] * weight;
}

function buildFeeds(sample, inputNames) {
  const seqLen = sample.input_ids.length;
  const inputIds = BigInt64Array.from(sample.input_ids, (id) => BigInt(id));
  const attentionMask = BigInt64Array.from(sample.attention_mask, (v) => BigInt(v));

  const feeds = {
    input_ids: new ort.Tensor('int64', inputIds, [1, seqLen]),
    attention_mask: new ort.Tensor('int64', attentionMask, [1, seqLen]),
  };

  if (inputNames.includes('token_type_ids')) {
    const tti = sample.token_type_ids
      ? BigInt64Array.from(sample.token_type_ids, (v) => BigInt(v))
      : new BigInt64Array(seqLen).fill(0n);
    feeds.token_type_ids = new ort.Tensor('int64', tti, [1, seqLen]);
  }
  return feeds;
}

function extractLogits(outputs, outputNames) {
  const name = outputNames[0];
  const tensor = name ? outputs[name] : Object.values(outputs)[0];
  if (!tensor) {
    throw new Error('ONNX model returned no output tensors');
  }
  return Array.from(tensor.data, (v) => Number(v));
}

async function main() {
  const { inputFile } = parseArgs(process.argv);
  const payload = readPayload(inputFile);
  const { modelPath, mode = 'parity' } = payload;

  // Configure WASM single-threaded local runtime (no CDN, no worker proxy in Node)
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = pathToFileURL(ortDistDir + '/').href;

  const modelBytes = new Uint8Array(readFileSync(modelPath));

  const tLoadStart = performance.now();
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
  const coldLoadMs = performance.now() - tLoadStart;

  const inputNames = Array.from(session.inputNames);
  const outputNames = Array.from(session.outputNames);

  if (mode === 'probe') {
    const sample = payload.fixtures[0];
    const feeds = buildFeeds(sample, inputNames);
    const outputs = await session.run(feeds);
    const logits = extractLogits(outputs, outputNames);
    const result = {
      ok: logits.length >= 2 && logits.every((v) => Number.isFinite(v)),
      runtime: 'onnxruntime-web',
      backend: 'wasm',
      nodeVersion: process.version,
      coldLoadMs,
      inputNames,
      outputNames,
      logits,
    };
    process.stdout.write(JSON.stringify(result) + '\n');
    return;
  }

  if (mode === 'parity') {
    const allLogits = [];
    for (const sample of payload.fixtures) {
      const feeds = buildFeeds(sample, inputNames);
      const outputs = await session.run(feeds);
      allLogits.push(extractLogits(outputs, outputNames));
    }
    const result = {
      ok: true,
      runtime: 'onnxruntime-web',
      backend: 'wasm',
      nodeVersion: process.version,
      coldLoadMs,
      inputNames,
      outputNames,
      logits: allLogits,
    };
    process.stdout.write(JSON.stringify(result) + '\n');
    return;
  }

  if (mode === 'benchmark') {
    const samples = payload.samples;
    const nWarmup = Number(payload.nWarmup ?? 10);
    const nRuns = Number(payload.nRuns ?? 100);

    for (let i = 0; i < nWarmup; i += 1) {
      const sample = samples[i % samples.length];
      const feeds = buildFeeds(sample, inputNames);
      await session.run(feeds);
    }

    const latenciesMs = [];
    for (let i = 0; i < nRuns; i += 1) {
      const sample = samples[i % samples.length];
      const feeds = buildFeeds(sample, inputNames);
      const t0 = performance.now();
      await session.run(feeds);
      latenciesMs.push(performance.now() - t0);
    }

    const sorted = [...latenciesMs].sort((a, b) => a - b);
    const mean = latenciesMs.reduce((acc, v) => acc + v, 0) / Math.max(1, latenciesMs.length);
    const result = {
      ok: true,
      runtime: 'onnxruntime-web',
      backend: 'wasm',
      nodeVersion: process.version,
      coldLoadMs,
      nWarmup,
      nRuns,
      warmP50Ms: percentile(sorted, 50),
      warmP95Ms: percentile(sorted, 95),
      warmMeanMs: mean,
      warmMinMs: sorted[0] ?? 0,
      warmMaxMs: sorted[sorted.length - 1] ?? 0,
      latenciesMs,
    };
    process.stdout.write(JSON.stringify(result) + '\n');
    return;
  }

  throw new Error(`Unknown mode: ${mode}`);
}

main().catch((err) => {
  const payload = {
    ok: false,
    error: err instanceof Error ? `${err.name}: ${err.message}` : String(err),
    stack: err instanceof Error ? err.stack : undefined,
  };
  process.stdout.write(JSON.stringify(payload) + '\n');
  process.exit(1);
});
