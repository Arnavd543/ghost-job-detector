import * as ort from 'onnxruntime-web';
import {
  extractFeatures,
  NEUTRAL_DAYS_OPEN_LOG,
  truncateHeadTailTokenIds,
} from './extractors/features';
import { DEFAULT_META_MODEL, scoreWithMetaModel } from './meta_scorer';
import type {
  AtsVerification,
  ExecutionBackend,
  ExtractedJob,
  MetaModelSpec,
  RuntimeStatus,
  ScoreResult,
} from './types';
import { type TokenizerJson, WordPieceTokenizer } from './wordpiece';

const MAX_RAW_INPUT_CHARS = 32_000;

interface EngineState {
  initialized: boolean;
  initPromise: Promise<void> | null;
  metaSpec: MetaModelSpec;
  session: ort.InferenceSession | null;
  tokenizer: WordPieceTokenizer | null;
  backend: ExecutionBackend;
  modelMode: 'onnx' | 'heuristic_fallback';
  webgpuAvailable: boolean;
  onnxPresent: boolean;
  coldLoadMs?: number;
  notice?: string;
}

const state: EngineState = {
  initialized: false,
  initPromise: null,
  metaSpec: DEFAULT_META_MODEL,
  session: null,
  tokenizer: null,
  backend: 'heuristic',
  modelMode: 'heuristic_fallback',
  webgpuAvailable: false,
  onnxPresent: false,
  notice: undefined,
};

let inferChain: Promise<unknown> = Promise.resolve();

function withInferMutex<T>(fn: () => Promise<T>): Promise<T> {
  const next = inferChain.then(fn, fn);
  inferChain = next.then(
    () => undefined,
    () => undefined,
  );
  return next;
}

function getExtensionUrl(path: string): string {
  return chrome.runtime.getURL(path);
}

async function detectWebGpu(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } }).gpu;
    if (!gpu || typeof gpu.requestAdapter !== 'function') return false;
    const adapter = await gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function loadMetaModelSpec(): Promise<MetaModelSpec> {
  try {
    const res = await fetch(getExtensionUrl('models/meta_model.json'));
    if (!res.ok) return DEFAULT_META_MODEL;
    const data: unknown = await res.json();
    if (data && typeof data === 'object' && 'scam_head' in data && 'ghost_head' in data) {
      return data as MetaModelSpec;
    }
  } catch {
    // Fall back safely to compiled default meta-model spec
  }
  return DEFAULT_META_MODEL;
}

async function fetchBinaryOptional(relativePath: string): Promise<ArrayBuffer | null> {
  try {
    const res = await fetch(getExtensionUrl(relativePath));
    if (!res.ok) return null;
    const buf = await res.arrayBuffer();
    return buf.byteLength > 0 ? buf : null;
  } catch {
    return null;
  }
}

async function fetchJsonOptional(relativePath: string): Promise<unknown | null> {
  try {
    const res = await fetch(getExtensionUrl(relativePath));
    if (!res.ok) return null;
    return await res.json();
  } catch {
    return null;
  }
}

function configureOrtWasm(): void {
  ort.env.wasm.wasmPaths = getExtensionUrl('transformers/');
  ort.env.wasm.proxy = false;
  ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? 4 : 1;
}

async function initializeEngineInternal(): Promise<void> {
  const start = performance.now();
  configureOrtWasm();

  const [metaSpec, webgpuAvailable] = await Promise.all([
    loadMetaModelSpec(),
    detectWebGpu(),
  ]);

  state.metaSpec = metaSpec;
  state.webgpuAvailable = webgpuAvailable;

  // Probe local model artifacts — gracefully stay in heuristic mode when absent
  const [modelBuffer, tokenizerJson] = await Promise.all([
    fetchBinaryOptional('models/student_int8.onnx'),
    fetchJsonOptional('models/tokenizer.json'),
  ]);

  if (!modelBuffer || !tokenizerJson) {
    state.onnxPresent = Boolean(modelBuffer);
    state.session = null;
    state.tokenizer = null;
    state.backend = 'heuristic';
    state.modelMode = 'heuristic_fallback';
    state.coldLoadMs = Math.round((performance.now() - start) * 100) / 100;
    state.notice = !modelBuffer
      ? 'ONNX model not yet bundled — running heuristic fallback meta-scorer.'
      : 'Tokenizer file missing — running heuristic fallback meta-scorer.';
    state.initialized = true;
    return;
  }

  state.onnxPresent = true;
  let tokenizer: WordPieceTokenizer;
  try {
    tokenizer = new WordPieceTokenizer(tokenizerJson as TokenizerJson);
  } catch (err) {
    state.session = null;
    state.tokenizer = null;
    state.backend = 'heuristic';
    state.modelMode = 'heuristic_fallback';
    state.coldLoadMs = Math.round((performance.now() - start) * 100) / 100;
    state.notice = `Invalid tokenizer.json (${err instanceof Error ? err.message : 'parse error'}); using heuristic fallback.`;
    state.initialized = true;
    return;
  }

  const modelBytes = new Uint8Array(modelBuffer);

  let session: ort.InferenceSession | null = null;
  let chosenBackend: ExecutionBackend = 'wasm';

  if (webgpuAvailable) {
    try {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'all',
      });
      chosenBackend = 'webgpu';
    } catch {
      session = null;
    }
  }

  if (!session) {
    try {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      chosenBackend = 'wasm';
    } catch (err) {
      state.session = null;
      state.tokenizer = null;
      state.backend = 'heuristic';
      state.modelMode = 'heuristic_fallback';
      state.coldLoadMs = Math.round((performance.now() - start) * 100) / 100;
      state.notice = `Failed to initialize ONNX Runtime (${err instanceof Error ? err.message : 'unknown error'}); using heuristic fallback.`;
      state.initialized = true;
      return;
    }
  }

  state.session = session;
  state.tokenizer = tokenizer;
  state.backend = chosenBackend;
  state.modelMode = 'onnx';
  state.coldLoadMs = Math.round((performance.now() - start) * 100) / 100;
  state.notice = metaSpec.is_placeholder
    ? 'Using placeholder meta-model weights until calibrated artifacts are deployed.'
    : undefined;
  state.initialized = true;
}

export async function ensureEngineReady(): Promise<void> {
  if (state.initialized) return;
  if (!state.initPromise) {
    state.initPromise = initializeEngineInternal().finally(() => {
      state.initPromise = null;
    });
  }
  await state.initPromise;
}

export async function getRuntimeStatus(): Promise<RuntimeStatus> {
  await ensureEngineReady();
  return {
    initialized: state.initialized,
    backend: state.backend,
    modelMode: state.modelMode,
    isPlaceholderModel: Boolean(state.metaSpec.is_placeholder),
    modelVersion: state.metaSpec.version,
    webgpuAvailable: state.webgpuAvailable,
    coldLoadMs: state.coldLoadMs,
    onnxPresent: state.onnxPresent,
    notice: state.notice,
  };
}

function runTextEncoder(job: ExtractedJob): Promise<{ scam: number; ghost: number }> {
  return withInferMutex(async () => {
    if (!state.session || !state.tokenizer) {
      return { scam: 0, ghost: 0 };
    }

    const rawInput = `${job.title.trim()}\n${job.description.trim()}`.slice(0, MAX_RAW_INPUT_CHARS);
    const rawIds = state.tokenizer.encode(rawInput, { add_special_tokens: true });
    const ids = truncateHeadTailTokenIds(
      rawIds,
      state.metaSpec.max_length,
      state.metaSpec.head_tokens,
      state.metaSpec.tail_tokens,
      {
        clsTokenId: state.tokenizer.clsTokenId,
        sepTokenId: state.tokenizer.sepTokenId,
      },
    );

    const seqLen = ids.length;
    const inputIdsBig = BigInt64Array.from(ids, (id) => BigInt(id));
    const attentionBig = new BigInt64Array(seqLen).fill(1n);

    const feeds: Record<string, ort.Tensor> = {
      input_ids: new ort.Tensor('int64', inputIdsBig, [1, seqLen]),
      attention_mask: new ort.Tensor('int64', attentionBig, [1, seqLen]),
    };

    if (state.session.inputNames.includes('token_type_ids')) {
      feeds.token_type_ids = new ort.Tensor(
        'int64',
        new BigInt64Array(seqLen).fill(0n),
        [1, seqLen],
      );
    }

    let outputs: ort.InferenceSession.OnnxValueMapType | null = null;
    try {
      outputs = await state.session.run(feeds);
      const firstOutputName = state.session.outputNames[0];
      const outputTensor = firstOutputName ? outputs[firstOutputName] : Object.values(outputs)[0];
      if (!outputTensor) {
        throw new Error('ONNX model returned no output tensors.');
      }

      const data = outputTensor.data as Float32Array | number[];
      const scam = Number(data[0] ?? 0);
      const ghost = Number(data[1] ?? 0);
      return {
        scam: Number.isFinite(scam) ? scam : 0,
        ghost: Number.isFinite(ghost) ? ghost : 0,
      };
    } finally {
      for (const tensor of Object.values(feeds)) {
        tensor.dispose?.();
      }
      if (outputs) {
        for (const tensor of Object.values(outputs)) {
          (tensor as ort.Tensor | undefined)?.dispose?.();
        }
      }
    }
  });
}

export async function scoreJobInOffscreen(
  job: ExtractedJob,
  contentHash: string,
  atsVerification?: AtsVerification,
): Promise<ScoreResult> {
  await ensureEngineReady();
  const start = performance.now();

  let backend: ExecutionBackend = state.backend;
  let modelMode: 'onnx' | 'heuristic_fallback' = state.modelMode;
  let notice = state.notice;
  let textLogits = { scam: 0, ghost: 0 };

  if (state.modelMode === 'onnx' && state.session && state.tokenizer) {
    try {
      textLogits = await runTextEncoder(job);
    } catch (err) {
      backend = 'heuristic';
      modelMode = 'heuristic_fallback';
      notice = `ONNX inference failed (${err instanceof Error ? err.message : 'runtime error'}); fell back to heuristic scoring.`;
    }
  }

  const effectiveSpec =
    modelMode === 'heuristic_fallback' ? DEFAULT_META_MODEL : state.metaSpec;
  const defaultDaysOpenLog =
    effectiveSpec.feature_stats?.days_open_log?.mean ?? NEUTRAL_DAYS_OPEN_LOG;
  const features = extractFeatures(job, atsVerification, { defaultDaysOpenLog });
  const scored = scoreWithMetaModel(effectiveSpec, features, textLogits, {
    modelMode,
    daysOpen: job.daysOpen,
    descriptionLength: job.description.length,
    compensationText: job.compensationText,
  });

  const latencyMs = Math.round((performance.now() - start) * 100) / 100;

  return {
    ghostScore: scored.ghostScore,
    scamScore: scored.scamScore,
    overallScore: scored.overallScore,
    ghostTier: scored.ghostTier,
    scamTier: scored.scamTier,
    overallTier: scored.overallTier,
    rawLogits: modelMode === 'onnx' ? textLogits : undefined,
    backend,
    modelMode,
    isPlaceholderModel: Boolean(effectiveSpec.is_placeholder),
    modelVersion: effectiveSpec.version,
    latencyMs,
    coldLoadMs: state.coldLoadMs,
    cacheHit: false,
    reasons: scored.reasons,
    atsVerification,
    notice,
    contentHash,
    scoredAt: Date.now(),
    jobMeta: {
      platform: job.platform,
      title: job.title,
      company: job.company,
      url: job.url,
    },
  };
}
