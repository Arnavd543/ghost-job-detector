import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { ExtractedJob, MetaModelSpec } from '../src/types';

interface MockTensorRecord {
  type: string;
  data: unknown;
  dims: number[];
  dispose: ReturnType<typeof vi.fn>;
}

const mockState = vi.hoisted(() => {
  return {
    createdTensors: [] as MockTensorRecord[],
    outputTensors: [] as MockTensorRecord[],
    activeRuns: 0,
    maxConcurrentRuns: 0,
    runImpl: null as null | ((feeds: Record<string, unknown>) => Promise<Record<string, unknown>>),
    createImpl: null as null | (() => Promise<unknown>),
    inputNames: ['input_ids', 'attention_mask', 'token_type_ids'],
    outputNames: ['logits'],
  };
});

vi.mock('onnxruntime-web', () => {
  class MockTensor {
    type: string;
    data: unknown;
    dims: number[];
    dispose: ReturnType<typeof vi.fn>;
    constructor(type: string, data: unknown, dims: number[]) {
      this.type = type;
      this.data = data;
      this.dims = dims;
      this.dispose = vi.fn();
      mockState.createdTensors.push(this);
    }
  }

  return {
    env: {
      wasm: {
        wasmPaths: '',
        proxy: false,
        numThreads: 1,
      },
    },
    Tensor: MockTensor,
    InferenceSession: {
      create: vi.fn(async () => {
        if (mockState.createImpl) return mockState.createImpl();
        return {
          inputNames: mockState.inputNames,
          outputNames: mockState.outputNames,
          run: vi.fn(async (feeds: Record<string, unknown>) => {
            mockState.activeRuns += 1;
            mockState.maxConcurrentRuns = Math.max(
              mockState.maxConcurrentRuns,
              mockState.activeRuns,
            );
            try {
              if (mockState.runImpl) {
                return await mockState.runImpl(feeds);
              }
              await new Promise((r) => setTimeout(r, 15));
              const outTensor: MockTensorRecord = {
                type: 'float32',
                data: new Float32Array([0.5, -0.25]),
                dims: [1, 2],
                dispose: vi.fn(),
              };
              mockState.outputTensors.push(outTensor);
              return { logits: outTensor };
            } finally {
              mockState.activeRuns -= 1;
            }
          }),
        };
      }),
    },
  };
});

const MINIMAL_TOKENIZER_JSON = {
  normalizer: { type: 'Lowercase' },
  added_tokens: [
    { id: 0, content: '[PAD]', special: true },
    { id: 100, content: '[UNK]', special: true },
    { id: 101, content: '[CLS]', special: true },
    { id: 102, content: '[SEP]', special: true },
  ],
  post_processor: {
    special_tokens: {
      '[CLS]': { ids: [101], tokens: ['[CLS]'] },
      '[SEP]': { ids: [102], tokens: ['[SEP]'] },
    },
  },
  model: {
    type: 'WordPiece',
    unk_token: '[UNK]',
    continuing_subword_prefix: '##',
    max_input_chars_per_word: 100,
    vocab: {
      '[PAD]': 0,
      '[UNK]': 100,
      '[CLS]': 101,
      '[SEP]': 102,
      senior: 10,
      engineer: 11,
      build: 12,
      systems: 13,
      secretcompany: 14,
    },
  },
};

const META_MODEL_WITHOUT_DAYS_OPEN: MetaModelSpec = {
  version: 'test-9.9.9',
  model_name: 'test-model',
  is_placeholder: false,
  max_length: 512,
  head_tokens: 256,
  tail_tokens: 256,
  temperature: { scam: 1.0, ghost: 1.0 },
  scam_head: {
    intercept: 0,
    weights: { text_scam_logit: 1.0 },
    platt_a: 1.0,
    platt_b: 0.0,
  },
  ghost_head: {
    intercept: 0,
    weights: { text_ghost_logit: 1.0 },
    platt_a: 1.0,
    platt_b: 0.0,
  },
  feature_stats: {},
  thresholds: { low: 0.35, high: 0.65 },
};

function setupFetchAndChrome(metaSpec: MetaModelSpec = META_MODEL_WITHOUT_DAYS_OPEN) {
  vi.stubGlobal('chrome', {
    runtime: {
      getURL: (p: string) => `chrome-extension://test-id/${p}`,
    },
  });

  vi.stubGlobal(
    'fetch',
    vi.fn(async (url: string) => {
      if (url.endsWith('models/meta_model.json')) {
        return new Response(JSON.stringify(metaSpec), { status: 200 });
      }
      if (url.endsWith('models/student_int8.onnx')) {
        return new Response(new Uint8Array([1, 2, 3, 4]), { status: 200 });
      }
      if (url.endsWith('models/tokenizer.json')) {
        return new Response(JSON.stringify(MINIMAL_TOKENIZER_JSON), { status: 200 });
      }
      return new Response('', { status: 404 });
    }),
  );
}

function makeJob(overrides: Partial<ExtractedJob> = {}): ExtractedJob {
  return {
    platform: 'greenhouse',
    url: 'https://boards.greenhouse.io/acme/jobs/123',
    title: '  Senior Engineer  ',
    company: 'SecretCompany',
    description: '  Build systems  ',
    extractedAt: Date.now(),
    ...overrides,
  };
}

describe('inference mutex, tensor disposal, input formatting, and fallback priors', () => {
  beforeEach(() => {
    vi.resetModules();
    vi.restoreAllMocks();
    mockState.createdTensors = [];
    mockState.outputTensors = [];
    mockState.activeRuns = 0;
    mockState.maxConcurrentRuns = 0;
    mockState.runImpl = null;
    mockState.createImpl = null;
    mockState.inputNames = ['input_ids', 'attention_mask', 'token_type_ids'];
    mockState.outputNames = ['logits'];
    setupFetchAndChrome();
  });

  it('serializes 4 concurrent scoreJobInOffscreen() calls so maxConcurrentRuns === 1', async () => {
    const { scoreJobInOffscreen } = await import('../src/inference');

    const results = await Promise.all([
      scoreJobInOffscreen(makeJob({ title: 'Role 1' }), 'h1'),
      scoreJobInOffscreen(makeJob({ title: 'Role 2' }), 'h2'),
      scoreJobInOffscreen(makeJob({ title: 'Role 3' }), 'h3'),
      scoreJobInOffscreen(makeJob({ title: 'Role 4' }), 'h4'),
    ]);

    expect(results).toHaveLength(4);
    expect(mockState.maxConcurrentRuns).toBe(1);
    expect(results.every((r) => r.modelMode === 'onnx')).toBe(true);
  });

  it('disposes every input tensor (including token_type_ids) and every output tensor on success', async () => {
    const { scoreJobInOffscreen } = await import('../src/inference');

    const res = await scoreJobInOffscreen(makeJob(), 'hash-ok');
    expect(res.modelMode).toBe('onnx');
    // 3 input tensors: input_ids, attention_mask, token_type_ids
    expect(mockState.createdTensors).toHaveLength(3);
    for (const t of mockState.createdTensors) {
      expect(t.dispose).toHaveBeenCalledTimes(1);
    }
    expect(mockState.outputTensors).toHaveLength(1);
    for (const t of mockState.outputTensors) {
      expect(t.dispose).toHaveBeenCalledTimes(1);
    }
  });

  it('disposes every input tensor and falls back to DEFAULT_META_MODEL priors when session.run() throws', async () => {
    mockState.runImpl = async () => {
      throw new Error('simulated WASM OOM');
    };

    const { scoreJobInOffscreen } = await import('../src/inference');

    // Run with short vs very stale daysOpen — loaded meta_model omits days_open_log,
    // so only DEFAULT_META_MODEL priors can make days_open_log contribute!
    const fresh = await scoreJobInOffscreen(makeJob({ daysOpen: 1 }), 'hash-fresh');
    const stale = await scoreJobInOffscreen(makeJob({ daysOpen: 180 }), 'hash-stale');

    expect(fresh.modelMode).toBe('heuristic_fallback');
    expect(fresh.backend).toBe('heuristic');
    expect(fresh.notice).toContain('ONNX inference failed');
    expect(fresh.notice).toContain('simulated WASM OOM');
    expect(stale.ghostScore).toBeGreaterThan(fresh.ghostScore);

    // 2 calls × 3 input tensors = 6 tensors, all disposed even on throw!
    expect(mockState.createdTensors).toHaveLength(6);
    for (const t of mockState.createdTensors) {
      expect(t.dispose).toHaveBeenCalledTimes(1);
    }
  });

  it('passes "${title.trim()}\\n${description.trim()}" (no company, capped at 32,000 chars) to tokenizer', async () => {
    const wp = await import('../src/wordpiece');
    const encodeSpy = vi.spyOn(wp.WordPieceTokenizer.prototype, 'encode');
    const { scoreJobInOffscreen } = await import('../src/inference');

    await scoreJobInOffscreen(makeJob(), 'hash-fmt');
    expect(encodeSpy).toHaveBeenCalledTimes(1);
    expect(encodeSpy.mock.calls[0]?.[0]).toBe('Senior Engineer\nBuild systems');
    expect(encodeSpy.mock.calls[0]?.[0]).not.toContain('SecretCompany');

    // Verify >8,000 chars is NOT pre-sliced at 8,000, and >32,000 IS capped at 32,000
    const longDesc = 'a'.repeat(40_000);
    await scoreJobInOffscreen(
      makeJob({ title: 'Eng', company: 'SecretCompany', description: longDesc }),
      'hash-long',
    );
    const secondInput = encodeSpy.mock.calls[1]?.[0] ?? '';
    expect(secondInput.length).toBe(32_000);
    expect(secondInput.startsWith('Eng\n')).toBe(true);
    expect(secondInput).not.toContain('SecretCompany');
  });

  it('neutralizes unknown daysOpen to active metaSpec.feature_stats.days_open_log.mean (0.0 contribution)', async () => {
    const customMetaSpec: MetaModelSpec = {
      version: 'test-neutral',
      model_name: 'test-model',
      is_placeholder: false,
      max_length: 512,
      head_tokens: 256,
      tail_tokens: 256,
      temperature: { scam: 1.0, ghost: 1.0 },
      scam_head: {
        intercept: 0,
        weights: { text_scam_logit: 1.0 },
        platt_a: 1.0,
        platt_b: 0.0,
      },
      ghost_head: {
        intercept: -0.6099045433670521,
        weights: { text_ghost_logit: 1.0, days_open_log: 0.35 },
        platt_a: 1.0,
        platt_b: 0.0,
      },
      feature_stats: {
        days_open_log: { mean: 4.202569099071857, std: 1.2932984568855632 },
      },
      thresholds: { low: 0.35, high: 0.65 },
    };
    setupFetchAndChrome(customMetaSpec);

    const { scoreJobInOffscreen } = await import('../src/inference');
    const res = await scoreJobInOffscreen(makeJob({ daysOpen: undefined }), 'hash-neutral');

    // Mock returns ghost logit = -0.25; with days_open_log neutralized to mean, z-score is 0.0.
    const expectedGhost = 1 / (1 + Math.exp(-(-0.6099045433670521 + -0.25)));
    expect(res.modelMode).toBe('onnx');
    expect(Math.abs(res.ghostScore - expectedGhost)).toBeLessThan(1e-12);
    expect(res.reasons.some((r) => r.feature === 'days_open_log')).toBe(false);
  });
});
