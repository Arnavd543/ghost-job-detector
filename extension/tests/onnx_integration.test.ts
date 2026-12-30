// @vitest-environment node
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import * as ort from 'onnxruntime-web';
import { describe, expect, it } from 'vitest';
import type { MetaModelSpec } from '../src/types';
import { type TokenizerJson, WordPieceTokenizer } from '../src/wordpiece';

const DIST_DIR = resolve(process.cwd(), 'dist');
const MODELS_DIR = join(DIST_DIR, 'models');
const MAX_MODEL_BYTES = 35 * 1024 * 1024;

interface ManifestFileEntry {
  sha256: string;
  size_bytes: number;
}

interface ModelManifest {
  model_version: string;
  model_name: string;
  opset: number;
  quant_type: string;
  id2label: Record<string, string>;
  files: Record<string, ManifestFileEntry>;
}

function sha256(filePath: string): string {
  const hash = createHash('sha256');
  hash.update(readFileSync(filePath));
  return hash.digest('hex');
}

describe('staged ONNX model & WASM runtime integration (dist/)', () => {
  it('dist/models/ contains all required artifacts matching manifest.json SHA-256 and <= 35 MB', () => {
    const manifestPath = join(MODELS_DIR, 'manifest.json');
    expect(existsSync(manifestPath)).toBe(true);
    const manifest = JSON.parse(readFileSync(manifestPath, 'utf-8')) as ModelManifest;

    expect(manifest.id2label['0']).toBe('scam');
    expect(manifest.id2label['1']).toBe('ghost');

    const expectedFiles = [
      'student_int8.onnx',
      'meta_model.json',
      'tokenizer.json',
      'tokenizer_config.json',
      'config.json',
    ];
    for (const fileName of expectedFiles) {
      const fullPath = join(MODELS_DIR, fileName);
      expect(existsSync(fullPath), `Missing staged file: ${fileName}`).toBe(true);
      const entry = manifest.files[fileName];
      expect(entry, `Missing manifest entry for ${fileName}`).toBeDefined();
      const sizeBytes = statSync(fullPath).size;
      expect(sizeBytes).toBe(entry!.size_bytes);
      expect(sha256(fullPath)).toBe(entry!.sha256);
    }

    const onnxSize = statSync(join(MODELS_DIR, 'student_int8.onnx')).size;
    expect(onnxSize).toBeLessThanOrEqual(MAX_MODEL_BYTES);

    const meta = JSON.parse(
      readFileSync(join(MODELS_DIR, 'meta_model.json'), 'utf-8'),
    ) as MetaModelSpec;
    expect(meta.is_placeholder).toBe(false);
    expect(meta.version).toBe(manifest.model_version);
    expect(meta.model_name).toBe(manifest.model_name);
  });

  it('loads dist/models/student_int8.onnx via local onnxruntime-web WASM and runs real inference', async () => {
    // In Node, onnxruntime-web resolves to ort.node.min.mjs which loads the non-JSEP
    // ort-wasm-simd-threaded.{mjs,wasm} binary from node_modules/onnxruntime-web/dist/.
    // The browser extension bundle ships only the JSEP runtime in dist/transformers/.
    expect(existsSync(join(DIST_DIR, 'transformers/ort-wasm-simd-threaded.jsep.wasm'))).toBe(true);
    expect(existsSync(join(DIST_DIR, 'transformers/ort-wasm-simd-threaded.jsep.mjs'))).toBe(true);

    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = pathToFileURL(
      resolve(process.cwd(), 'node_modules/onnxruntime-web/dist') + '/',
    ).href;

    const modelBytes = new Uint8Array(readFileSync(join(MODELS_DIR, 'student_int8.onnx')));
    const tokenizerJson = JSON.parse(
      readFileSync(join(MODELS_DIR, 'tokenizer.json'), 'utf-8'),
    ) as TokenizerJson;
    const tokenizer = new WordPieceTokenizer(tokenizerJson);

    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });

    expect(session.inputNames).toContain('input_ids');
    expect(session.inputNames).toContain('attention_mask');
    expect(session.outputNames).toContain('logits');

    const run = async (text: string): Promise<[number, number]> => {
      const encoded = tokenizer.encode(text, { add_special_tokens: true }).slice(0, 512);
      const seqLen = encoded.length;
      const feeds: Record<string, ort.Tensor> = {
        input_ids: new ort.Tensor('int64', BigInt64Array.from(encoded, (id) => BigInt(id)), [
          1,
          seqLen,
        ]),
        attention_mask: new ort.Tensor('int64', new BigInt64Array(seqLen).fill(1n), [1, seqLen]),
      };
      if (session.inputNames.includes('token_type_ids')) {
        feeds.token_type_ids = new ort.Tensor('int64', new BigInt64Array(seqLen).fill(0n), [
          1,
          seqLen,
        ]);
      }
      const outputs = await session.run(feeds);
      const out = outputs[session.outputNames[0]!]!;
      expect(out.dims).toEqual([1, 2]);
      const data = out.data as Float32Array;
      const scam = Number(data[0]);
      const ghost = Number(data[1]);
      expect(Number.isFinite(scam)).toBe(true);
      expect(Number.isFinite(ghost)).toBe(true);
      return [scam, ghost];
    };

    const scamLogits = await run(
      'Data Entry Clerk Work From Home! Earn $500/day, no experience required. ' +
        'Send bank account details and wire transfer fee via Telegram to recruiter@gmail.com. Act now!',
    );
    const cleanLogits = await run(
      'Senior Backend Engineer — Stripe\n\n' +
        'Join our Payments Core team in San Francisco or Seattle to design distributed PostgreSQL ' +
        'and Go billing services. Base salary: $195,000 - $235,000/yr plus equity and benefits.',
    );
    // Index 0 = scam head: obvious scam posting should score strictly higher than clean posting
    expect(scamLogits[0]).toBeGreaterThan(cleanLogits[0]);
  }, 30_000);
});
