import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { MetaModelSpec } from '../src/types';

const DIST_DIR = resolve(process.cwd(), 'dist');

function walkFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) {
      out.push(...walkFiles(full));
    } else {
      out.push(full);
    }
  }
  return out;
}

describe('dist/ build artifacts verification', () => {
  it('dist/ directory exists', () => {
    expect(existsSync(DIST_DIR)).toBe(true);
  });

  it('manifest.json is valid MV3 with strict CSP, required permissions, and valid file references', () => {
    const manifestPath = join(DIST_DIR, 'manifest.json');
    expect(existsSync(manifestPath)).toBe(true);
    const manifest = JSON.parse(readFileSync(manifestPath, 'utf-8')) as {
      manifest_version: number;
      permissions: string[];
      content_security_policy?: { extension_pages?: string };
      background?: { service_worker?: string };
      content_scripts?: Array<{ js?: string[]; matches?: string[] }>;
      action?: { default_popup?: string };
      icons?: Record<string, string>;
      web_accessible_resources?: Array<{ resources: string[]; use_dynamic_url?: boolean }>;
    };

    expect(manifest.manifest_version).toBe(3);
    expect(manifest.permissions).toContain('offscreen');
    expect(manifest.permissions).toContain('storage');

    const csp = manifest.content_security_policy?.extension_pages ?? '';
    expect(csp).toContain("'self'");
    expect(csp).toContain("'wasm-unsafe-eval'");
    expect(csp).not.toMatch(/https?:\/\//i);

    expect(existsSync(join(DIST_DIR, manifest.background?.service_worker ?? ''))).toBe(true);
    expect(existsSync(join(DIST_DIR, manifest.action?.default_popup ?? ''))).toBe(true);
    for (const cs of manifest.content_scripts ?? []) {
      for (const jsFile of cs.js ?? []) {
        expect(existsSync(join(DIST_DIR, jsFile))).toBe(true);
      }
    }
    for (const iconPath of Object.values(manifest.icons ?? {})) {
      expect(existsSync(join(DIST_DIR, iconPath))).toBe(true);
    }

    const warResources = (manifest.web_accessible_resources ?? []).flatMap((w) => w.resources);
    expect(warResources.some((r) => r.startsWith('transformers/'))).toBe(true);
    expect(warResources.some((r) => r.startsWith('models/'))).toBe(true);
    expect(manifest.content_scripts?.[0]?.matches).toContain('*://*.linkedin.com/*');
    expect(manifest.web_accessible_resources?.[0]?.use_dynamic_url).toBe(true);
  });

  it('enforces bundle budgets: total dist/ <= 60 MiB and dist/offscreen.js <= 500 KB', () => {
    const totalBytes = walkFiles(DIST_DIR).reduce((sum, file) => sum + statSync(file).size, 0);
    expect(totalBytes).toBeLessThanOrEqual(60 * 1024 * 1024);

    const offscreenPath = join(DIST_DIR, 'offscreen.js');
    expect(existsSync(offscreenPath)).toBe(true);
    expect(statSync(offscreenPath).size).toBeLessThanOrEqual(500 * 1024);
  });

  it('dist/transformers/ contains ONLY ort-wasm-simd-threaded.jsep.wasm and ort-wasm-simd-threaded.jsep.mjs', () => {
    const transformersDir = join(DIST_DIR, 'transformers');
    expect(existsSync(transformersDir)).toBe(true);
    const files = readdirSync(transformersDir).sort();
    expect(files).toEqual([
      'ort-wasm-simd-threaded.jsep.mjs',
      'ort-wasm-simd-threaded.jsep.wasm',
    ]);
  });

  it('dist/models/meta_model.json exists and passes schema check', () => {
    const modelPath = join(DIST_DIR, 'models/meta_model.json');
    expect(existsSync(modelPath)).toBe(true);
    const spec = JSON.parse(readFileSync(modelPath, 'utf-8')) as MetaModelSpec;
    expect(spec.scam_head?.weights).toBeDefined();
    expect(spec.ghost_head?.weights).toBeDefined();
    expect(spec.thresholds?.low).toBeLessThan(spec.thresholds?.high);
  });

  it('dist/background.js does NOT bundle ONNX Runtime or Transformers.js', () => {
    const bgPath = join(DIST_DIR, 'background.js');
    expect(existsSync(bgPath)).toBe(true);
    const bg = readFileSync(bgPath, 'utf-8');
    expect(bg).not.toContain('onnxruntime-web');
    expect(bg).not.toContain('@huggingface/transformers');
    expect(bg).not.toContain('InferenceSession');
  });

  it('dist/content.js has no top-level ES import/export statements', () => {
    const contentPath = join(DIST_DIR, 'content.js');
    expect(existsSync(contentPath)).toBe(true);
    const content = readFileSync(contentPath, 'utf-8');
    expect(content).not.toMatch(/^\s*import\s+/m);
    expect(content).not.toMatch(/^\s*export\s+/m);
  });

  it('popup.html and offscreen.html have zero inline <script> bodies', () => {
    for (const htmlFile of ['popup.html', 'offscreen.html']) {
      const full = join(DIST_DIR, htmlFile);
      expect(existsSync(full)).toBe(true);
      const html = readFileSync(full, 'utf-8');
      const scriptMatches = Array.from(html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi));
      expect(scriptMatches.length).toBeGreaterThan(0);
      for (const match of scriptMatches) {
        const attrs = match[1] ?? '';
        const body = (match[2] ?? '').trim();
        expect(attrs).toMatch(/\bsrc=/i);
        expect(body).toBe('');
      }
    }
  });

  it('contains ZERO external CDN URLs (cdn.jsdelivr.net, unpkg.com) across all dist/ text files', () => {
    const textExts = new Set(['.js', '.mjs', '.cjs', '.html', '.css', '.json']);
    const offenders: string[] = [];
    for (const file of walkFiles(DIST_DIR)) {
      if (!textExts.has(extname(file))) continue;
      const content = readFileSync(file, 'utf-8');
      if (content.includes('cdn.jsdelivr.net') || content.includes('unpkg.com')) {
        offenders.push(file);
      }
    }
    expect(offenders).toEqual([]);
  });

  it('dist/assets/ has NO ort-wasm* files', () => {
    const assetsDir = join(DIST_DIR, 'assets');
    if (!existsSync(assetsDir)) return;
    const files = readdirSync(assetsDir);
    const duplicates = files.filter((f) => /^ort-wasm/.test(f));
    expect(duplicates).toEqual([]);
  });
});
