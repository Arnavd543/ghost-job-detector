import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';

const __dirname = fileURLToPath(new URL('.', import.meta.url));

/**
 * Rewrites hardcoded CDN fallback URLs embedded in @huggingface/transformers
 * (e.g. `ONNX_ENV.wasm.wasmPaths = \`https://cdn.jsdelivr.net/npm/@huggingface/transformers@${...}/dist/\``)
 * to empty strings so the MV3 bundle contains ZERO external CDN URLs.
 * Actual WASM paths are always configured explicitly to `chrome.runtime.getURL('transformers/')`.
 */
function stripCdnUrlsPlugin(): Plugin {
  const jsdelivrTemplateRe =
    /`https:\/\/cdn\.jsdelivr\.net\/npm\/@huggingface\/transformers@\$\{[^}]+\}\/dist\/`/g;
  const cdnGenericRe = /(['"`])https:\/\/(?:cdn\.jsdelivr\.net|unpkg\.com)\/[^'"`]*\1/g;

  return {
    name: 'strip-cdn-urls',
    enforce: 'pre',
    transform(code, id) {
      if (!id.includes('@huggingface/transformers') && !id.includes('onnxruntime-web')) {
        return null;
      }
      if (!code.includes('cdn.jsdelivr.net') && !code.includes('unpkg.com')) {
        return null;
      }
      const transformed = code
        .replace(jsdelivrTemplateRe, '""')
        .replace(cdnGenericRe, '""');
      if (transformed === code) return null;
      return { code: transformed, map: null };
    },
    generateBundle(_options, bundle) {
      // 1. Delete duplicate emitted ORT WASM binaries from dist/assets/ —
      //    matching ort-wasm*.{wasm,mjs} live in dist/transformers/ and are loaded via wasmPaths.
      const emittedWasmNames = new Set<string>();
      for (const [fileName, item] of Object.entries(bundle)) {
        if (item.type === 'asset' && /^assets\/ort-wasm.*\.wasm$/.test(fileName)) {
          emittedWasmNames.add(fileName);
          delete bundle[fileName];
        }
      }

      // 2. Rewrite CDN URLs & any deleted duplicate asset URLs to local dist/transformers/
      for (const item of Object.values(bundle)) {
        if (item.type !== 'chunk') continue;
        if (item.code.includes('cdn.jsdelivr.net') || item.code.includes('unpkg.com')) {
          item.code = item.code
            .replace(jsdelivrTemplateRe, '""')
            .replace(cdnGenericRe, '""');
        }
        for (const wasmName of emittedWasmNames) {
          if (item.code.includes(wasmName)) {
            item.code = item.code.replaceAll(
              wasmName,
              'transformers/ort-wasm-simd-threaded.jsep.wasm',
            );
          }
        }
      }
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [stripCdnUrlsPlugin()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
    minify: 'esbuild',
    sourcemap: false,
    rollupOptions: {
      input: {
        popup: resolve(__dirname, 'popup.html'),
        offscreen: resolve(__dirname, 'offscreen.html'),
      },
      output: {
        entryFileNames: '[name].js',
        chunkFileNames: 'chunks/[name]-[hash].js',
        assetFileNames: 'assets/[name]-[hash][extname]',
      },
    },
  },
});
