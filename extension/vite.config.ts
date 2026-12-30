import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';

const __dirname = fileURLToPath(new URL('.', import.meta.url));

/**
 * onnxruntime-web's ort.bundle.min.mjs references `ort-wasm-simd-threaded.jsep.wasm`
 * via `new URL(..., import.meta.url)`, causing Vite to emit a 28 MB duplicate into
 * dist/assets/. Redirect it to the single copy in dist/transformers/.
 */
function dedupeOrtWasmPlugin(): Plugin {
  return {
    name: 'dedupe-ort-wasm',
    generateBundle(_options, bundle) {
      const emittedWasmNames = new Set<string>();
      for (const [fileName, item] of Object.entries(bundle)) {
        if (item.type === 'asset' && /^assets\/ort-wasm.*\.wasm$/.test(fileName)) {
          emittedWasmNames.add(fileName);
          delete bundle[fileName];
        }
      }
      if (emittedWasmNames.size === 0) return;

      for (const item of Object.values(bundle)) {
        if (item.type !== 'chunk') continue;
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
  plugins: [dedupeOrtWasmPlugin()],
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
