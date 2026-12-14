import { defineConfig } from 'vite';
import { resolve } from 'node:path';
import { copyFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';

/**
 * Copy ONNX Runtime Web `.wasm` and `.mjs` runtime files from `node_modules/onnxruntime-web/dist`
 * into `public/ort/` so both Vite dev/build and Capacitor offline WebViews serve them locally
 * with zero external CDN dependency.
 */
function syncOrtWasmPlugin() {
  const copyOrtFiles = () => {
    const srcDir = resolve(__dirname, 'node_modules/onnxruntime-web/dist');
    const dstDir = resolve(__dirname, 'public/ort');
    if (!existsSync(srcDir)) return;
    mkdirSync(dstDir, { recursive: true });
    for (const file of readdirSync(srcDir)) {
      if (
        (file.startsWith('ort-wasm-simd-threaded') && (file.endsWith('.wasm') || file.endsWith('.mjs')))
      ) {
        const src = resolve(srcDir, file);
        const dst = resolve(dstDir, file);
        if (!existsSync(dst)) {
          copyFileSync(src, dst);
        }
      }
    }
  };
  return {
    name: 'sync-ort-wasm',
    buildStart() {
      copyOrtFiles();
    },
    configureServer() {
      copyOrtFiles();
    },
  };
}

export default defineConfig({
  base: './',
  plugins: [syncOrtWasmPlugin()],
  build: {
    target: 'es2022',
    outDir: 'dist',
    assetsInlineLimit: 4096,
  },
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  server: {
    port: 5173,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'credentialless',
    },
  },
});
