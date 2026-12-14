import * as esbuild from 'esbuild-wasm';
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { resolve } from 'node:path';

const ROOT = resolve(import.meta.dirname, '..');
const DIST = resolve(ROOT, 'dist');
const PUBLIC = resolve(ROOT, 'public');
const ORT_SRC = resolve(ROOT, 'node_modules/onnxruntime-web/dist');

async function build() {
  const t0 = performance.now();
  rmSync(DIST, { recursive: true, force: true });
  mkdirSync(resolve(DIST, 'assets'), { recursive: true });
  mkdirSync(resolve(DIST, 'ort'), { recursive: true });

  // 1. Copy public/ assets (icons, manifest, sw.js, samples, bundled ONNX models)
  if (existsSync(PUBLIC)) {
    cpSync(PUBLIC, DIST, { recursive: true });
  }

  // 2. Copy ONNX Runtime Web WASM + WebGPU JSEP runtime binaries for 100% offline execution
  const keepOrt = new Set([
    'ort-wasm-simd-threaded.mjs',
    'ort-wasm-simd-threaded.wasm',
    'ort-wasm-simd-threaded.jsep.mjs',
    'ort-wasm-simd-threaded.jsep.wasm',
  ]);
  if (existsSync(ORT_SRC)) {
    for (const file of readdirSync(ORT_SRC)) {
      if (keepOrt.has(file)) {
        cpSync(resolve(ORT_SRC, file), resolve(DIST, 'ort', file));
      }
    }
  }

  // 3. Bundle main UI (TypeScript + CSS) with pure-WASM esbuild
  await esbuild.build({
    entryPoints: [resolve(ROOT, 'src/main.ts')],
    bundle: true,
    format: 'esm',
    target: 'es2022',
    minify: true,
    sourcemap: false,
    outfile: resolve(DIST, 'assets/main.js'),
    loader: { '.css': 'css' },
  });

  // 4. Bundle dedicated ONNX inference Web Worker (with onnxruntime-web bundled)
  await esbuild.build({
    entryPoints: [resolve(ROOT, 'src/workers/inference.worker.ts')],
    bundle: true,
    format: 'esm',
    target: 'es2022',
    minify: true,
    sourcemap: false,
    outfile: resolve(DIST, 'assets/inference.worker.js'),
  });

  // 5. Rewrite index.html to load bundled assets cleanly (works with relative paths & Capacitor)
  let html = readFileSync(resolve(ROOT, 'index.html'), 'utf-8');
  html = html.replace(
    '</head>',
    '    <link rel="stylesheet" href="./assets/main.css" />\n  </head>'
  );
  html = html.replace(
    '<script type="module" src="/src/main.ts"></script>',
    '<script type="module" src="./assets/main.js"></script>'
  );
  writeFileSync(resolve(DIST, 'index.html'), html, 'utf-8');

  const dt = (performance.now() - t0).toFixed(0);
  console.log(`[OK] Built Zenith-MedFound Mobile/Web dist/ in ${dt} ms`);
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});
