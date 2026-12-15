/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web';

export interface RoiBox {
  x: number; // normalized [0, 1]
  y: number;
  w: number;
  h: number;
  peakX: number;
  peakY: number;
  score: number;
}

export interface InferenceResponse {
  type: 'result';
  requestId: number;
  logits: number[];
  probs: number[];
  topClass: number;
  topProb: number;
  entropy: number;
  latencyMs: number;
  backend: 'webgpu' | 'wasm';
  modelSource: 'local-bundle' | 'cache-api' | 'huggingface-network';
  modelBytes: number;
}

export interface SaliencyResponse {
  type: 'saliency';
  requestId: number;
  gridSize: number;
  grid: number[]; // length gridSize * gridSize, normalized [0, 1]
  rois: RoiBox[];
  saliencyMs: number;
  targetClass: number;
}

export interface ModelCompareItem {
  familyId: string;
  topClass: number;
  topProb: number;
  entropy: number;
  latencyMs: number;
  modelBytes: number;
  modelSource: 'local-bundle' | 'cache-api' | 'huggingface-network';
  error?: string;
}

export interface CompareResponse {
  type: 'compare-result';
  requestId: number;
  results: ModelCompareItem[];
}

type WorkerRequest =
  | { type: 'init'; baseUrl: string }
  | {
      type: 'infer';
      requestId: number;
      modelKey: string;
      localUrl: string | null;
      remoteUrl: string;
      rgba: ArrayBuffer;
      isMultilabel: boolean;
      computeSaliency: boolean;
      saliencyGridSize?: 3 | 5;
      targetClass?: number;
    }
  | {
      type: 'saliency-class';
      requestId: number;
      targetClass: number;
      saliencyGridSize?: 3 | 5;
      isMultilabel: boolean;
    }
  | {
      type: 'compare-models';
      requestId: number;
      rgba: ArrayBuffer;
      isMultilabel: boolean;
      models: {
        familyId: string;
        modelKey: string;
        localUrl: string | null;
        remoteUrl: string;
      }[];
      restoreModelKey: string;
      restoreLocalUrl: string | null;
      restoreRemoteUrl: string;
    }
  | { type: 'cache-stats'; requestId: number }
  | { type: 'clear-cache'; requestId: number };

const MODEL_CACHE_NAME = 'zenith-medfound-onnx-v1';
const IMG_SIZE = 224;

let baseUrl = '';
let activeModelKey: string | null = null;
let activeSession: ort.InferenceSession | null = null;
let activeBackend: 'webgpu' | 'wasm' = 'wasm';
let activeSource: 'local-bundle' | 'cache-api' | 'huggingface-network' = 'local-bundle';
let activeModelBytes = 0;
let activeModelBuffer: Uint8Array | null = null;
let webgpuAllowed: boolean | null = null;
let lastBaseChw: Float32Array | null = null;
let lastProbs: number[] | null = null;

// Serial queue so ONNX sessions never run concurrently inside the worker
let queue: Promise<void> = Promise.resolve();

function postStatus(phase: string, progress?: number) {
  self.postMessage({ type: 'status', phase, progress });
}

async function detectWebGpuSupport(): Promise<boolean> {
  if (webgpuAllowed !== null) return webgpuAllowed;
  try {
    const nav = self.navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown | null> };
    };
    if (!nav || !('gpu' in nav) || !nav.gpu) {
      webgpuAllowed = false;
      return false;
    }
    const adapter = await nav.gpu.requestAdapter();
    webgpuAllowed = adapter !== null;
    return webgpuAllowed;
  } catch {
    webgpuAllowed = false;
    return false;
  }
}

async function fetchWithProgress(url: string): Promise<Uint8Array> {
  const resp = await fetch(url, { mode: 'cors' });
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }
  const total = Number(resp.headers.get('content-length') || '0');
  if (!resp.body) {
    const ab = await resp.arrayBuffer();
    return new Uint8Array(ab);
  }
  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      if (total > 0) {
        postStatus('downloading', Math.min(0.99, loaded / total));
      }
    }
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

async function loadModelBytes(
  localUrl: string | null,
  remoteUrl: string
): Promise<{
  bytes: Uint8Array;
  source: 'local-bundle' | 'cache-api' | 'huggingface-network';
}> {
  const hasCaches = typeof caches !== 'undefined';

  // 1. Check persistent Cache API first (zero network even after reload / Airplane Mode)
  if (hasCaches) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(remoteUrl);
      if (cached) {
        const ab = await cached.arrayBuffer();
        return { bytes: new Uint8Array(ab), source: 'cache-api' };
      }
    } catch {
      // Continue to local/network fallback
    }
  }

  // 2. Try locally bundled offline ONNX asset (Web PWA / Capacitor native bundle)
  if (localUrl) {
    try {
      postStatus('loading-local', 0.35);
      const bytes = await fetchWithProgress(localUrl);
      if (hasCaches) {
        try {
          const cache = await caches.open(MODEL_CACHE_NAME);
          const body = new Uint8Array(bytes.byteLength);
          body.set(bytes);
          await cache.put(
            remoteUrl,
            new Response(body.buffer, {
              headers: { 'Content-Type': 'application/octet-stream' },
            })
          );
        } catch {
          // Ignore quota issues
        }
      }
      return { bytes, source: 'local-bundle' };
    } catch {
      // Fall through to Hugging Face CDN
    }
  }

  // 3. On-demand download from Hugging Face Hub + store in Cache API
  postStatus('downloading', 0.05);
  const bytes = await fetchWithProgress(remoteUrl);
  if (hasCaches) {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const body = new Uint8Array(bytes.byteLength);
      body.set(bytes);
      await cache.put(
        remoteUrl,
        new Response(body.buffer, {
          headers: { 'Content-Type': 'application/octet-stream' },
        })
      );
    } catch {
      // Ignore storage quota issues
    }
  }
  return { bytes, source: 'huggingface-network' };
}

async function createSession(
  bytes: Uint8Array,
  preferWebGpu: boolean
): Promise<{ session: ort.InferenceSession; backend: 'webgpu' | 'wasm' }> {
  // Always point ORT to locally bundled WASM files inside public/ort/
  ort.env.logLevel = 'error';
  if (baseUrl) {
    ort.env.wasm.wasmPaths = new URL('ort/', baseUrl).href;
  }
  // Safe single-threaded fallback if SharedArrayBuffer (crossOriginIsolated) is unavailable
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, Math.max(1, self.navigator.hardwareConcurrency || 2))
    : 1;
  ort.env.wasm.simd = true;

  if (preferWebGpu && (await detectWebGpuSupport())) {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu'],
        graphOptimizationLevel: 'basic',
        logSeverityLevel: 3,
      });
      return { session, backend: 'webgpu' };
    } catch {
      // Fallback cleanly to WASM on unsupported WebGPU ops / mobile drivers
      webgpuAllowed = false;
    }
  }

  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    logSeverityLevel: 3,
  });
  return { session, backend: 'wasm' };
}

async function ensureSession(
  modelKey: string,
  localUrl: string | null,
  remoteUrl: string
): Promise<ort.InferenceSession> {
  if (activeSession && activeModelKey === modelKey) {
    return activeSession;
  }
  if (activeSession) {
    try {
      await activeSession.release();
    } catch {
      // Ignore release errors
    }
    activeSession = null;
    activeModelKey = null;
  }

  const { bytes, source } = await loadModelBytes(localUrl, remoteUrl);
  postStatus('initializing', 0.85);

  // Sub-megabyte edge models (251K-1.23M) run at 70-110 ms/img (~10-14 FPS) on multi-threaded
  // WASM SIMD with instant cold start and zero WebGPU Dawn shader/buffer lifecycle faults.
  const preferWebGpu = false;
  const { session, backend } = await createSession(bytes, preferWebGpu);
  activeSession = session;
  activeModelKey = modelKey;
  activeBackend = backend;
  activeSource = source;
  activeModelBytes = bytes.byteLength;
  activeModelBuffer = bytes;
  return session;
}

/** Exact Zenith-MedFound preprocessing: RGBA uint8 [224*224*4] -> CHW float32 in [-1, 1]. */
function rgbaToChwNormalized(rgba: Uint8ClampedArray): Float32Array {
  const hw = IMG_SIZE * IMG_SIZE;
  const chw = new Float32Array(3 * hw);
  const inv = 1.0 / 127.5;
  for (let i = 0; i < hw; i++) {
    const p = i * 4;
    chw[i] = rgba[p] * inv - 1.0;
    chw[hw + i] = rgba[p + 1] * inv - 1.0;
    chw[2 * hw + i] = rgba[p + 2] * inv - 1.0;
  }
  return chw;
}

function logitsToProbs(logits: Float32Array | number[], isMultilabel: boolean): number[] {
  const arr = Array.from(logits);
  if (isMultilabel) {
    return arr.map((v) => 1.0 / (1.0 + Math.exp(-Math.max(-30, Math.min(30, v)))));
  }
  let maxVal = -Infinity;
  for (const v of arr) if (v > maxVal) maxVal = v;
  const exps = arr.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function normalizedEntropy(probs: number[], isMultilabel: boolean): number {
  if (isMultilabel) {
    let h = 0;
    for (const p of probs) {
      const pc = Math.max(1e-7, Math.min(1 - 1e-7, p));
      h -= pc * Math.log(pc) + (1 - pc) * Math.log(1 - pc);
    }
    return h / (probs.length * Math.log(2));
  }
  let h = 0;
  for (const p of probs) {
    const pc = Math.max(1e-7, p);
    h -= pc * Math.log(pc);
  }
  return h / Math.log(Math.max(2, probs.length));
}

async function runSessionBatch(
  batchChw: Float32Array,
  batchSize: number
): Promise<Float32Array> {
  if (!activeSession) throw new Error('Session not initialized');
  const inputName = activeSession.inputNames[0];
  const outputName = activeSession.outputNames[0];
  const tensor = new ort.Tensor('float32', batchChw, [batchSize, 3, IMG_SIZE, IMG_SIZE]);

  try {
    const results = await activeSession.run({ [inputName]: tensor });
    return results[outputName].data as Float32Array;
  } catch (err) {
    // WebGPU runtime execution failed -> switch cleanly to WASM fallback per Modern Web Guidance
    if (activeBackend === 'webgpu' && activeModelBuffer) {
      webgpuAllowed = false;
      try {
        await activeSession.release();
      } catch {
        // Ignore
      }
      const fallback = await createSession(activeModelBuffer, false);
      activeSession = fallback.session;
      activeBackend = fallback.backend;
      const results = await activeSession.run({
        [activeSession.inputNames[0]]: tensor,
      });
      return results[activeSession.outputNames[0]].data as Float32Array;
    }
    throw err;
  }
}

/** Compute mean border color (normalized [-1, 1]) for clinically neutral occlusion masking. */
function estimateBorderFill(chw: Float32Array): [number, number, number] {
  const hw = IMG_SIZE * IMG_SIZE;
  let r = 0;
  let g = 0;
  let b = 0;
  let count = 0;
  for (let x = 0; x < IMG_SIZE; x += 2) {
    const top = x;
    const bot = (IMG_SIZE - 1) * IMG_SIZE + x;
    r += chw[top] + chw[bot];
    g += chw[hw + top] + chw[hw + bot];
    b += chw[2 * hw + top] + chw[2 * hw + bot];
    count += 2;
  }
  for (let y = 0; y < IMG_SIZE; y += 2) {
    const left = y * IMG_SIZE;
    const right = y * IMG_SIZE + (IMG_SIZE - 1);
    r += chw[left] + chw[right];
    g += chw[hw + left] + chw[hw + right];
    b += chw[2 * hw + left] + chw[2 * hw + right];
    count += 2;
  }
  return [r / count, g / count, b / count];
}

/** Extract tight diagnostic ROI bounding boxes around connected high-salience peaks. */
function extractRoiBoxes(grid: number[], gridSize: number): RoiBox[] {
  let maxScore = 0;
  let peakIdx = 0;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] > maxScore) {
      maxScore = grid[i];
      peakIdx = i;
    }
  }
  if (maxScore <= 1e-4) {
    return [];
  }

  const visited = new Uint8Array(grid.length);
  const threshold = 0.52;
  const boxes: RoiBox[] = [];

  for (let start = 0; start < grid.length; start++) {
    if (visited[start] || grid[start] < threshold) continue;
    const stack = [start];
    visited[start] = 1;
    let minR = gridSize;
    let maxR = -1;
    let minC = gridSize;
    let maxC = -1;
    let bestVal = -1;
    let bestR = 0;
    let bestC = 0;

    while (stack.length > 0) {
      const idx = stack.pop()!;
      const r = Math.floor(idx / gridSize);
      const c = idx % gridSize;
      minR = Math.min(minR, r);
      maxR = Math.max(maxR, r);
      minC = Math.min(minC, c);
      maxC = Math.max(maxC, c);
      if (grid[idx] > bestVal) {
        bestVal = grid[idx];
        bestR = r;
        bestC = c;
      }
      for (const [dr, dc] of [
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
      ]) {
        const nr = r + dr;
        const nc = c + dc;
        if (nr >= 0 && nr < gridSize && nc >= 0 && nc < gridSize) {
          const nIdx = nr * gridSize + nc;
          if (!visited[nIdx] && grid[nIdx] >= threshold) {
            visited[nIdx] = 1;
            stack.push(nIdx);
          }
        }
      }
    }

    const pad = 0.03;
    const x0 = Math.max(0.02, minC / gridSize - pad);
    const y0 = Math.max(0.02, minR / gridSize - pad);
    const x1 = Math.min(0.98, (maxC + 1) / gridSize + pad);
    const y1 = Math.min(0.98, (maxR + 1) / gridSize + pad);
    boxes.push({
      x: x0,
      y: y0,
      w: x1 - x0,
      h: y1 - y0,
      peakX: (bestC + 0.5) / gridSize,
      peakY: (bestR + 0.5) / gridSize,
      score: bestVal,
    });
  }

  if (boxes.length === 0) {
    const r = Math.floor(peakIdx / gridSize);
    const c = peakIdx % gridSize;
    boxes.push({
      x: Math.max(0.02, c / gridSize),
      y: Math.max(0.02, r / gridSize),
      w: 1 / gridSize,
      h: 1 / gridSize,
      peakX: (c + 0.5) / gridSize,
      peakY: (r + 0.5) / gridSize,
      score: maxScore,
    });
  }

  return boxes.sort((a, b) => b.score - a.score).slice(0, 2);
}

/**
 * Genuine on-device overlapping occlusion sensitivity saliency map (3x3 fast or 5x5 precise).
 * Measures exact drop in predicted target-class probability when each clinical region
 * is masked with neutral scan background intensity.
 */
async function computeOcclusionSaliency(
  baseChw: Float32Array,
  targetClass: number,
  baseProb: number,
  numClasses: number,
  isMultilabel: boolean,
  gridSize: 3 | 5 = 3
): Promise<{ gridSize: number; grid: number[]; rois: RoiBox[]; saliencyMs: number }> {
  const t0 = performance.now();
  const totalPatches = gridSize * gridSize;
  const hw = IMG_SIZE * IMG_SIZE;
  const stride = IMG_SIZE / gridSize;
  const patchRadius = Math.round(stride * (gridSize === 3 ? 0.62 : 0.72));
  const [fillR, fillG, fillB] = estimateBorderFill(baseChw);
  const rawDrops = new Float32Array(totalPatches);

  // Run in compact mini-batches so mobile RAM stays tiny and progress streams smoothly
  const batchSize = gridSize === 3 ? 3 : 5;
  const batchBuf = new Float32Array(batchSize * 3 * hw);

  for (let start = 0; start < totalPatches; start += batchSize) {
    const count = Math.min(batchSize, totalPatches - start);
    for (let b = 0; b < count; b++) {
      const patchIdx = start + b;
      const pr = Math.floor(patchIdx / gridSize);
      const pc = patchIdx % gridSize;
      const cy = Math.round((pr + 0.5) * stride);
      const cx = Math.round((pc + 0.5) * stride);
      const y0 = Math.max(0, cy - patchRadius);
      const y1 = Math.min(IMG_SIZE, cy + patchRadius);
      const x0 = Math.max(0, cx - patchRadius);
      const x1 = Math.min(IMG_SIZE, cx + patchRadius);

      const dstOffset = b * 3 * hw;
      batchBuf.set(baseChw, dstOffset);

      for (let y = y0; y < y1; y++) {
        const rowOff = y * IMG_SIZE;
        for (let x = x0; x < x1; x++) {
          const pix = rowOff + x;
          batchBuf[dstOffset + pix] = fillR;
          batchBuf[dstOffset + hw + pix] = fillG;
          batchBuf[dstOffset + 2 * hw + pix] = fillB;
        }
      }
    }

    const slice = count === batchSize ? batchBuf : batchBuf.subarray(0, count * 3 * hw);
    const out = await runSessionBatch(slice, count);

    for (let b = 0; b < count; b++) {
      const logitsSlice = out.subarray(b * numClasses, (b + 1) * numClasses);
      const probs = logitsToProbs(logitsSlice, isMultilabel);
      const drop = Math.max(0, baseProb - probs[targetClass]);
      rawDrops[start + b] = drop;
    }
    postStatus('saliency', (start + count) / totalPatches);
  }

  let maxDrop = 0;
  for (let i = 0; i < totalPatches; i++) {
    if (rawDrops[i] > maxDrop) maxDrop = rawDrops[i];
  }
  const grid = Array.from(rawDrops, (v) => (maxDrop > 1e-6 ? v / maxDrop : 0));
  const rois = extractRoiBoxes(grid, gridSize);
  const saliencyMs = performance.now() - t0;
  return { gridSize, grid, rois, saliencyMs };
}

async function handleInfer(req: Extract<WorkerRequest, { type: 'infer' }>) {
  try {
    await ensureSession(req.modelKey, req.localUrl, req.remoteUrl);
    postStatus('inferring', 0.5);

    const rgba = new Uint8ClampedArray(req.rgba);
    const chw = rgbaToChwNormalized(rgba);

    const t0 = performance.now();
    const logitsArr = await runSessionBatch(chw, 1);
    const latencyMs = performance.now() - t0;

    const probs = logitsToProbs(logitsArr, req.isMultilabel);
    lastBaseChw = chw;
    lastProbs = probs;
    let topClass = 0;
    let topProb = -1;
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] > topProb) {
        topProb = probs[i];
        topClass = i;
      }
    }
    const entropy = normalizedEntropy(probs, req.isMultilabel);

    const resp: InferenceResponse = {
      type: 'result',
      requestId: req.requestId,
      logits: Array.from(logitsArr),
      probs,
      topClass,
      topProb,
      entropy,
      latencyMs,
      backend: activeBackend,
      modelSource: activeSource,
      modelBytes: activeModelBytes,
    };
    self.postMessage(resp);

    if (req.computeSaliency) {
      postStatus('saliency', 0.05);
      const gSize: 3 | 5 = req.saliencyGridSize === 5 ? 5 : 3;
      const salClass =
        typeof req.targetClass === 'number' &&
        req.targetClass >= 0 &&
        req.targetClass < probs.length
          ? req.targetClass
          : topClass;
      const sal = await computeOcclusionSaliency(
        chw,
        salClass,
        probs[salClass],
        probs.length,
        req.isMultilabel,
        gSize
      );
      const salResp: SaliencyResponse = {
        type: 'saliency',
        requestId: req.requestId,
        gridSize: sal.gridSize,
        grid: sal.grid,
        rois: sal.rois,
        saliencyMs: sal.saliencyMs,
        targetClass: salClass,
      };
      self.postMessage(salResp);
    }
    postStatus('ready', 1);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ type: 'error', requestId: req.requestId, message });
    postStatus('error', 0);
  }
}

async function handleSaliencyForClass(
  req: Extract<WorkerRequest, { type: 'saliency-class' }>
) {
  try {
    if (!activeSession || !lastBaseChw || !lastProbs) {
      throw new Error('No active image buffer cached for differential saliency');
    }
    const targetClass = Math.max(0, Math.min(lastProbs.length - 1, req.targetClass));
    const gSize: 3 | 5 = req.saliencyGridSize === 5 ? 5 : 3;
    postStatus('saliency', 0.05);
    const sal = await computeOcclusionSaliency(
      lastBaseChw,
      targetClass,
      lastProbs[targetClass],
      lastProbs.length,
      req.isMultilabel,
      gSize
    );
    const salResp: SaliencyResponse = {
      type: 'saliency',
      requestId: req.requestId,
      gridSize: sal.gridSize,
      grid: sal.grid,
      rois: sal.rois,
      saliencyMs: sal.saliencyMs,
      targetClass,
    };
    self.postMessage(salResp);
    postStatus('ready', 1);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({ type: 'error', requestId: req.requestId, message });
    postStatus('error', 0);
  }
}

async function handleCompareModels(
  req: Extract<WorkerRequest, { type: 'compare-models' }>
) {
  const rgba = new Uint8ClampedArray(req.rgba);
  const chw = rgbaToChwNormalized(rgba);
  const results: ModelCompareItem[] = [];

  for (let i = 0; i < req.models.length; i++) {
    const m = req.models[i];
    try {
      postStatus('comparing', (i + 0.25) / req.models.length);
      await ensureSession(m.modelKey, m.localUrl, m.remoteUrl);
      const t0 = performance.now();
      const logitsArr = await runSessionBatch(chw, 1);
      const latencyMs = performance.now() - t0;
      const probs = logitsToProbs(logitsArr, req.isMultilabel);
      let topClass = 0;
      let topProb = -1;
      for (let k = 0; k < probs.length; k++) {
        if (probs[k] > topProb) {
          topProb = probs[k];
          topClass = k;
        }
      }
      results.push({
        familyId: m.familyId,
        topClass,
        topProb,
        entropy: normalizedEntropy(probs, req.isMultilabel),
        latencyMs,
        modelBytes: activeModelBytes,
        modelSource: activeSource,
      });
    } catch (err) {
      results.push({
        familyId: m.familyId,
        topClass: 0,
        topProb: 0,
        entropy: 0,
        latencyMs: 0,
        modelBytes: 0,
        modelSource: 'huggingface-network',
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  // Restore user's active model cleanly so subsequent differential clicks stay instant
  try {
    await ensureSession(req.restoreModelKey, req.restoreLocalUrl, req.restoreRemoteUrl);
  } catch {
    // Ignore restore failures
  }

  const resp: CompareResponse = {
    type: 'compare-result',
    requestId: req.requestId,
    results,
  };
  self.postMessage(resp);
  postStatus('ready', 1);
}

async function handleCacheStats(requestId: number) {
  let count = 0;
  let totalBytes = 0;
  const entries: { url: string; bytes: number }[] = [];
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const keys = await cache.keys();
      for (const req of keys) {
        const res = await cache.match(req);
        if (res) {
          const buf = await res.arrayBuffer();
          count++;
          totalBytes += buf.byteLength;
          entries.push({ url: req.url, bytes: buf.byteLength });
        }
      }
    } catch {
      // Ignore cache read failures
    }
  }
  const hasWebGpu = await detectWebGpuSupport();
  self.postMessage({
    type: 'cache-stats',
    requestId,
    count,
    totalBytes,
    entries,
    hasWebGpu,
    activeBackend,
  });
}

async function handleClearCache(requestId: number) {
  if (typeof caches !== 'undefined') {
    await caches.delete(MODEL_CACHE_NAME);
  }
  await handleCacheStats(requestId);
}

self.addEventListener('message', (event: MessageEvent<WorkerRequest>) => {
  const data = event.data;
  if (data.type === 'init') {
    baseUrl = data.baseUrl;
    return;
  }
  if (data.type === 'infer') {
    queue = queue.then(() => handleInfer(data));
    return;
  }
  if (data.type === 'saliency-class') {
    queue = queue.then(() => handleSaliencyForClass(data));
    return;
  }
  if (data.type === 'compare-models') {
    queue = queue.then(() => handleCompareModels(data));
    return;
  }
  if (data.type === 'cache-stats') {
    queue = queue.then(() => handleCacheStats(data.requestId));
    return;
  }
  if (data.type === 'clear-cache') {
    queue = queue.then(() => handleClearCache(data.requestId));
  }
});
