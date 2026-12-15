import './style.css';
import { Capacitor } from '@capacitor/core';
import {
  MODALITIES,
  MODEL_FAMILIES,
  getModality,
  resolveModelUrls,
  type ModelFamilyId,
} from './data/modalities';
import {
  extractRgba224,
  renderDiagnosticCanvas,
  type ColormapId,
} from './ui/heatmap';
import type {
  InferenceResponse,
  RoiBox,
  SaliencyResponse,
} from './workers/inference.worker';

interface SampleEntry {
  id: string;
  rank: number;
  testIndex: number;
  file: string;
  trueClass: number;
  trueLabel: string;
  verifyPredClass: number;
  verifyPredConf: number;
  verifyMatch: boolean;
}

interface SampleManifest {
  modalities: Record<
    string,
    {
      totalTestSetSize: number;
      nativeResolution?: number;
      bundledOnnxModel: string;
      samples: SampleEntry[];
    }
  >;
}

interface BatchItemResult {
  sample: SampleEntry;
  predClass: number;
  predConf: number;
  match: boolean;
  latencyMs: number;
}

declare const __BUILD_HASH__: string;

const APP_BASE_URL = new URL('./', window.location.href).href;
const BUILD_TAG = typeof __BUILD_HASH__ === 'string' ? __BUILD_HASH__ : 'dev';
const GAUGE_ARC_LEN = 151;

// State
let manifest: SampleManifest | null = null;
let showAllModalities = false;
let activeModalityId = 'bloodmnist';
let activeFamilyId: ModelFamilyId = 'zenith_v5_297k';
let activeSample: SampleEntry | null = null;
let currentImage: HTMLImageElement | null = null;
let currentImageTag = 'Test Oficial';
let lastInference: InferenceResponse | null = null;
let lastSaliency: SaliencyResponse | null = null;
let requestCounter = 0;
let activeRequestId = 0;
let batchRunning = false;

// Overlay & ROI options (default Fast 3x3 -> ~0.8s!)
let showHeatmap = true;
let showBoxes = true;
let heatmapOpacity = 0.62;
let colormap: ColormapId = 'clinical';
let saliencyGridSize: 3 | 5 = 3;

const pendingInferResolvers = new Map<
  number,
  { resolve: (res: InferenceResponse) => void; reject: (err: Error) => void }
>();
const pendingCacheResolvers = new Map<
  number,
  (data: {
    count: number;
    totalBytes: number;
    entries: { url: string; bytes: number }[];
    hasWebGpu: boolean;
    activeBackend: 'webgpu' | 'wasm';
  }) => void
>();

// DOM references
const elModalityPills = document.getElementById('modality-pills')!;
const elModalitySelect = document.getElementById('modality-select') as HTMLSelectElement;
const elBtnAllModalities = document.getElementById('btn-all-modalities') as HTMLButtonElement;
const elFamilySelect = document.getElementById('model-family-select') as HTMLSelectElement;
const elModelMetaPill = document.getElementById('model-meta-pill')!;
const elBackendBadge = document.getElementById('backend-badge')!;
const elModalityTitle = document.getElementById('active-modality-title')!;
const elModalitySub = document.getElementById('active-modality-sub')!;
const elLatencyPill = document.getElementById('latency-pill')!;
const elSourcePill = document.getElementById('source-pill')!;
const elCanvas = document.getElementById('diagnostic-canvas') as HTMLCanvasElement;
const elHudSampleTag = document.getElementById('hud-sample-tag')!;
const elProgressBox = document.getElementById('worker-progress-bar')!;
const elProgressLabel = document.getElementById('worker-progress-label')!;
const elProgressPct = document.getElementById('worker-progress-pct')!;
const elProgressFill = document.getElementById('worker-progress-fill')!;
const elChkHeatmap = document.getElementById('chk-heatmap') as HTMLInputElement;
const elChkBoxes = document.getElementById('chk-boxes') as HTMLInputElement;
const elBtnRoiFast = document.getElementById('btn-roi-fast') as HTMLButtonElement;
const elBtnRoiPrecise = document.getElementById('btn-roi-precise') as HTMLButtonElement;
const elRngOpacity = document.getElementById('rng-opacity') as HTMLInputElement;
const elOpacityValue = document.getElementById('opacity-value')!;
const elSelColormap = document.getElementById('sel-colormap') as HTMLSelectElement;
const elInputCamera = document.getElementById('input-camera') as HTMLInputElement;
const elInputUpload = document.getElementById('input-upload') as HTMLInputElement;
const elBtnRunBatch = document.getElementById('btn-run-batch') as HTMLButtonElement;
const elBatchBtnTitle = document.getElementById('batch-btn-title')!;
const elBatchBtnDesc = document.getElementById('batch-btn-desc')!;
const elGallery = document.getElementById('test-gallery')!;
const elGalleryCount = document.getElementById('gallery-count-pill')!;
const elGalleryCaption = document.getElementById('gallery-caption')!;
const elGtMatchBadge = document.getElementById('gt-match-badge')!;
const elPredEs = document.getElementById('pred-class-es')!;
const elPredEn = document.getElementById('pred-class-en')!;
const elGaugeArc = document.getElementById('gauge-arc') as unknown as SVGPathElement;
const elKpiConf = document.getElementById('kpi-confidence')!;
const elKpiEntropy = document.getElementById('kpi-entropy')!;
const elKpiRoiMs = document.getElementById('kpi-roi-ms')!;
const elKpiSizeTag = document.getElementById('kpi-size-tag')!;
const elProbModeTag = document.getElementById('prob-mode-tag')!;
const elProbBars = document.getElementById('prob-bars')!;
const elBatchAccPill = document.getElementById('batch-acc-pill')!;
const elBatchSummary = document.getElementById('batch-summary')!;
const elBatchRows = document.getElementById('batch-rows')!;
const elProvenanceGrid = document.getElementById('provenance-grid')!;
const elWorkspace = document.getElementById('workspace-root')!;
const elDlgAbout = document.getElementById('dlg-about') as HTMLDialogElement;
const elDlgCache = document.getElementById('dlg-cache') as HTMLDialogElement;
const elCacheSummary = document.getElementById('cache-hw-summary')!;
const elCacheList = document.getElementById('cache-file-list')!;
const elBtnClearCache = document.getElementById('btn-clear-cache') as HTMLButtonElement;
const elColorSchemeMeta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]')!;

// Dedicated Module Web Worker for zero-jank on-device ONNX inference
const worker = new Worker(
  new URL(`./assets/inference.worker.js?v=${BUILD_TAG}`, window.location.href),
  { type: 'module' }
);
worker.postMessage({ type: 'init', baseUrl: APP_BASE_URL });

async function triggerHapticLight() {
  const activation = (navigator as Navigator & { userActivation?: { hasBeenActive: boolean } })
    .userActivation;
  if (activation && !activation.hasBeenActive) return;
  try {
    const { Haptics, ImpactStyle } = await import('@capacitor/haptics');
    await Haptics.impact({ style: ImpactStyle.Light });
  } catch {
    // Web browser fallback
  }
}

function updateGauge(prob: number) {
  const clamped = Math.max(0, Math.min(1, prob));
  const offset = GAUGE_ARC_LEN * (1 - clamped);
  elGaugeArc.style.strokeDashoffset = offset.toFixed(1);
}

function setProgress(visible: boolean, label = '', ratio = 0) {
  elProgressBox.hidden = !visible;
  if (visible) {
    elProgressLabel.textContent = label;
    const pct = Math.round(Math.max(0, Math.min(1, ratio)) * 100);
    elProgressPct.textContent = `${pct}%`;
    elProgressFill.style.inlineSize = `${pct}%`;
  }
}

function redrawCanvas() {
  const mod = getModality(activeModalityId);
  const detectedLabel = lastInference
    ? mod.classesEs[lastInference.topClass] ?? mod.classes[lastInference.topClass]
    : '';
  const confPct = lastInference ? `${(lastInference.topProb * 100).toFixed(1)}%` : '';
  const rois: RoiBox[] = lastSaliency ? lastSaliency.rois : [];

  renderDiagnosticCanvas(
    elCanvas,
    currentImage,
    lastSaliency ? lastSaliency.grid : null,
    lastSaliency ? lastSaliency.gridSize : saliencyGridSize,
    rois,
    {
      showHeatmap,
      showBoxes,
      opacity: heatmapOpacity,
      colormap,
      detectedLabel,
      confidencePct: confPct,
    }
  );
}

function setMobileTab(tab: string) {
  elWorkspace.setAttribute('data-mobile-tab', tab);
  document.querySelectorAll<HTMLButtonElement>('.nav-item').forEach((b) => {
    const isActive = (b.dataset.nav ?? 'diagnose') === tab;
    b.classList.toggle('active', isActive);
    if (isActive) {
      b.setAttribute('aria-current', 'page');
    } else {
      b.removeAttribute('aria-current');
    }
  });
}

function populateModalitySelect() {
  elModalitySelect.replaceChildren();
  const grpOffline = document.createElement('optgroup');
  grpOffline.label = 'Offline · 6 especialidades (instantáneas)';
  const grpCloud = document.createElement('optgroup');
  grpCloud.label = 'Bajo demanda · 6 adicionales (Hugging Face)';

  for (const mod of MODALITIES) {
    const opt = document.createElement('option');
    opt.value = mod.id;
    const badge = mod.sotaBeat ? 'SOTA' : mod.bundledOffline ? 'Offline' : 'HF';
    const shortArea = mod.organSystem.split(' · ')[0];
    opt.textContent = `${mod.name} · ${shortArea} (${badge})`;
    if (mod.bundledOffline) {
      grpOffline.appendChild(opt);
    } else {
      grpCloud.appendChild(opt);
    }
  }
  elModalitySelect.append(grpOffline, grpCloud);
  elModalitySelect.value = activeModalityId;
}

function renderModalityPills() {
  elModalityPills.replaceChildren();
  const visible = showAllModalities
    ? MODALITIES
    : MODALITIES.filter((m) => m.bundledOffline);

  for (const mod of visible) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'mod-pill';
    btn.role = 'tab';
    btn.setAttribute('aria-selected', String(mod.id === activeModalityId));

    const nameSpan = document.createElement('span');
    nameSpan.textContent = mod.name;
    btn.appendChild(nameSpan);

    const tag = document.createElement('span');
    tag.className = mod.bundledOffline ? 'mod-tag' : 'mod-tag cloud';
    tag.textContent = mod.sotaBeat ? 'SOTA' : mod.bundledOffline ? 'Offline' : 'HF';
    btn.appendChild(tag);

    btn.addEventListener('click', () => {
      if (batchRunning) return;
      void selectModality(mod.id, true);
    });
    elModalityPills.appendChild(btn);
  }
  elBtnAllModalities.textContent = showAllModalities ? 'Solo 6 Offline' : '+ 6 más (12/12)';
  elModalityPills.classList.toggle('expanded', showAllModalities);
  elModalityPills.parentElement?.classList.toggle('expanded', showAllModalities);
  elModalitySelect.value = activeModalityId;
}

function renderProvenance() {
  const mod = getModality(activeModalityId);
  const fam = MODEL_FAMILIES[activeFamilyId];
  elModelMetaPill.textContent = `${fam.paramsLabel} · ${fam.compressionLabel} vs MedViTV2-L · ${fam.otaSizeLabel}`;
  elModalityTitle.textContent = mod.name;
  elModalitySub.textContent = `${mod.organSystem} · ${mod.imagingType}`;
  elKpiSizeTag.textContent = fam.paramsLabel.replace(' params', '');

  const items: [string, string][] = [
    ['Zenith v5 (297K) Test AUC', mod.paperAucV5],
    ['Zenith v5.5 (1.23M) Test AUC', mod.paperAucV55],
    ['MedViTV2-L (162.9M) Ref', mod.medvitSota],
    ['Compresión Activa', `${fam.compressionLabel} (${fam.paramsLabel})`],
  ];
  elProvenanceGrid.replaceChildren();
  for (const [k, v] of items) {
    const cell = document.createElement('div');
    cell.className = 'prov-cell';
    const sk = document.createElement('span');
    sk.className = 'prov-k';
    sk.textContent = k;
    const sv = document.createElement('strong');
    sv.className = 'prov-v';
    sv.textContent = v;
    cell.append(sk, sv);
    elProvenanceGrid.appendChild(cell);
  }
}

function renderGallery() {
  elGallery.replaceChildren();
  const modManifest = manifest?.modalities[activeModalityId];
  const mod = getModality(activeModalityId);

  if (!modManifest || modManifest.samples.length === 0) {
    elGalleryCount.textContent = 'Sin muestras locales';
    elGalleryCaption.textContent =
      'Esta modalidad se descarga bajo demanda desde Hugging Face y se guarda offline. Usa Capturar foto o Subir imagen para diagnosticar.';
    elBtnRunBatch.disabled = true;
    elBatchBtnTitle.textContent = 'Requiere imagen propia';
    elBatchBtnDesc.textContent = 'Sube o captura un estudio para evaluar esta especialidad';
    return;
  }

  elBtnRunBatch.disabled = false;
  elBatchBtnTitle.textContent = `Auditar ${modManifest.samples.length} muestras de test`;
  elBatchBtnDesc.textContent = 'Mide precisión real y FPS en tu dispositivo';
  elGalleryCount.textContent = `${modManifest.samples.length} / ${modManifest.totalTestSetSize.toLocaleString()} test`;
  elGalleryCaption.textContent = `Muestras reales estratificadas del split oficial test de ${mod.name}. Toca cualquiera para diagnosticar y localizar ROI.`;

  for (const sample of modManifest.samples) {
    const card = document.createElement('button');
    card.type = 'button';
    card.className = `sample-card${activeSample?.id === sample.id ? ' active' : ''}`;
    card.dataset.sampleId = sample.id;

    const img = document.createElement('img');
    img.className = 'sample-thumb';
    img.src = sample.file;
    img.alt = `${mod.name} test #${sample.testIndex}`;
    img.loading = 'lazy';

    const meta = document.createElement('div');
    meta.className = 'sample-meta';
    const idxEl = document.createElement('span');
    idxEl.className = 'sample-idx';
    idxEl.textContent = `TEST #${sample.testIndex}`;
    const lblEl = document.createElement('span');
    lblEl.className = 'sample-label';
    lblEl.textContent = mod.classesEs[sample.trueClass] ?? sample.trueLabel;

    meta.append(idxEl, lblEl);
    card.append(img, meta);
    card.addEventListener('click', () => {
      if (batchRunning) return;
      if (window.innerWidth < 900 && elWorkspace.getAttribute('data-mobile-tab') === 'test') {
        setMobileTab('diagnose');
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
      void runSample(sample, true);
    });
    elGallery.appendChild(card);
  }
}

function renderInferenceResults(res: InferenceResponse) {
  const mod = getModality(activeModalityId);
  const topEs = mod.classesEs[res.topClass] ?? mod.classes[res.topClass];
  const topEn = mod.classes[res.topClass] ?? `Class ${res.topClass}`;

  elPredEs.textContent = topEs;
  elPredEn.textContent = `${topEn} · ${mod.name}`;
  elKpiConf.textContent = `${(res.topProb * 100).toFixed(1)}%`;
  updateGauge(res.topProb);
  elKpiEntropy.textContent = res.entropy.toFixed(3);
  elLatencyPill.textContent = `${res.latencyMs.toFixed(1)} ms`;
  elBackendBadge.textContent =
    res.backend === 'webgpu' ? 'ONNX · WebGPU' : 'ONNX · WASM SIMD';
  elSourcePill.textContent =
    res.modelSource === 'local-bundle'
      ? `Bundle ${(res.modelBytes / 1024 / 1024).toFixed(1)} MB`
      : res.modelSource === 'cache-api'
        ? `Offline Cache ${(res.modelBytes / 1024 / 1024).toFixed(1)} MB`
        : `HF → Cached ${(res.modelBytes / 1024 / 1024).toFixed(1)} MB`;
  elProbModeTag.textContent = mod.isMultilabel ? 'Sigmoid (14 etiquetas)' : 'Softmax';

  if (activeSample) {
    elGtMatchBadge.hidden = false;
    const isHit = res.topClass === activeSample.trueClass;
    elGtMatchBadge.className = `match-badge ${isHit ? 'hit' : 'miss'}`;
    const trueEs = mod.classesEs[activeSample.trueClass] ?? activeSample.trueLabel;
    elGtMatchBadge.textContent = isHit
      ? `✓ Coincide Test Oficial (${trueEs})`
      : `Real Test: ${trueEs}`;
  } else {
    elGtMatchBadge.hidden = true;
  }

  const indexed = res.probs.map((prob, idx) => ({ prob, idx }));
  indexed.sort((a, b) => b.prob - a.prob);
  const displayed = indexed.slice(0, Math.min(indexed.length, 8));

  elProbBars.replaceChildren();
  for (const item of displayed) {
    const row = document.createElement('div');
    row.className = 'prob-row';

    const head = document.createElement('div');
    head.className = 'prob-row-head';

    const name = document.createElement('span');
    name.className = 'prob-name';
    name.textContent = mod.classesEs[item.idx] ?? mod.classes[item.idx];

    if (activeSample && activeSample.trueClass === item.idx) {
      const gt = document.createElement('span');
      gt.className = 'gt-pill';
      gt.textContent = 'Real';
      name.appendChild(gt);
    }

    const pct = document.createElement('span');
    pct.className = 'prob-pct';
    pct.textContent = `${(item.prob * 100).toFixed(1)}%`;

    head.append(name, pct);

    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = `bar-fill${item.idx === res.topClass ? ' top' : ''}`;
    fill.style.inlineSize = `${Math.max(1.5, item.prob * 100)}%`;
    track.appendChild(fill);

    row.append(head, track);
    elProbBars.appendChild(row);
  }
}

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`No se pudo cargar la imagen: ${src}`));
    img.src = src;
  });
}

function dispatchInference(
  img: HTMLImageElement,
  computeSaliency: boolean
): Promise<InferenceResponse> {
  const mod = getModality(activeModalityId);
  const { localUrl, remoteUrl } = resolveModelUrls(
    activeFamilyId,
    activeModalityId,
    APP_BASE_URL
  );
  const rgba = extractRgba224(img);
  const reqId = ++requestCounter;
  activeRequestId = reqId;

  return new Promise<InferenceResponse>((resolve, reject) => {
    pendingInferResolvers.set(reqId, { resolve, reject });
    worker.postMessage(
      {
        type: 'infer',
        requestId: reqId,
        modelKey: `${activeFamilyId}:${activeModalityId}`,
        localUrl,
        remoteUrl,
        rgba: rgba.buffer,
        isMultilabel: mod.isMultilabel,
        computeSaliency,
        saliencyGridSize,
      },
      [rgba.buffer]
    );
  });
}

async function runSample(sample: SampleEntry, userTriggered = true) {
  const mod = getModality(activeModalityId);
  activeSample = sample;
  currentImageTag = `TEST #${sample.testIndex}`;
  elHudSampleTag.textContent = currentImageTag;
  lastInference = null;
  lastSaliency = null;
  elPredEs.textContent = 'Analizando…';
  elPredEn.textContent = `${mod.name} · Inferencia local`;
  elGtMatchBadge.hidden = true;
  elKpiRoiMs.textContent = 'Calculando…';

  elGallery.querySelectorAll('.sample-card').forEach((el) => {
    el.classList.toggle('active', (el as HTMLElement).dataset.sampleId === sample.id);
  });

  try {
    const img = await loadImageElement(sample.file);
    currentImage = img;
    redrawCanvas();
    if (userTriggered) void triggerHapticLight();
    await dispatchInference(img, true);
  } catch (err) {
    elPredEs.textContent = 'Error de carga';
    elPredEn.textContent = err instanceof Error ? err.message : String(err);
    setProgress(false);
  }
}

async function runUploadedFile(file: File) {
  const mod = getModality(activeModalityId);
  const objectUrl = URL.createObjectURL(file);
  activeSample = null;
  currentImageTag = file.name.slice(0, 22);
  elHudSampleTag.textContent = `Local · ${currentImageTag}`;
  lastInference = null;
  lastSaliency = null;
  elPredEs.textContent = 'Analizando imagen…';
  elPredEn.textContent = `${mod.name} · 100% en tu dispositivo`;
  elGtMatchBadge.hidden = true;
  elKpiRoiMs.textContent = 'Calculando…';
  elGallery.querySelectorAll('.sample-card').forEach((el) => el.classList.remove('active'));

  try {
    const img = await loadImageElement(objectUrl);
    currentImage = img;
    redrawCanvas();
    void triggerHapticLight();
    await dispatchInference(img, true);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

async function runBatchTestSuite() {
  const modManifest = manifest?.modalities[activeModalityId];
  const mod = getModality(activeModalityId);
  if (!modManifest || modManifest.samples.length === 0 || batchRunning) return;

  batchRunning = true;
  elBtnRunBatch.disabled = true;
  elBatchRows.replaceChildren();
  elBatchAccPill.textContent = 'Evaluando…';
  elBatchSummary.textContent = `Ejecutando ${modManifest.samples.length} imágenes oficiales de test localmente…`;

  const results: BatchItemResult[] = [];
  let hits = 0;
  let latencySum = 0;

  try {
    for (let i = 0; i < modManifest.samples.length; i++) {
      const sample = modManifest.samples[i];
      setProgress(
        true,
        `Auditando Test Oficial (${i + 1}/${modManifest.samples.length})…`,
        (i + 0.5) / modManifest.samples.length
      );
      activeSample = sample;
      currentImageTag = `AUDIT #${sample.testIndex}`;
      elHudSampleTag.textContent = currentImageTag;
      const img = await loadImageElement(sample.file);
      currentImage = img;
      lastSaliency = null;
      redrawCanvas();

      const res = await dispatchInference(img, false);
      const match = res.topClass === sample.trueClass;
      if (match) hits++;
      latencySum += res.latencyMs;
      results.push({
        sample,
        predClass: res.topClass,
        predConf: res.topProb,
        match,
        latencyMs: res.latencyMs,
      });

      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'batch-row';
      const dot = document.createElement('span');
      dot.className = `batch-dot ${match ? 'hit' : 'miss'}`;
      dot.textContent = match ? '✓' : '✕';

      const info = document.createElement('span');
      const predEs = mod.classesEs[res.topClass] ?? mod.classes[res.topClass];
      const trueEs = mod.classesEs[sample.trueClass] ?? sample.trueLabel;
      info.textContent = match
        ? `#${sample.testIndex} · ${predEs}`
        : `#${sample.testIndex} · Pred: ${predEs} (Real: ${trueEs})`;

      const confEl = document.createElement('strong');
      confEl.style.fontFamily = 'var(--font-mono)';
      confEl.textContent = `${(res.topProb * 100).toFixed(0)}%`;

      const msEl = document.createElement('span');
      msEl.style.fontFamily = 'var(--font-mono)';
      msEl.style.color = 'var(--text-muted)';
      msEl.textContent = `${res.latencyMs.toFixed(0)}ms`;

      row.append(dot, info, confEl, msEl);
      row.addEventListener('click', () => {
        if (batchRunning) return;
        if (window.innerWidth < 900 && elWorkspace.getAttribute('data-mobile-tab') === 'test') {
          setMobileTab('diagnose');
          window.scrollTo({ top: 0, behavior: 'smooth' });
        }
        void runSample(sample, true);
      });
      elBatchRows.appendChild(row);
    }

    const acc = (hits / results.length) * 100;
    const meanMs = latencySum / results.length;
    const fps = 1000 / Math.max(meanMs, 1e-3);
    elBatchAccPill.textContent = `${hits}/${results.length} (${acc.toFixed(0)}%)`;
    elBatchSummary.innerHTML = `<strong>Resultado local (${MODEL_FAMILIES[activeFamilyId].shortName}):</strong> ${hits}/${results.length} aciertos (<strong>${acc.toFixed(1)}%</strong>) · Media <strong>${meanMs.toFixed(1)} ms/img</strong> (<strong>${fps.toFixed(1)} FPS</strong>). Toca cualquier fila para inspeccionar su ROI.`;

    if (results.length > 0 && currentImage) {
      await dispatchInference(currentImage, true);
    }
  } finally {
    batchRunning = false;
    elBtnRunBatch.disabled = false;
    setProgress(false);
  }
}

async function selectModality(id: string, userTriggered = true) {
  activeModalityId = id;
  renderModalityPills();
  renderProvenance();
  renderGallery();
  elBatchRows.replaceChildren();
  elBatchAccPill.textContent = 'Listo';
  elBatchSummary.textContent =
    'Pulsa Auditar Test Set para evaluar en vivo todas las muestras oficiales de test de esta modalidad en tu dispositivo.';

  const modManifest = manifest?.modalities[id];
  if (modManifest && modManifest.samples.length > 0) {
    await runSample(modManifest.samples[0], userTriggered);
  } else {
    activeSample = null;
    lastInference = null;
    lastSaliency = null;
    updateGauge(0);
    elKpiConf.textContent = '--%';
    elKpiEntropy.textContent = '--';
    elKpiRoiMs.textContent = '--';
    elPredEs.textContent = 'Esperando imagen';
    elPredEn.textContent = `Sube o captura una imagen para ${getModality(id).name}`;
    elGtMatchBadge.hidden = true;
    elProbBars.replaceChildren();
    redrawCanvas();
  }
}

// Worker Message Handler
worker.addEventListener('message', (event: MessageEvent) => {
  const data = event.data;
  if (data.type === 'status') {
    if (data.phase === 'ready' || data.phase === 'error') {
      setProgress(false);
    } else if (data.phase === 'downloading') {
      setProgress(true, 'Descargando ONNX desde Hugging Face (se cachea offline)…', data.progress ?? 0.2);
    } else if (data.phase === 'loading-local') {
      setProgress(true, 'Cargando modelo ONNX local…', data.progress ?? 0.4);
    } else if (data.phase === 'initializing') {
      setProgress(true, 'Compilando grafo ONNX en tu dispositivo…', data.progress ?? 0.85);
    } else if (data.phase === 'inferring') {
      setProgress(true, 'Ejecutando inferencia neuronal 224×224…', 0.65);
    } else if (data.phase === 'saliency') {
      setProgress(
        true,
        `Calculando mapa ROI (${saliencyGridSize}×${saliencyGridSize})…`,
        data.progress ?? 0.3
      );
    }
    return;
  }

  if (data.type === 'result') {
    const res = data as InferenceResponse;
    const resolver = pendingInferResolvers.get(res.requestId);
    if (resolver) {
      pendingInferResolvers.delete(res.requestId);
      resolver.resolve(res);
    }
    if (res.requestId === activeRequestId) {
      lastInference = res;
      renderInferenceResults(res);
      redrawCanvas();
    }
    return;
  }

  if (data.type === 'saliency') {
    const sal = data as SaliencyResponse;
    if (sal.requestId === activeRequestId) {
      lastSaliency = sal;
      elKpiRoiMs.textContent = `${sal.saliencyMs.toFixed(0)} ms`;
      redrawCanvas();
    }
    return;
  }

  if (data.type === 'error') {
    const resolver = pendingInferResolvers.get(data.requestId);
    if (resolver) {
      pendingInferResolvers.delete(data.requestId);
      resolver.reject(new Error(data.message));
    }
    elPredEs.textContent = 'Error de inferencia local';
    elPredEn.textContent = data.message;
    setProgress(false);
    return;
  }

  if (data.type === 'cache-stats') {
    const resolver = pendingCacheResolvers.get(data.requestId);
    if (resolver) {
      pendingCacheResolvers.delete(data.requestId);
      resolver(data);
    }
  }
});

function queryCacheStats(clear = false) {
  const reqId = ++requestCounter;
  return new Promise<{
    count: number;
    totalBytes: number;
    entries: { url: string; bytes: number }[];
    hasWebGpu: boolean;
    activeBackend: 'webgpu' | 'wasm';
  }>((resolve) => {
    pendingCacheResolvers.set(reqId, resolve);
    worker.postMessage({ type: clear ? 'clear-cache' : 'cache-stats', requestId: reqId });
  });
}

async function openCacheDialog() {
  elDlgCache.showModal();
  elCacheSummary.textContent = 'Leyendo Cache API y capacidades WebGPU/WASM…';
  elCacheList.replaceChildren();
  const stats = await queryCacheStats(false);
  renderCacheStats(stats);
}

function renderCacheStats(stats: {
  count: number;
  totalBytes: number;
  entries: { url: string; bytes: number }[];
  hasWebGpu: boolean;
  activeBackend: 'webgpu' | 'wasm';
}) {
  elCacheSummary.textContent =
    `Backend activo: ${stats.activeBackend.toUpperCase()} | ` +
    `WebGPU: ${stats.hasWebGpu ? 'Disponible' : 'No disponible (WASM SIMD)'} | ` +
    `Modelos cacheados offline: ${stats.count} (${(stats.totalBytes / 1024 / 1024).toFixed(2)} MB)`;

  elCacheList.replaceChildren();
  if (stats.entries.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'cache-item';
    empty.textContent = 'Aún no hay modelos extra guardados en Cache API.';
    elCacheList.appendChild(empty);
    return;
  }
  for (const item of stats.entries) {
    const row = document.createElement('div');
    row.className = 'cache-item';
    const name = document.createElement('span');
    name.textContent = item.url.split('/').pop() ?? item.url;
    const sz = document.createElement('strong');
    sz.textContent = `${(item.bytes / 1024 / 1024).toFixed(2)} MB`;
    row.append(name, sz);
    elCacheList.appendChild(row);
  }
}

// Two-state color-scheme toggle synchronized with <meta name="color-scheme"> (Modern Web Guidance)
function toggleColorScheme() {
  const osDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  const osScheme = osDark ? 'dark' : 'light';
  const stored = elColorSchemeMeta.content === 'dark' || elColorSchemeMeta.content === 'light'
    ? elColorSchemeMeta.content
    : null;
  const currentRendered = stored ?? osScheme;
  const target = currentRendered === 'dark' ? 'light' : 'dark';

  if (target === osScheme) {
    elColorSchemeMeta.content = 'light dark';
    try {
      localStorage.removeItem('color-scheme');
    } catch {
      // Ignore storage errors
    }
  } else {
    elColorSchemeMeta.content = target;
    try {
      localStorage.setItem('color-scheme', target);
    } catch {
      // Ignore storage errors
    }
  }
}

function setRoiPrecision(grid: 3 | 5) {
  if (saliencyGridSize === grid) return;
  saliencyGridSize = grid;
  elBtnRoiFast.classList.toggle('active', grid === 3);
  elBtnRoiPrecise.classList.toggle('active', grid === 5);
  if (currentImage && !batchRunning) {
    lastSaliency = null;
    elKpiRoiMs.textContent = 'Calculando…';
    void dispatchInference(currentImage, true);
  }
}

function installDialogClosedByFallback() {
  for (const dialog of document.querySelectorAll<HTMLDialogElement>('dialog')) {
    dialog.addEventListener('close', () => {
      dialog.returnValue = '';
    });
  }
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const isOutside = (e: PointerEvent, dialog: HTMLDialogElement) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of document.querySelectorAll<HTMLDialogElement>('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener('pointerdown', (e) => {
        pressedOutside = isOutside(e, dialog);
      });
      dialog.addEventListener('pointerup', (e) => {
        if (pressedOutside && isOutside(e, dialog)) dialog.close();
      });
    }
  }
}

function wireEvents() {
  elBtnAllModalities.addEventListener('click', () => {
    showAllModalities = !showAllModalities;
    renderModalityPills();
  });

  elModalitySelect.addEventListener('change', () => {
    if (batchRunning) {
      elModalitySelect.value = activeModalityId;
      return;
    }
    const nextId = elModalitySelect.value;
    const mod = getModality(nextId);
    if (!mod.bundledOffline && !showAllModalities) {
      showAllModalities = true;
    }
    void selectModality(nextId, true);
  });

  elFamilySelect.addEventListener('change', () => {
    activeFamilyId = elFamilySelect.value as ModelFamilyId;
    renderProvenance();
    if (activeSample) {
      void runSample(activeSample, true);
    } else if (currentImage) {
      lastSaliency = null;
      elKpiRoiMs.textContent = 'Calculando…';
      void dispatchInference(currentImage, true);
    }
  });

  elChkHeatmap.addEventListener('change', () => {
    showHeatmap = elChkHeatmap.checked;
    redrawCanvas();
  });

  elChkBoxes.addEventListener('change', () => {
    showBoxes = elChkBoxes.checked;
    redrawCanvas();
  });

  elBtnRoiFast.addEventListener('click', () => setRoiPrecision(3));
  elBtnRoiPrecise.addEventListener('click', () => setRoiPrecision(5));

  elRngOpacity.addEventListener('input', () => {
    const val = Number(elRngOpacity.value);
    heatmapOpacity = val / 100;
    elOpacityValue.textContent = `${val}%`;
    redrawCanvas();
  });

  elSelColormap.addEventListener('change', () => {
    colormap = elSelColormap.value as ColormapId;
    redrawCanvas();
  });

  elInputCamera.addEventListener('change', () => {
    const file = elInputCamera.files?.[0];
    if (file) void runUploadedFile(file);
    elInputCamera.value = '';
  });

  elInputUpload.addEventListener('change', () => {
    const file = elInputUpload.files?.[0];
    if (file) void runUploadedFile(file);
    elInputUpload.value = '';
  });

  elBtnRunBatch.addEventListener('click', () => {
    void runBatchTestSuite();
  });

  document.getElementById('btn-about')!.addEventListener('click', () => {
    elDlgAbout.showModal();
  });

  document.getElementById('btn-cache')!.addEventListener('click', () => {
    void openCacheDialog();
  });

  elBtnClearCache.addEventListener('click', async () => {
    const stats = await queryCacheStats(true);
    renderCacheStats(stats);
  });

  document.getElementById('btn-theme')!.addEventListener('click', () => {
    toggleColorScheme();
  });

  window.addEventListener('storage', (e) => {
    if (e.key === 'color-scheme') {
      elColorSchemeMeta.content =
        e.newValue === 'light' || e.newValue === 'dark' ? e.newValue : 'light dark';
    }
  });

  // Modern liquid-glass bottom app bar tabs
  document.querySelectorAll<HTMLButtonElement>('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.nav ?? 'diagnose';
      setMobileTab(tab);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  });

  installDialogClosedByFallback();
}

async function bootstrap() {
  if (Capacitor.isNativePlatform()) {
    document.getElementById('apk-download-card')?.setAttribute('hidden', '');
    document.getElementById('btn-download-apk')?.setAttribute('hidden', '');
  }
  populateModalitySelect();
  wireEvents();
  renderModalityPills();
  renderProvenance();

  try {
    const resp = await fetch('./samples/manifest.json');
    if (resp.ok) {
      manifest = (await resp.json()) as SampleManifest;
    }
  } catch {
    manifest = null;
  }

  await selectModality(activeModalityId, false);

  if ('serviceWorker' in navigator && window.location.protocol.startsWith('http')) {
    navigator.serviceWorker.register('./sw.js').catch(() => {});
  }
}

void bootstrap();
