import './style.css';
import { Capacitor } from '@capacitor/core';
import {
  MODALITIES,
  MODEL_FAMILIES,
  getModality,
  resolveModelUrls,
  type ModalityInfo,
  type ModelFamilyId,
} from './data/modalities';
import {
  detectInitialLang,
  ORGAN_SYSTEM_EN,
  persistLang,
  STRINGS,
  type Lang,
} from './i18n';
import {
  exportClinicalReportPng,
  extractRgba224,
  renderDiagnosticCanvas,
  sampleAttentionAt,
  type ColormapId,
  type ScanAnimState,
} from './ui/heatmap';
import type {
  CompareResponse,
  InferenceResponse,
  ModelCompareItem,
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
let activeLang: Lang = detectInitialLang();
let manifest: SampleManifest | null = null;
let showAllModalities = false;
let activeModalityId = 'bloodmnist';
let activeFamilyId: ModelFamilyId = 'zenith_v5_297k';
let activeSample: SampleEntry | null = null;
let currentImage: HTMLImageElement | null = null;
let currentImageTag = STRINGS[activeLang].sampleTagOfficial;
let lastInference: InferenceResponse | null = null;
let lastSaliency: SaliencyResponse | null = null;
let requestCounter = 0;
let activeRequestId = 0;
let batchRunning = false;
let compareRunning = false;
let lastCompareResults: ModelCompareItem[] | null = null;
let selectedSaliencyClass: number | null = null;

// Overlay & ROI options (default Fast 3x3 -> ~0.8s!)
let showHeatmap = true;
let showContours = true;
let showBoxes = true;
let splitCompareEnabled = false;
let splitRatio = 0.46;
let splitDragging = false;
let heatmapOpacity = 0.62;
let colormap: ColormapId = 'clinical';
let saliencyGridSize: 3 | 5 = 3;
let hoverPoint: { nx: number; ny: number; value: number } | null = null;

// Live scanning laser animation state (respects prefers-reduced-motion)
const scanAnim: ScanAnimState = {
  active: false,
  phase: 'inferring',
  progress: 0,
  gridSize: 3,
  timeSec: 0,
};
let scanRafId = 0;
let scanStartMs = 0;
const prefersReducedMotion = () =>
  typeof window !== 'undefined' &&
  window.matchMedia &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches;

const pendingInferResolvers = new Map<
  number,
  { resolve: (res: InferenceResponse) => void; reject: (err: Error) => void }
>();
const pendingCompareResolvers = new Map<
  number,
  { resolve: (res: CompareResponse) => void; reject: (err: Error) => void }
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
const elCanvasStage = document.getElementById('canvas-stage')!;
const elCanvas = document.getElementById('diagnostic-canvas') as HTMLCanvasElement;
const elHudSampleTag = document.getElementById('hud-sample-tag')!;
const elHudInspector = document.getElementById('hud-inspector')!;
const elCanvasDropHint = document.getElementById('canvas-drop-hint')!;
const elProgressBox = document.getElementById('worker-progress-bar')!;
const elProgressLabel = document.getElementById('worker-progress-label')!;
const elProgressPct = document.getElementById('worker-progress-pct')!;
const elProgressFill = document.getElementById('worker-progress-fill')!;
const elChkHeatmap = document.getElementById('chk-heatmap') as HTMLInputElement;
const elChkContours = document.getElementById('chk-contours') as HTMLInputElement;
const elChkBoxes = document.getElementById('chk-boxes') as HTMLInputElement;
const elChkSplit = document.getElementById('chk-split') as HTMLInputElement;
const elBtnRoiFast = document.getElementById('btn-roi-fast') as HTMLButtonElement;
const elBtnRoiPrecise = document.getElementById('btn-roi-precise') as HTMLButtonElement;
const elRngOpacity = document.getElementById('rng-opacity') as HTMLInputElement;
const elOpacityValue = document.getElementById('opacity-value')!;
const elSelColormap = document.getElementById('sel-colormap') as HTMLSelectElement;
const elInputCamera = document.getElementById('input-camera') as HTMLInputElement;
const elInputUpload = document.getElementById('input-upload') as HTMLInputElement;
const elBtnCompareModels = document.getElementById('btn-compare-models') as HTMLButtonElement;
const elBtnExportPng = document.getElementById('btn-export-png') as HTMLButtonElement;
const elBtnRunBatch = document.getElementById('btn-run-batch') as HTMLButtonElement;
const elBatchBtnTitle = document.getElementById('batch-btn-title')!;
const elBatchBtnDesc = document.getElementById('batch-btn-desc')!;
const elGallery = document.getElementById('test-gallery')!;
const elGalleryCount = document.getElementById('gallery-count-pill')!;
const elGalleryCaption = document.getElementById('gallery-caption')!;
const elGtMatchBadge = document.getElementById('gt-match-badge')!;
const elPredEs = document.getElementById('pred-class-es')!;
const elPredEn = document.getElementById('pred-class-en')!;
const elMultilabelFindings = document.getElementById('multilabel-findings')!;
const elGaugeArc = document.getElementById('gauge-arc') as unknown as SVGPathElement;
const elKpiConf = document.getElementById('kpi-confidence')!;
const elKpiEntropy = document.getElementById('kpi-entropy')!;
const elKpiRoiMs = document.getElementById('kpi-roi-ms')!;
const elKpiSizeTag = document.getElementById('kpi-size-tag')!;
const elProbModeTag = document.getElementById('prob-mode-tag')!;
const elBtnResetSalClass = document.getElementById('btn-reset-sal-class') as HTMLButtonElement;
const elProbBars = document.getElementById('prob-bars')!;
const elCompareCard = document.getElementById('compare-card')!;
const elCompareConsensus = document.getElementById('compare-consensus-pill')!;
const elCompareGrid = document.getElementById('compare-grid')!;
const elBatchAccPill = document.getElementById('batch-acc-pill')!;
const elBatchSummary = document.getElementById('batch-summary')!;
const elBatchRows = document.getElementById('batch-rows')!;
const elProvenanceGrid = document.getElementById('provenance-grid')!;
const elWorkspace = document.getElementById('workspace-root')!;
const elDlgAbout = document.getElementById('dlg-about') as HTMLDialogElement;
const elDlgCache = document.getElementById('dlg-cache') as HTMLDialogElement;
const elDlgMobileMenu = document.getElementById('dlg-mobile-menu') as HTMLDialogElement;
const elBtnMobileMenu = document.getElementById('btn-mobile-menu') as HTMLButtonElement;
const elMenuBackendBadge = document.getElementById('menu-backend-badge')!;
const elCacheSummary = document.getElementById('cache-hw-summary')!;
const elCacheList = document.getElementById('cache-file-list')!;
const elBtnClearCache = document.getElementById('btn-clear-cache') as HTMLButtonElement;
const elBtnLang = document.getElementById('btn-lang') as HTMLButtonElement;
const elColorSchemeMeta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]')!;

function t() {
  return STRINGS[activeLang];
}

function getOrganSystem(mod: ModalityInfo): string {
  return activeLang === 'en' ? (ORGAN_SYSTEM_EN[mod.id] ?? mod.organSystem) : mod.organSystem;
}

function getClassPrimary(mod: ModalityInfo, idx: number): string {
  return activeLang === 'en'
    ? (mod.classes[idx] ?? `Class ${idx}`)
    : (mod.classesEs[idx] ?? mod.classes[idx] ?? `Clase ${idx}`);
}

function getClassSecondary(mod: ModalityInfo, idx: number): string {
  return activeLang === 'en'
    ? (mod.classesEs[idx] ?? mod.classes[idx] ?? `Class ${idx}`)
    : (mod.classes[idx] ?? `Class ${idx}`);
}

function applyStaticTranslations() {
  const s = t();
  document.documentElement.lang = activeLang;
  document.title = s.pageTitle;
  elBtnLang.textContent = activeLang === 'es' ? 'EN' : 'ES';
  elBtnLang.setAttribute('aria-label', s.langBtnAria);

  const setText = (id: string, val: string) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };

  setText('privacy-pill-text', s.privacyBadge);
  document.getElementById('privacy-pill')?.setAttribute('title', s.privacyTitle);
  const apkBtn = document.getElementById('btn-download-apk');
  apkBtn?.setAttribute('aria-label', s.apkBtnAria);
  apkBtn?.setAttribute('title', s.apkBtnTitle);
  document.getElementById('btn-cache')?.setAttribute('aria-label', s.cacheBtnAria);
  document.getElementById('btn-cache')?.setAttribute('title', s.cacheBtnAria);
  document.getElementById('btn-theme')?.setAttribute('aria-label', s.themeBtnAria);
  document.getElementById('btn-theme')?.setAttribute('title', s.themeBtnAria);
  document.getElementById('btn-about')?.setAttribute('aria-label', s.aboutBtnAria);
  document.getElementById('btn-about')?.setAttribute('title', s.aboutBtnAria);

  setText('lbl-specialty', s.specialtyLabel);
  setText('lbl-model', s.modelLabel);
  const famOpts = elFamilySelect.options;
  if (famOpts.length >= 3) {
    famOpts[0].textContent = s.modelOptionV5;
    famOpts[1].textContent = s.modelOptionV55;
    famOpts[2].textContent = s.modelOptionConvnext;
  }

  setText('lbl-heatmap', s.heatmapToggle);
  setText('lbl-contours', s.contoursToggle);
  setText('lbl-boxes', s.boxesToggle);
  setText('lbl-split', s.splitToggle);
  elBtnRoiFast.textContent = s.roiFast;
  elBtnRoiPrecise.textContent = s.roiPrecise;
  setText('lbl-opacity', s.opacityLabel);
  setText('lbl-palette', s.paletteLabel);
  setText('lbl-drop-hint', s.dropHint);
  if (elSelColormap.options.length >= 4) {
    elSelColormap.options[0].textContent = s.paletteBotanical;
    elSelColormap.options[1].textContent = s.paletteTurbo;
    elSelColormap.options[2].textContent = s.paletteInferno;
    elSelColormap.options[3].textContent = s.paletteViridis;
  }

  setText('lbl-capture-title', s.captureTitle);
  setText('lbl-capture-desc', s.captureDesc);
  setText('lbl-upload-title', s.uploadTitle);
  setText('lbl-upload-desc', s.uploadDesc);
  setText('lbl-compare-title', s.compareBtnTitle);
  setText('lbl-compare-desc', s.compareBtnDesc);
  setText('lbl-export-title', s.exportBtnTitle);
  setText('lbl-export-desc', s.exportBtnDesc);
  setText('lbl-gallery-title', s.galleryTitle);
  setText('lbl-hero-eyebrow', s.heroEyebrow);
  setText('lbl-confidence', s.confidenceLabel);
  setText('lbl-entropy', s.entropyLabel);
  setText('lbl-roi', s.roiLabel);
  setText('lbl-local-net', s.localNetLabel);
  setText('lbl-prob-title', s.probTitle);
  setText('lbl-prob-hint', s.probHint);
  elBtnResetSalClass.textContent = s.resetPrimaryClass;
  setText('lbl-compare-card-title', s.compareCardTitle);
  setText('lbl-compare-card-sub', s.compareCardSub);
  setText('lbl-batch-title', s.batchCardTitle);
  setText('lbl-batch-sub', s.batchCardSub);
  setText('lbl-apk-title', s.apkCardTitle);
  setText('lbl-apk-badge', s.apkCardBadge);
  setText('lbl-apk-sub', s.apkCardSub);
  setText('lbl-apk-dl-title', s.apkDlTitle);
  setText('lbl-apk-dl-desc', s.apkDlDesc);
  setText('lbl-prov-title', s.provTitle);
  setText('lbl-prov-lean', s.provLeanBadge);
  setText('lbl-github-link', s.githubCode);
  setText('lbl-nav-diagnose', s.navDiagnose);
  setText('lbl-nav-test', s.navTest);
  setText('lbl-nav-models', s.navModels);

  const disclaimerEl = document.getElementById('lbl-disclaimer');
  if (disclaimerEl) {
    disclaimerEl.innerHTML =
      `<strong>${s.provDisclaimerLead}</strong> ${s.provDisclaimerMid} ` +
      `(<a href="https://doi.org/10.5281/zenodo.25131443" target="_blank" rel="noopener">DOI 10.5281/zenodo.25131443</a>) ` +
      `${s.provDisclaimerTail}`;
  }

  setText('dlg-about-title', s.aboutTitle);
  const aboutBody = document.getElementById('dlg-about-body');
  if (aboutBody) {
    aboutBody.innerHTML =
      `<p><strong>${s.aboutPrivacyLead}</strong> ${s.aboutPrivacyBody} <strong>${s.aboutPrivacyBold}</strong></p>` +
      `<ul class="dialog-list">` +
      `<li><strong>${s.aboutLeanLead}</strong> ${s.aboutLeanBody}</li>` +
      `<li><strong>${s.aboutRoiLead}</strong> ${s.aboutRoiBody}</li>` +
      `<li><strong>${s.aboutDisclaimerLead}</strong> ${s.aboutDisclaimerBody}</li>` +
      `</ul>`;
  }
  setText('lbl-about-ok', s.aboutOk);
  setText('dlg-cache-title', s.cacheTitle);
  elBtnClearCache.textContent = s.cacheClear;
  setText('lbl-cache-close', s.cacheClose);

  // Mobile "+" View Grid Menu translations
  elBtnMobileMenu.setAttribute('aria-label', s.menuOpenAria);
  elBtnMobileMenu.setAttribute('title', s.menuTitle);
  document.getElementById('btn-close-mobile-menu')?.setAttribute('aria-label', s.menuCloseAria);
  setText('dlg-mobile-menu-title', s.menuTitle);
  setText('menu-privacy-text', s.privacyBadge);
  setText('lbl-menu-lang-title', s.menuLangTitle);
  setText('lbl-menu-lang-sub', s.menuLangSub);
  setText('lbl-menu-theme-title', s.menuThemeTitle);
  setText('lbl-menu-cache-title', s.menuCacheTitle);
  setText('lbl-menu-cache-sub', s.menuCacheSub);
  setText('lbl-menu-about-title', s.menuAboutTitle);
  setText('lbl-menu-about-sub', s.menuAboutSub);
  setText('lbl-menu-compare-title', s.menuCompareTitle);
  setText('lbl-menu-compare-sub', s.menuCompareSub);
  setText('lbl-menu-export-title', s.menuExportTitle);
  setText('lbl-menu-export-sub', s.menuExportSub);
  setText('lbl-menu-apk-title', s.menuApkTitle);
  setText('lbl-menu-apk-sub', s.menuApkSub);
  updateMenuThemeLabel();

  if (!lastInference) {
    elBackendBadge.textContent = s.backendInit;
    elMenuBackendBadge.textContent = s.backendInit;
  }
}

function setLanguage(lang: Lang, persist = true) {
  activeLang = lang;
  if (persist) persistLang(lang);
  applyStaticTranslations();
  populateModalitySelect();
  renderModalityPills();
  renderProvenance();
  renderGallery();
  if (lastInference) {
    renderInferenceResults(lastInference);
    if (lastCompareResults) renderCompareResults(lastCompareResults);
    redrawCanvas();
  } else {
    elBatchAccPill.textContent = t().batchReady;
    elBatchSummary.textContent = t().batchEmpty;
  }
}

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

function startScanAnimation(phase: 'inferring' | 'saliency', progress = 0) {
  scanAnim.phase = phase;
  scanAnim.progress = progress;
  scanAnim.gridSize = saliencyGridSize;
  if (prefersReducedMotion()) {
    scanAnim.active = false;
    return;
  }
  if (!scanAnim.active) {
    scanAnim.active = true;
    scanStartMs = performance.now();
    const tick = (now: number) => {
      if (!scanAnim.active) return;
      scanAnim.timeSec = (now - scanStartMs) / 1000;
      redrawCanvas();
      scanRafId = requestAnimationFrame(tick);
    };
    scanRafId = requestAnimationFrame(tick);
  }
}

function stopScanAnimation() {
  if (scanRafId) {
    cancelAnimationFrame(scanRafId);
    scanRafId = 0;
  }
  if (scanAnim.active) {
    scanAnim.active = false;
    redrawCanvas();
  }
}

function redrawCanvas() {
  const s = t();
  const mod = getModality(activeModalityId);
  const explainedIdx =
    selectedSaliencyClass !== null && lastInference
      ? selectedSaliencyClass
      : lastInference
        ? lastInference.topClass
        : null;
  const detectedLabel =
    explainedIdx !== null ? getClassPrimary(mod, explainedIdx) : '';
  const confPct =
    explainedIdx !== null && lastInference
      ? `${((lastInference.probs[explainedIdx] ?? lastInference.topProb) * 100).toFixed(1)}%`
      : '';
  const rois: RoiBox[] = lastSaliency ? lastSaliency.rois : [];

  renderDiagnosticCanvas(
    elCanvas,
    currentImage,
    lastSaliency ? lastSaliency.grid : null,
    lastSaliency ? lastSaliency.gridSize : saliencyGridSize,
    rois,
    {
      showHeatmap,
      showContours,
      showBoxes,
      opacity: heatmapOpacity,
      colormap,
      detectedLabel,
      confidencePct: confPct,
      splitRatio: splitCompareEnabled ? splitRatio : null,
      splitLeftLabel: s.splitLeft,
      splitRightLabel: s.splitRight,
      hoverPoint,
      scanAnim: scanAnim.active ? scanAnim : null,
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
  const s = t();
  elModalitySelect.replaceChildren();
  const grpOffline = document.createElement('optgroup');
  grpOffline.label = s.optgroupOffline;
  const grpCloud = document.createElement('optgroup');
  grpCloud.label = s.optgroupCloud;

  for (const mod of MODALITIES) {
    const opt = document.createElement('option');
    opt.value = mod.id;
    const badge = mod.sotaBeat ? 'SOTA' : mod.bundledOffline ? 'Offline' : 'HF';
    const shortArea = getOrganSystem(mod).split(' · ')[0];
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
  elBtnAllModalities.textContent = showAllModalities
    ? t().onlyOfflineModalities
    : t().moreModalities;
  elModalityPills.classList.toggle('expanded', showAllModalities);
  elModalityPills.parentElement?.classList.toggle('expanded', showAllModalities);
  elModalitySelect.value = activeModalityId;
}

function renderProvenance() {
  const s = t();
  const mod = getModality(activeModalityId);
  const fam = MODEL_FAMILIES[activeFamilyId];
  elModelMetaPill.textContent = `${fam.paramsLabel} · ${fam.compressionLabel} ${s.vsMedvit} · ${fam.otaSizeLabel}`;
  elModalityTitle.textContent = mod.name;
  elModalitySub.textContent = `${getOrganSystem(mod)} · ${mod.imagingType}`;
  elKpiSizeTag.textContent = fam.paramsLabel.replace(' params', '');

  const items: [string, string][] = [
    ['Zenith v5 (297K) Test AUC', mod.paperAucV5],
    ['Zenith v5.5 (1.23M) Test AUC', mod.paperAucV55],
    ['MedViTV2-L (162.9M) Ref', mod.medvitSota],
    [s.provCompression, `${fam.compressionLabel} (${fam.paramsLabel})`],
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

  const s = t();
  if (!modManifest || modManifest.samples.length === 0) {
    elGalleryCount.textContent = s.galleryNoSamplesPill;
    elGalleryCaption.textContent = s.galleryNoSamplesCaption;
    elBtnRunBatch.disabled = true;
    elBatchBtnTitle.textContent = s.batchNeedsImageTitle;
    elBatchBtnDesc.textContent = s.batchNeedsImageDesc;
    return;
  }

  elBtnRunBatch.disabled = false;
  elBatchBtnTitle.textContent = `${s.batchTitlePrefix}${modManifest.samples.length}${s.batchTitleSuffix}`;
  elBatchBtnDesc.textContent = s.batchDesc;
  elGalleryCount.textContent = s.galleryCountPill(
    modManifest.samples.length,
    modManifest.totalTestSetSize.toLocaleString()
  );
  elGalleryCaption.textContent = s.galleryCaption(mod.name);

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
    lblEl.textContent = getClassPrimary(mod, sample.trueClass);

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
  const s = t();
  const mod = getModality(activeModalityId);
  const topPrimary = getClassPrimary(mod, res.topClass);
  const topSecondary = getClassSecondary(mod, res.topClass);

  elPredEs.textContent = topPrimary;
  elPredEn.textContent = `${topSecondary} · ${mod.name}`;
  elKpiConf.textContent = `${(res.topProb * 100).toFixed(1)}%`;
  updateGauge(res.topProb);
  elKpiEntropy.textContent = res.entropy.toFixed(3);
  elLatencyPill.textContent = `${res.latencyMs.toFixed(1)} ms`;
  const backendLabel = res.backend === 'webgpu' ? 'ONNX · WebGPU' : 'ONNX · WASM SIMD';
  elBackendBadge.textContent = backendLabel;
  elMenuBackendBadge.textContent = backendLabel;
  const mb = (res.modelBytes / 1024 / 1024).toFixed(1);
  elSourcePill.textContent =
    res.modelSource === 'local-bundle'
      ? s.sourceBundle(mb)
      : res.modelSource === 'cache-api'
        ? s.sourceCache(mb)
        : s.sourceHf(mb);
  elProbModeTag.textContent = mod.isMultilabel ? s.probSigmoid : s.probSoftmax;

  if (activeSample) {
    elGtMatchBadge.hidden = false;
    const isHit = res.topClass === activeSample.trueClass;
    elGtMatchBadge.className = `match-badge ${isHit ? 'hit' : 'miss'}`;
    const trueLabel = getClassPrimary(mod, activeSample.trueClass);
    elGtMatchBadge.textContent = isHit ? s.matchOfficial(trueLabel) : s.realOfficial(trueLabel);
  } else {
    elGtMatchBadge.hidden = true;
  }

  // Multi-label thoracic findings (> 50%) for ChestMNIST
  if (mod.isMultilabel) {
    elMultilabelFindings.hidden = false;
    elMultilabelFindings.replaceChildren();
    const positives = res.probs
      .map((prob, idx) => ({ prob, idx }))
      .filter((x) => x.prob >= 0.5)
      .sort((a, b) => b.prob - a.prob);
    if (positives.length === 0) {
      const nonePill = document.createElement('span');
      nonePill.className = 'ml-pill neutral';
      nonePill.textContent = s.multilabelNone;
      elMultilabelFindings.appendChild(nonePill);
    } else {
      const lead = document.createElement('span');
      lead.className = 'ml-lead';
      lead.textContent = s.multilabelHeader(positives.length);
      elMultilabelFindings.appendChild(lead);
      for (const item of positives.slice(0, 6)) {
        const pill = document.createElement('span');
        pill.className = 'ml-pill';
        pill.textContent = `${getClassPrimary(mod, item.idx)} ${(item.prob * 100).toFixed(0)}%`;
        elMultilabelFindings.appendChild(pill);
      }
    }
  } else {
    elMultilabelFindings.hidden = true;
  }

  const activeSalIdx = selectedSaliencyClass ?? res.topClass;
  elBtnResetSalClass.hidden = selectedSaliencyClass === null || selectedSaliencyClass === res.topClass;

  const indexed = res.probs.map((prob, idx) => ({ prob, idx }));
  indexed.sort((a, b) => b.prob - a.prob);
  const displayed = indexed.slice(0, Math.min(indexed.length, 8));

  elProbBars.replaceChildren();
  for (const item of displayed) {
    const isExplained = item.idx === activeSalIdx;
    const row = document.createElement('button');
    row.type = 'button';
    row.className = `prob-row prob-row-btn${isExplained ? ' sal-target' : ''}`;
    row.title = s.probHint;

    const head = document.createElement('div');
    head.className = 'prob-row-head';

    const name = document.createElement('span');
    name.className = 'prob-name';
    name.textContent = getClassPrimary(mod, item.idx);

    if (activeSample && activeSample.trueClass === item.idx) {
      const gt = document.createElement('span');
      gt.className = 'gt-pill';
      gt.textContent = s.gtPill;
      name.appendChild(gt);
    }
    if (isExplained) {
      const salBadge = document.createElement('span');
      salBadge.className = 'sal-badge';
      salBadge.textContent = 'ROI';
      name.appendChild(salBadge);
    }

    const pct = document.createElement('span');
    pct.className = 'prob-pct';
    pct.textContent = `${(item.prob * 100).toFixed(1)}%`;

    head.append(name, pct);

    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    const isHighlight = mod.isMultilabel ? item.prob >= 0.5 : item.idx === res.topClass;
    fill.className = `bar-fill${isHighlight ? ' top' : ''}`;
    fill.style.inlineSize = `${Math.max(1.5, item.prob * 100)}%`;
    track.appendChild(fill);

    row.append(head, track);
    row.addEventListener('click', () => {
      if (batchRunning || compareRunning || !lastInference) return;
      requestDifferentialSaliency(item.idx);
    });
    elProbBars.appendChild(row);
  }
}

function requestDifferentialSaliency(targetClass: number) {
  if (!lastInference) return;
  const mod = getModality(activeModalityId);
  selectedSaliencyClass = targetClass === lastInference.topClass ? null : targetClass;
  renderInferenceResults(lastInference);
  lastSaliency = null;
  elKpiRoiMs.textContent = t().computing;
  const reqId = ++requestCounter;
  activeRequestId = reqId;
  startScanAnimation('saliency', 0.05);
  worker.postMessage({
    type: 'saliency-class',
    requestId: reqId,
    targetClass,
    saliencyGridSize,
    isMultilabel: mod.isMultilabel,
  });
}

function renderCompareResults(items: ModelCompareItem[]) {
  const s = t();
  const mod = getModality(activeModalityId);
  elCompareCard.hidden = false;
  elCompareGrid.replaceChildren();

  const okItems = items.filter((i) => !i.error);
  const counts = new Map<number, number>();
  for (const it of okItems) {
    counts.set(it.topClass, (counts.get(it.topClass) ?? 0) + 1);
  }
  let bestAgree = 0;
  for (const c of counts.values()) if (c > bestAgree) bestAgree = c;
  elCompareConsensus.textContent =
    okItems.length > 0 && bestAgree === okItems.length
      ? s.compareConsensusAll(okItems.length)
      : s.compareConsensusPart(bestAgree, okItems.length);

  for (const item of items) {
    const fam = MODEL_FAMILIES[item.familyId as ModelFamilyId];
    const row = document.createElement('div');
    row.className = `compare-item${item.familyId === activeFamilyId ? ' active-fam' : ''}`;

    const left = document.createElement('div');
    const title = document.createElement('div');
    title.className = 'compare-model';
    title.textContent = fam ? fam.shortName : item.familyId;
    const pred = document.createElement('div');
    pred.className = 'compare-pred';
    pred.textContent = item.error
      ? item.error
      : getClassPrimary(mod, item.topClass);
    const meta = document.createElement('div');
    meta.className = 'compare-meta';
    meta.textContent = item.error
      ? '—'
      : `${fam ? fam.paramsLabel + ' · ' + fam.compressionLabel : ''} · H=${item.entropy.toFixed(3)}`;
    left.append(title, pred, meta);

    const right = document.createElement('div');
    const conf = document.createElement('div');
    conf.className = 'compare-conf';
    conf.textContent = item.error ? 'ERR' : `${(item.topProb * 100).toFixed(1)}%`;
    const lat = document.createElement('div');
    lat.className = 'compare-lat';
    lat.textContent = item.error ? '—' : `${item.latencyMs.toFixed(1)} ms`;
    right.append(conf, lat);

    row.append(left, right);
    elCompareGrid.appendChild(row);
  }
}

async function runCompareAllModels() {
  if (!currentImage || batchRunning || compareRunning) return;
  compareRunning = true;
  elBtnCompareModels.disabled = true;
  elCompareCard.hidden = false;
  elCompareConsensus.textContent = t().compareRunning;
  elCompareGrid.replaceChildren();

  try {
    const mod = getModality(activeModalityId);
    const rgba = extractRgba224(currentImage);
    const familyIds: ModelFamilyId[] = ['zenith_v5_297k', 'zenith_v55_1m2_dr', 'convnext_mf_251k'];
    const models = familyIds.map((familyId) => {
      const { localUrl, remoteUrl } = resolveModelUrls(familyId, activeModalityId, APP_BASE_URL);
      return { familyId, modelKey: `${familyId}:${activeModalityId}`, localUrl, remoteUrl };
    });
    const restore = resolveModelUrls(activeFamilyId, activeModalityId, APP_BASE_URL);
    const reqId = ++requestCounter;
    const resp = await new Promise<CompareResponse>((resolve, reject) => {
      pendingCompareResolvers.set(reqId, { resolve, reject });
      worker.postMessage(
        {
          type: 'compare-models',
          requestId: reqId,
          rgba: rgba.buffer,
          isMultilabel: mod.isMultilabel,
          models,
          restoreModelKey: `${activeFamilyId}:${activeModalityId}`,
          restoreLocalUrl: restore.localUrl,
          restoreRemoteUrl: restore.remoteUrl,
        },
        [rgba.buffer]
      );
    });
    lastCompareResults = resp.results;
    renderCompareResults(resp.results);
    elCompareCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  } finally {
    compareRunning = false;
    elBtnCompareModels.disabled = false;
    setProgress(false);
  }
}

async function handleExportPng() {
  if (!currentImage || !lastInference) return;
  const mod = getModality(activeModalityId);
  const fam = MODEL_FAMILIES[activeFamilyId];
  const prevHover = hoverPoint;
  const prevSplit = splitCompareEnabled;
  hoverPoint = null;
  splitCompareEnabled = false;
  redrawCanvas();

  try {
    const indexed = lastInference.probs
      .map((prob, idx) => ({ prob, idx }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, 3);
    const blob = await exportClinicalReportPng(elCanvas, {
      modalityName: mod.name,
      organSystem: getOrganSystem(mod),
      modelName: fam.shortName,
      modelParams: fam.compressionLabel,
      latencyMs: lastInference.latencyMs,
      saliencyMs: lastSaliency ? lastSaliency.saliencyMs : null,
      detectedPrimary: getClassPrimary(mod, lastInference.topClass),
      detectedSecondary: getClassSecondary(mod, lastInference.topClass),
      confidencePct: `${(lastInference.topProb * 100).toFixed(1)}%`,
      entropy: lastInference.entropy.toFixed(3),
      sampleTag: currentImageTag,
      gtBadge: elGtMatchBadge.hidden ? null : elGtMatchBadge.textContent,
      topProbs: indexed.map((item) => ({
        label: getClassPrimary(mod, item.idx),
        pct: `${(item.prob * 100).toFixed(1)}%`,
        prob: item.prob,
        isTop: item.idx === lastInference!.topClass,
      })),
      lang: activeLang,
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `zenith-medfound-${activeModalityId}.png`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);

    const lbl = document.getElementById('lbl-export-title');
    if (lbl) {
      lbl.textContent = t().exportDone;
      setTimeout(() => {
        lbl.textContent = t().exportBtnTitle;
      }, 1800);
    }
  } finally {
    hoverPoint = prevHover;
    splitCompareEnabled = prevSplit;
    redrawCanvas();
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
  selectedSaliencyClass = null;
  lastCompareResults = null;
  elCompareCard.hidden = true;
  const s = t();
  elPredEs.textContent = s.loadingSample;
  elPredEn.textContent = `${mod.name} · ONNX WASM`;
  elGtMatchBadge.hidden = true;
  elKpiRoiMs.textContent = s.computing;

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
  const s = t();
  elHudSampleTag.textContent = `${s.localTagPrefix} · ${currentImageTag}`;
  lastInference = null;
  lastSaliency = null;
  selectedSaliencyClass = null;
  lastCompareResults = null;
  elCompareCard.hidden = true;
  elPredEs.textContent = s.loadingSample;
  elPredEn.textContent = `${mod.name} · ${s.privacyBadge}`;
  elGtMatchBadge.hidden = true;
  elKpiRoiMs.textContent = s.computing;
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

  const s = t();
  batchRunning = true;
  elBtnRunBatch.disabled = true;
  elBatchRows.replaceChildren();
  elBatchAccPill.textContent = s.batchRunning;
  elBatchSummary.textContent = s.workerAuditProgress(0, modManifest.samples.length);

  const results: BatchItemResult[] = [];
  let hits = 0;
  let latencySum = 0;

  try {
    for (let i = 0; i < modManifest.samples.length; i++) {
      const sample = modManifest.samples[i];
      setProgress(
        true,
        t().workerAuditProgress(i + 1, modManifest.samples.length),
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
      const predLbl = getClassPrimary(mod, res.topClass);
      const trueLbl = getClassPrimary(mod, sample.trueClass);
      info.textContent = match
        ? `#${sample.testIndex} · ${predLbl}`
        : `#${sample.testIndex} · ${predLbl} (${t().gtPill}: ${trueLbl})`;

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
    elBatchSummary.innerHTML = t().batchSummaryResult(
      MODEL_FAMILIES[activeFamilyId].shortName,
      hits,
      results.length,
      acc.toFixed(1),
      meanMs.toFixed(1),
      fps.toFixed(1)
    );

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
  const s = t();
  elBatchRows.replaceChildren();
  elBatchAccPill.textContent = s.batchReady;
  elBatchSummary.textContent = s.batchEmpty;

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
    elPredEs.textContent = s.waitingImage;
    elPredEn.textContent = s.uploadPrompt(getModality(id).name);
    elGtMatchBadge.hidden = true;
    elProbBars.replaceChildren();
    redrawCanvas();
  }
}

// Worker Message Handler
worker.addEventListener('message', (event: MessageEvent) => {
  const data = event.data;
  if (data.type === 'status') {
    const s = t();
    if (data.phase === 'ready' || data.phase === 'error') {
      setProgress(false);
      stopScanAnimation();
    } else if (data.phase === 'downloading') {
      setProgress(true, s.workerDownloading, data.progress ?? 0.2);
    } else if (data.phase === 'loading-local') {
      setProgress(true, s.workerLoadingLocal, data.progress ?? 0.4);
    } else if (data.phase === 'initializing') {
      setProgress(true, s.workerCompiling, data.progress ?? 0.85);
    } else if (data.phase === 'inferring') {
      setProgress(true, s.workerInferring, 0.65);
      if (!batchRunning) startScanAnimation('inferring', 0.5);
    } else if (data.phase === 'saliency') {
      setProgress(true, s.workerSaliency(saliencyGridSize), data.progress ?? 0.3);
      if (!batchRunning) startScanAnimation('saliency', data.progress ?? 0.3);
    } else if (data.phase === 'comparing') {
      setProgress(true, s.workerComparing, data.progress ?? 0.4);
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
      stopScanAnimation();
      redrawCanvas();
    }
    return;
  }

  if (data.type === 'compare-result') {
    const cmp = data as CompareResponse;
    const resolver = pendingCompareResolvers.get(cmp.requestId);
    if (resolver) {
      pendingCompareResolvers.delete(cmp.requestId);
      resolver.resolve(cmp);
    }
    return;
  }

  if (data.type === 'error') {
    const resolver = pendingInferResolvers.get(data.requestId);
    if (resolver) {
      pendingInferResolvers.delete(data.requestId);
      resolver.reject(new Error(data.message));
    }
    elPredEs.textContent = t().workerErrorTitle;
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
  elCacheSummary.textContent = t().cacheReading;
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
  const s = t();
  elCacheSummary.textContent = s.cacheSummary(
    stats.activeBackend.toUpperCase(),
    stats.hasWebGpu,
    stats.count,
    (stats.totalBytes / 1024 / 1024).toFixed(2)
  );

  elCacheList.replaceChildren();
  if (stats.entries.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'cache-item';
    empty.textContent = s.cacheEmpty;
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

function getActiveColorScheme(): 'dark' | 'light' {
  const osDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  const stored =
    elColorSchemeMeta.content === 'dark' || elColorSchemeMeta.content === 'light'
      ? elColorSchemeMeta.content
      : null;
  return stored ?? (osDark ? 'dark' : 'light');
}

function updateMenuThemeLabel() {
  const el = document.getElementById('lbl-menu-theme-sub');
  if (!el) return;
  const s = t();
  el.textContent = getActiveColorScheme() === 'dark' ? s.menuThemeDark : s.menuThemeLight;
}

// Two-state color-scheme toggle synchronized with <meta name="color-scheme"> (Modern Web Guidance)
function toggleColorScheme() {
  const osDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  const osScheme = osDark ? 'dark' : 'light';
  const currentRendered = getActiveColorScheme();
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
  updateMenuThemeLabel();
}

function setRoiPrecision(grid: 3 | 5) {
  if (saliencyGridSize === grid) return;
  saliencyGridSize = grid;
  elBtnRoiFast.classList.toggle('active', grid === 3);
  elBtnRoiPrecise.classList.toggle('active', grid === 5);
  if (currentImage && !batchRunning) {
    lastSaliency = null;
    elKpiRoiMs.textContent = t().computing;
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
      selectedSaliencyClass = null;
      elKpiRoiMs.textContent = t().computing;
      void dispatchInference(currentImage, true);
    }
  });

  elChkHeatmap.addEventListener('change', () => {
    showHeatmap = elChkHeatmap.checked;
    redrawCanvas();
  });

  elChkContours.addEventListener('change', () => {
    showContours = elChkContours.checked;
    redrawCanvas();
  });

  elChkBoxes.addEventListener('change', () => {
    showBoxes = elChkBoxes.checked;
    redrawCanvas();
  });

  elChkSplit.addEventListener('change', () => {
    splitCompareEnabled = elChkSplit.checked;
    elCanvasStage.classList.toggle('split-active', splitCompareEnabled);
    if (splitCompareEnabled) {
      elCanvasStage.setAttribute('tabindex', '0');
    } else {
      elCanvasStage.removeAttribute('tabindex');
    }
    redrawCanvas();
  });

  // Split-compare curtain drag + live hover/touch pixel attribution inspector
  const updatePointerInteraction = (clientX: number, clientY: number, isDragging: boolean) => {
    const rect = elCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const nx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ny = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));

    if (splitCompareEnabled && isDragging) {
      splitRatio = Math.max(0.05, Math.min(0.95, nx));
      hoverPoint = null;
      elHudInspector.hidden = true;
      redrawCanvas();
      return;
    }

    if (lastSaliency && !scanAnim.active) {
      const val = sampleAttentionAt(lastSaliency.grid, lastSaliency.gridSize, nx, ny);
      if (val !== null) {
        hoverPoint = { nx, ny, value: val };
        elHudInspector.hidden = false;
        elHudInspector.textContent = t().inspectorAt(
          Math.round(val * 100),
          nx.toFixed(2),
          ny.toFixed(2)
        );
        redrawCanvas();
      }
    }
  };

  elCanvasStage.addEventListener('pointerdown', (e) => {
    if (!splitCompareEnabled) return;
    splitDragging = true;
    elCanvasStage.setPointerCapture(e.pointerId);
    updatePointerInteraction(e.clientX, e.clientY, true);
  });

  elCanvasStage.addEventListener('pointermove', (e) => {
    updatePointerInteraction(e.clientX, e.clientY, splitDragging);
  });

  elCanvasStage.addEventListener('pointerup', (e) => {
    if (splitDragging) {
      splitDragging = false;
      try {
        elCanvasStage.releasePointerCapture(e.pointerId);
      } catch {
        // Ignore release errors
      }
    }
  });

  elCanvasStage.addEventListener('pointerleave', () => {
    splitDragging = false;
    if (hoverPoint) {
      hoverPoint = null;
      elHudInspector.hidden = true;
      redrawCanvas();
    }
  });

  elCanvasStage.addEventListener('keydown', (e) => {
    if (!splitCompareEnabled) return;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
      e.preventDefault();
      splitRatio = Math.max(0.05, Math.min(0.95, splitRatio + (e.key === 'ArrowRight' ? 0.05 : -0.05)));
      redrawCanvas();
    }
  });

  // Drag & Drop medical image onto canvas stage + Ctrl+V clipboard paste
  elCanvasStage.addEventListener('dragover', (e) => {
    e.preventDefault();
    elCanvasStage.classList.add('drag-over');
    elCanvasDropHint.hidden = false;
  });
  elCanvasStage.addEventListener('dragleave', () => {
    elCanvasStage.classList.remove('drag-over');
    elCanvasDropHint.hidden = true;
  });
  elCanvasStage.addEventListener('drop', (e) => {
    e.preventDefault();
    elCanvasStage.classList.remove('drag-over');
    elCanvasDropHint.hidden = true;
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith('image/')) {
      void runUploadedFile(file);
    }
  });
  window.addEventListener('paste', (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) {
          void runUploadedFile(file);
          break;
        }
      }
    }
  });

  elBtnResetSalClass.addEventListener('click', () => {
    if (!lastInference || batchRunning || compareRunning) return;
    requestDifferentialSaliency(lastInference.topClass);
  });

  elBtnCompareModels.addEventListener('click', () => {
    void runCompareAllModels();
  });

  elBtnExportPng.addEventListener('click', () => {
    void handleExportPng();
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

  elBtnLang.addEventListener('click', () => {
    setLanguage(activeLang === 'es' ? 'en' : 'es', true);
  });

  // Mobile "+" View Grid Menu triggers & tiles
  elBtnMobileMenu.addEventListener('click', () => {
    if (elDlgMobileMenu.open) {
      elDlgMobileMenu.close();
      return;
    }
    updateMenuThemeLabel();
    elMenuBackendBadge.textContent = elBackendBadge.textContent;
    elBtnMobileMenu.setAttribute('aria-expanded', 'true');
    elDlgMobileMenu.showModal();
  });

  elDlgMobileMenu.addEventListener('close', () => {
    elBtnMobileMenu.setAttribute('aria-expanded', 'false');
  });

  document.getElementById('tile-menu-lang')?.addEventListener('click', () => {
    setLanguage(activeLang === 'es' ? 'en' : 'es', true);
  });

  document.getElementById('tile-menu-theme')?.addEventListener('click', () => {
    toggleColorScheme();
  });

  document.getElementById('tile-menu-cache')?.addEventListener('click', () => {
    elDlgMobileMenu.close();
    void openCacheDialog();
  });

  document.getElementById('tile-menu-about')?.addEventListener('click', () => {
    elDlgMobileMenu.close();
    elDlgAbout.showModal();
  });

  document.getElementById('tile-menu-compare')?.addEventListener('click', () => {
    elDlgMobileMenu.close();
    setMobileTab('diagnose');
    void runCompareAllModels();
  });

  document.getElementById('tile-menu-export')?.addEventListener('click', () => {
    elDlgMobileMenu.close();
    void handleExportPng();
  });

  window.addEventListener('storage', (e) => {
    if (e.key === 'color-scheme') {
      elColorSchemeMeta.content =
        e.newValue === 'light' || e.newValue === 'dark' ? e.newValue : 'light dark';
      updateMenuThemeLabel();
    }
    if (e.key === 'zenith-lang' && (e.newValue === 'es' || e.newValue === 'en')) {
      setLanguage(e.newValue, false);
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
    document.getElementById('tile-menu-apk')?.setAttribute('hidden', '');
  }
  applyStaticTranslations();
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
    const hadController = Boolean(navigator.serviceWorker.controller);
    let reloadingForUpdate = false;
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (hadController && !reloadingForUpdate) {
        reloadingForUpdate = true;
        window.location.reload();
      }
    });
    navigator.serviceWorker
      .register('./sw.js', { updateViaCache: 'none' })
      .then((reg) => {
        void reg.update();
        document.addEventListener('visibilitychange', () => {
          if (document.visibilityState === 'visible') {
            void reg.update();
          }
        });
      })
      .catch(() => {});
  }
}

void bootstrap();
