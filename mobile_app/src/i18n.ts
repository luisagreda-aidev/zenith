export type Lang = 'es' | 'en';

const STORAGE_KEY = 'zenith-lang';

export function detectInitialLang(): Lang {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved === 'es' || saved === 'en') return saved;
  } catch {
    // Ignore storage errors
  }
  const langs: readonly string[] =
    typeof navigator !== 'undefined'
      ? navigator.languages && navigator.languages.length > 0
        ? navigator.languages
        : [navigator.language || 'en']
      : ['en'];
  for (const l of langs) {
    const lower = l.toLowerCase();
    if (lower.startsWith('es')) return 'es';
    if (lower.startsWith('en')) return 'en';
  }
  return 'en';
}

export function persistLang(lang: Lang): void {
  try {
    localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    // Ignore storage errors
  }
}

export const ORGAN_SYSTEM_EN: Record<string, string> = {
  bloodmnist: 'Hematology · Peripheral Blood Smear',
  dermamnist: 'Dermatology · Pigmented Skin Lesions',
  retinamnist: 'Ophthalmology · Retinal Fundus',
  pneumoniamnist: 'Pulmonology · Chest Radiograph',
  breastmnist: 'Senology · Breast Ultrasound',
  organamnist: 'Radiology · Axial Abdominal CT',
  pathmnist: 'Pathology · Colorectal Biopsy',
  octmnist: 'Ophthalmology · Retinal OCT',
  chestmnist: 'Radiology · Multi-Label Chest X-Ray',
  organcmnist: 'Radiology · Coronal Abdominal CT',
  organsmnist: 'Radiology · Sagittal Abdominal CT',
  tissuemnist: 'Nephropathology · Kidney Cortex',
};

export interface UiStrings {
  pageTitle: string;
  privacyBadge: string;
  privacyTitle: string;
  backendInit: string;
  apkBtnAria: string;
  apkBtnTitle: string;
  cacheBtnAria: string;
  themeBtnAria: string;
  aboutBtnAria: string;
  langBtnAria: string;
  specialtyLabel: string;
  modelLabel: string;
  moreModalities: string;
  onlyOfflineModalities: string;
  optgroupOffline: string;
  optgroupCloud: string;
  modelOptionV5: string;
  modelOptionV55: string;
  modelOptionConvnext: string;
  vsMedvit: string;
  heatmapToggle: string;
  contoursToggle: string;
  boxesToggle: string;
  splitToggle: string;
  roiFast: string;
  roiPrecise: string;
  opacityLabel: string;
  paletteLabel: string;
  paletteBotanical: string;
  paletteTurbo: string;
  paletteInferno: string;
  paletteViridis: string;
  splitLeft: string;
  splitRight: string;
  inspectorAt: (pct: number, x: string, y: string) => string;
  dropHint: string;
  captureTitle: string;
  captureDesc: string;
  uploadTitle: string;
  uploadDesc: string;
  compareBtnTitle: string;
  compareBtnDesc: string;
  exportBtnTitle: string;
  exportBtnDesc: string;
  exportDone: string;
  probHint: string;
  resetPrimaryClass: string;
  explainingBadge: (label: string) => string;
  compareCardTitle: string;
  compareCardSub: string;
  compareRunning: string;
  compareConsensusAll: (n: number) => string;
  compareConsensusPart: (k: number, n: number) => string;
  workerComparing: string;
  multilabelHeader: (n: number) => string;
  multilabelNone: string;
  batchTitlePrefix: string;
  batchTitleSuffix: string;
  batchDesc: string;
  batchNeedsImageTitle: string;
  batchNeedsImageDesc: string;
  galleryTitle: string;
  galleryNoSamplesPill: string;
  galleryNoSamplesCaption: string;
  galleryCaption: (name: string) => string;
  galleryCountPill: (n: number, total: string) => string;
  heroEyebrow: string;
  loadingSample: string;
  waitingImage: string;
  uploadPrompt: (name: string) => string;
  confidenceLabel: string;
  entropyLabel: string;
  roiLabel: string;
  localNetLabel: string;
  computing: string;
  probTitle: string;
  probSigmoid: string;
  probSoftmax: string;
  gtPill: string;
  matchOfficial: (label: string) => string;
  realOfficial: (label: string) => string;
  batchCardTitle: string;
  batchCardSub: string;
  batchReady: string;
  batchRunning: string;
  batchEmpty: string;
  batchSummaryResult: (
    modelShort: string,
    hits: number,
    total: number,
    accPct: string,
    meanMs: string,
    fps: string
  ) => string;
  apkCardTitle: string;
  apkCardBadge: string;
  apkCardSub: string;
  apkDlTitle: string;
  apkDlDesc: string;
  provTitle: string;
  provLeanBadge: string;
  provCompression: string;
  provDisclaimerLead: string;
  provDisclaimerMid: string;
  provDisclaimerTail: string;
  githubCode: string;
  navDiagnose: string;
  navTest: string;
  navModels: string;
  aboutTitle: string;
  aboutPrivacyLead: string;
  aboutPrivacyBody: string;
  aboutPrivacyBold: string;
  aboutLeanLead: string;
  aboutLeanBody: string;
  aboutRoiLead: string;
  aboutRoiBody: string;
  aboutDisclaimerLead: string;
  aboutDisclaimerBody: string;
  aboutOk: string;
  cacheTitle: string;
  cacheReading: string;
  cacheClear: string;
  cacheClose: string;
  cacheEmpty: string;
  cacheSummary: (backend: string, hasWebGpu: boolean, count: number, mb: string) => string;
  workerDownloading: string;
  workerLoadingLocal: string;
  workerCompiling: string;
  workerInferring: string;
  workerSaliency: (grid: number) => string;
  workerAuditProgress: (i: number, total: number) => string;
  workerErrorTitle: string;
  sourceBundle: (mb: string) => string;
  sourceCache: (mb: string) => string;
  sourceHf: (mb: string) => string;
  sampleTagOfficial: string;
  localTagPrefix: string;
  menuOpenAria: string;
  menuCloseAria: string;
  menuTitle: string;
  menuLangTitle: string;
  menuLangSub: string;
  menuThemeTitle: string;
  menuThemeLight: string;
  menuThemeDark: string;
  menuCacheTitle: string;
  menuCacheSub: string;
  menuAboutTitle: string;
  menuAboutSub: string;
  menuCompareTitle: string;
  menuCompareSub: string;
  menuExportTitle: string;
  menuExportSub: string;
  menuApkTitle: string;
  menuApkSub: string;
}

export const STRINGS: Record<Lang, UiStrings> = {
  es: {
    pageTitle: 'Zenith-MedFound · Diagnóstico Edge Local',
    privacyBadge: '100% Local · 0 KB Nube',
    privacyTitle: 'Las imágenes nunca salen de tu teléfono o navegador',
    backendInit: 'Iniciando ONNX…',
    apkBtnAria: 'Descargar app nativa Android (.apk)',
    apkBtnTitle: 'Descargar APK Android instalable (100% offline)',
    cacheBtnAria: 'Caché offline y hardware',
    themeBtnAria: 'Alternar tema claro u oscuro',
    aboutBtnAria: 'Certificación Lean 4 y aviso clínico',
    langBtnAria: 'Cambiar idioma (Español / English)',
    specialtyLabel: 'Especialidad',
    modelLabel: 'Modelo ONNX',
    moreModalities: '+ 6 más (12/12)',
    onlyOfflineModalities: 'Solo 6 Offline',
    optgroupOffline: 'Offline · 6 especialidades (instantáneas)',
    optgroupCloud: 'Bajo demanda · 6 adicionales (Hugging Face)',
    modelOptionV5: 'Zenith v5 · 297K (548× · Offline)',
    modelOptionV55: 'Zenith v5.5 · 1.23M (SOTA · HF)',
    modelOptionConvnext: 'ConvNeXt-MF · 251K (648× · HF)',
    vsMedvit: 'vs MedViTV2-L',
    heatmapToggle: 'Mapa de calor',
    contoursToggle: 'Contornos',
    boxesToggle: 'Recuadro ROI',
    splitToggle: 'Comparar',
    roiFast: 'Rápido 3×3',
    roiPrecise: 'Preciso 5×5',
    opacityLabel: 'Opacidad del mapa',
    paletteLabel: 'Paleta',
    paletteBotanical: 'Botánica',
    paletteTurbo: 'Turbo',
    paletteInferno: 'Inferno',
    paletteViridis: 'Viridis',
    splitLeft: 'ORIGINAL',
    splitRight: 'IA ROI',
    inspectorAt: (pct, x, y) => `Atención ${pct}% · (${x}, ${y})`,
    dropHint: 'Suelta la imagen médica aquí para analizar localmente',
    captureTitle: 'Capturar foto',
    captureDesc: 'Usar cámara en vivo',
    uploadTitle: 'Subir imagen',
    uploadDesc: 'PNG/JPG, arrastrar o Ctrl+V',
    compareBtnTitle: 'Comparar 3 modelos',
    compareBtnDesc: 'v5 · v5.5 · ConvNeXt en vivo',
    exportBtnTitle: 'Exportar PNG',
    exportBtnDesc: 'Reporte clínico anotado',
    exportDone: '✓ PNG descargado',
    probHint: 'Toca cualquier clase para explicar su mapa de atención ROI',
    resetPrimaryClass: 'Ver principal',
    explainingBadge: (label) => `ROI: ${label}`,
    compareCardTitle: 'Comparador Local · 3 Arquitecturas',
    compareCardSub: 'Consenso en vivo sobre la imagen activa (100% en tu dispositivo)',
    compareRunning: 'Evaluando 3 modelos…',
    compareConsensusAll: (n) => `✓ Consenso ${n}/${n}`,
    compareConsensusPart: (k, n) => `Mayoría ${k}/${n}`,
    workerComparing: 'Comparando Zenith v5, v5.5 y ConvNeXt-MF…',
    multilabelHeader: (n) => `${n} hallazgos > 50%:`,
    multilabelNone: 'Sin hallazgos > 50% (Normal)',
    batchTitlePrefix: 'Auditar ',
    batchTitleSuffix: ' muestras de test',
    batchDesc: 'Mide precisión real y FPS en tu dispositivo',
    batchNeedsImageTitle: 'Requiere imagen propia',
    batchNeedsImageDesc: 'Sube o captura un estudio para evaluar esta especialidad',
    galleryTitle: 'Muestras Oficiales de Test',
    galleryNoSamplesPill: 'Sin muestras locales',
    galleryNoSamplesCaption:
      'Esta modalidad se descarga bajo demanda desde Hugging Face y se guarda offline. Usa Capturar foto o Subir imagen para diagnosticar.',
    galleryCaption: (name) =>
      `Muestras reales estratificadas del split oficial test de ${name}. Toca cualquiera para diagnosticar y localizar ROI.`,
    galleryCountPill: (n, total) => `${n} / ${total} test`,
    heroEyebrow: 'Hallazgo Detectado · Local',
    loadingSample: 'Cargando muestra…',
    waitingImage: 'Esperando imagen',
    uploadPrompt: (name) => `Sube o captura una imagen para ${name}`,
    confidenceLabel: 'Confianza',
    entropyLabel: 'Incertidumbre (H)',
    roiLabel: 'Localización ROI',
    localNetLabel: 'Red Local',
    computing: 'Calculando…',
    probTitle: 'Distribución de Probabilidades',
    probSigmoid: 'Sigmoid (14 etiquetas)',
    probSoftmax: 'Softmax',
    gtPill: 'Real',
    matchOfficial: (label) => `✓ Coincide Test Oficial (${label})`,
    realOfficial: (label) => `Real Test: ${label}`,
    batchCardTitle: 'Auditoría en Vivo · Test Oficial',
    batchCardSub: 'Inferencia real en este dispositivo (sin servidor)',
    batchReady: 'Listo',
    batchRunning: 'Ejecutando…',
    batchEmpty:
      'Pulsa Auditar muestras de test para evaluar en vivo todas las muestras oficiales de esta modalidad en tu CPU/GPU local y medir precisión real y FPS.',
    batchSummaryResult: (modelShort, hits, total, accPct, meanMs, fps) =>
      `<strong>Resultado local (${modelShort}):</strong> ${hits}/${total} aciertos (<strong>${accPct}%</strong>) · Media <strong>${meanMs} ms/img</strong> (<strong>${fps} FPS</strong>). Toca cualquier fila para inspeccionar su ROI.`,
    apkCardTitle: 'App Móvil Android (.APK)',
    apkCardBadge: '100% Offline',
    apkCardSub:
      'Instala Zenith-MedFound de forma nativa en tu teléfono Android con los 6 modelos ONNX integrados (0% cómputo en servidor, funciona incluso en modo avión).',
    apkDlTitle: 'Descargar Zenith-MedFound v1.1.0 (.apk)',
    apkDlDesc: 'Android 7.0+ · Motor ONNX WASM local · Descarga directa',
    provTitle: 'Benchmarks Publicados & Certificación',
    provLeanBadge: 'Lean 4 · 66 Teoremas',
    provCompression: 'Compresión Activa',
    provDisclaimerLead: 'Uso académico y de investigación:',
    provDisclaimerMid: 'Este visor ejecuta los modelos fundacionales de Fase 1',
    provDisclaimerTail: '100% en tu dispositivo. No es un dispositivo médico certificado (FDA/CE).',
    githubCode: 'GitHub · Código',
    navDiagnose: 'Diagnóstico',
    navTest: 'Test Oficial',
    navModels: 'Modelos',
    aboutTitle: 'Zenith-MedFound · Verificación Formal y Privacidad',
    aboutPrivacyLead: 'Privacidad Absoluta (Zero-Cloud):',
    aboutPrivacyBody:
      'Todas las imágenes médicas, el preprocesado 224×224, la inferencia neuronal ONNX (WebAssembly SIMD) y el mapa de atención por oclusión (ROI) se ejecutan exclusivamente dentro de tu teléfono o navegador.',
    aboutPrivacyBold: 'Ningún píxel abandona tu dispositivo.',
    aboutLeanLead: 'Certificación Lean 4.36.0:',
    aboutLeanBody:
      '66 teoremas verificados (0 sorry, 0 axiomas personalizados): estabilidad Lyapunov, contracción geométrica de Banach, simetría D4, rotores Clifford Cl(2,0) y morfología Tropical 1-Lipschitz.',
    aboutRoiLead: 'Localización ROI real (sin trucos):',
    aboutRoiBody:
      'El mapa de calor y los recuadros se calculan en vivo mediante perturbación por oclusión (3×3 rápido o 5×5 preciso) sobre la red ONNX local, midiendo la caída exacta de probabilidad al ocultar cada región anatómica.',
    aboutDisclaimerLead: 'Descargo clínico obligatorio:',
    aboutDisclaimerBody:
      'Software abierto de investigación (Licencia MIT · Autor: Luis Eduardo Agreda Gonzalez, 1Quant Labs). No aprobado como dispositivo médico clínico.',
    aboutOk: 'Entendido',
    cacheTitle: 'Almacenamiento Offline & Hardware Local',
    cacheReading: 'Leyendo Cache API y capacidades WASM/WebGPU…',
    cacheClear: 'Limpiar caché offline',
    cacheClose: 'Cerrar',
    cacheEmpty: 'Aún no hay modelos extra guardados en Cache API.',
    cacheSummary: (backend, hasWebGpu, count, mb) =>
      `Backend activo: ${backend} | WebGPU: ${hasWebGpu ? 'Disponible' : 'No disponible (WASM SIMD)'} | Modelos cacheados offline: ${count} (${mb} MB)`,
    workerDownloading: 'Descargando ONNX desde Hugging Face (se cachea offline)…',
    workerLoadingLocal: 'Cargando modelo ONNX local…',
    workerCompiling: 'Compilando grafo ONNX en tu dispositivo…',
    workerInferring: 'Ejecutando inferencia neuronal 224×224…',
    workerSaliency: (g) => `Calculando mapa ROI (${g}×${g})…`,
    workerAuditProgress: (i, total) => `Auditando Test Oficial (${i}/${total})…`,
    workerErrorTitle: 'Error de inferencia local',
    sourceBundle: (mb) => `Bundle ${mb} MB`,
    sourceCache: (mb) => `Offline Cache ${mb} MB`,
    sourceHf: (mb) => `HF → Cached ${mb} MB`,
    sampleTagOfficial: 'Test Oficial',
    localTagPrefix: 'Local',
    menuOpenAria: 'Abrir menú clínico',
    menuCloseAria: 'Cerrar menú',
    menuTitle: 'Menú Clínico',
    menuLangTitle: 'Idioma',
    menuLangSub: 'Cambiar a English',
    menuThemeTitle: 'Apariencia',
    menuThemeLight: 'Modo Claro',
    menuThemeDark: 'Modo Oscuro',
    menuCacheTitle: 'Caché Offline',
    menuCacheSub: 'Modelos y hardware',
    menuAboutTitle: 'Verificación',
    menuAboutSub: 'Lean 4 · 66 teoremas',
    menuCompareTitle: 'Comparar 3 IA',
    menuCompareSub: 'v5 · v5.5 · ConvNeXt',
    menuExportTitle: 'Exportar PNG',
    menuExportSub: 'Reporte clínico local',
    menuApkTitle: 'Descargar App Android (.apk)',
    menuApkSub: 'v1.1.0 · 21.7 MB · 100% Offline',
  },
  en: {
    pageTitle: 'Zenith-MedFound · Local Edge Diagnostics',
    privacyBadge: '100% Local · 0 KB Cloud',
    privacyTitle: 'Medical images never leave your phone or browser',
    backendInit: 'Starting ONNX…',
    apkBtnAria: 'Download native Android app (.apk)',
    apkBtnTitle: 'Download installable Android APK (100% offline)',
    cacheBtnAria: 'Offline cache and hardware',
    themeBtnAria: 'Toggle light or dark theme',
    aboutBtnAria: 'Lean 4 verification and clinical notice',
    langBtnAria: 'Switch language (English / Español)',
    specialtyLabel: 'Specialty',
    modelLabel: 'ONNX Model',
    moreModalities: '+ 6 more (12/12)',
    onlyOfflineModalities: 'Only 6 Offline',
    optgroupOffline: 'Offline · 6 specialties (instant)',
    optgroupCloud: 'On demand · 6 additional (Hugging Face)',
    modelOptionV5: 'Zenith v5 · 297K (548× · Offline)',
    modelOptionV55: 'Zenith v5.5 · 1.23M (SOTA · HF)',
    modelOptionConvnext: 'ConvNeXt-MF · 251K (648× · HF)',
    vsMedvit: 'vs MedViTV2-L',
    heatmapToggle: 'Heatmap',
    contoursToggle: 'Contours',
    boxesToggle: 'ROI Box',
    splitToggle: 'Compare',
    roiFast: 'Fast 3×3',
    roiPrecise: 'Precise 5×5',
    opacityLabel: 'Map opacity',
    paletteLabel: 'Palette',
    paletteBotanical: 'Botanical',
    paletteTurbo: 'Turbo',
    paletteInferno: 'Inferno',
    paletteViridis: 'Viridis',
    splitLeft: 'ORIGINAL',
    splitRight: 'AI ROI',
    inspectorAt: (pct, x, y) => `Attention ${pct}% · (${x}, ${y})`,
    dropHint: 'Drop medical image here for 100% local analysis',
    captureTitle: 'Capture photo',
    captureDesc: 'Use live camera',
    uploadTitle: 'Upload image',
    uploadDesc: 'PNG/JPG, drag or Ctrl+V',
    compareBtnTitle: 'Compare 3 models',
    compareBtnDesc: 'v5 · v5.5 · ConvNeXt live',
    exportBtnTitle: 'Export PNG',
    exportBtnDesc: 'Annotated clinical report',
    exportDone: '✓ PNG saved',
    probHint: 'Tap any class to inspect its ROI attention map',
    resetPrimaryClass: 'Show primary',
    explainingBadge: (label) => `ROI: ${label}`,
    compareCardTitle: 'On-Device Comparison · 3 Architectures',
    compareCardSub: 'Live consensus on active study (100% on your device)',
    compareRunning: 'Evaluating 3 models…',
    compareConsensusAll: (n) => `✓ Consensus ${n}/${n}`,
    compareConsensusPart: (k, n) => `Majority ${k}/${n}`,
    workerComparing: 'Comparing Zenith v5, v5.5 & ConvNeXt-MF…',
    multilabelHeader: (n) => `${n} findings > 50%:`,
    multilabelNone: 'No findings > 50% (Normal)',
    batchTitlePrefix: 'Audit ',
    batchTitleSuffix: ' test samples',
    batchDesc: 'Measure real accuracy & FPS on your device',
    batchNeedsImageTitle: 'Upload your own image',
    batchNeedsImageDesc: 'Upload or capture a study to evaluate this specialty',
    galleryTitle: 'Official Held-Out Test Samples',
    galleryNoSamplesPill: 'No local samples',
    galleryNoSamplesCaption:
      'This modality downloads on demand from Hugging Face and caches offline. Use Capture photo or Upload image to run local inference.',
    galleryCaption: (name) =>
      `Stratified real images from the official ${name} test split. Tap any sample for local inference + ROI localization.`,
    galleryCountPill: (n, total) => `${n} / ${total} test`,
    heroEyebrow: 'Detected Finding · On-Device',
    loadingSample: 'Loading sample…',
    waitingImage: 'Waiting for image',
    uploadPrompt: (name) => `Upload or capture an image for ${name}`,
    confidenceLabel: 'Confidence',
    entropyLabel: 'Uncertainty (H)',
    roiLabel: 'ROI Localization',
    localNetLabel: 'Local Net',
    computing: 'Computing…',
    probTitle: 'Probability Distribution',
    probSigmoid: 'Sigmoid (14 labels)',
    probSoftmax: 'Softmax',
    gtPill: 'GT',
    matchOfficial: (label) => `✓ Official Test Match (${label})`,
    realOfficial: (label) => `Ground Truth: ${label}`,
    batchCardTitle: 'Live Audit · Official Test',
    batchCardSub: 'Real on-device inference (zero server compute)',
    batchReady: 'Ready',
    batchRunning: 'Running…',
    batchEmpty:
      'Tap Audit test samples to evaluate all official test samples of this modality live on your local CPU/GPU and measure real accuracy & FPS.',
    batchSummaryResult: (modelShort, hits, total, accPct, meanMs, fps) =>
      `<strong>On-device result (${modelShort}):</strong> ${hits}/${total} correct (<strong>${accPct}%</strong>) · Mean <strong>${meanMs} ms/img</strong> (<strong>${fps} FPS</strong>). Tap any row to inspect its ROI.`,
    apkCardTitle: 'Android Mobile App (.APK)',
    apkCardBadge: '100% Offline',
    apkCardSub:
      'Install Zenith-MedFound natively on your Android phone with all 6 ONNX models bundled inside (0% server compute, works even in Airplane Mode).',
    apkDlTitle: 'Download Zenith-MedFound v1.1.0 (.apk)',
    apkDlDesc: 'Android 7.0+ · Local ONNX WASM engine · Direct download',
    provTitle: 'Published Benchmarks & Certification',
    provLeanBadge: 'Lean 4 · 66 Theorems',
    provCompression: 'Active Compression',
    provDisclaimerLead: 'Academic & research use:',
    provDisclaimerMid: 'This studio runs the Phase 1 foundation models',
    provDisclaimerTail: '100% on your device. Not a cleared medical device (FDA/CE).',
    githubCode: 'GitHub · Code',
    navDiagnose: 'Diagnose',
    navTest: 'Test Set',
    navModels: 'Models',
    aboutTitle: 'Zenith-MedFound · Formal Verification & Privacy',
    aboutPrivacyLead: 'Absolute Privacy (Zero-Cloud):',
    aboutPrivacyBody:
      'Every medical image, 224×224 preprocessing, ONNX neural inference (WebAssembly SIMD), and occlusion ROI saliency map runs exclusively inside your phone or browser.',
    aboutPrivacyBold: 'Not a single pixel leaves your device.',
    aboutLeanLead: 'Lean 4.36.0 Certification:',
    aboutLeanBody:
      '66 machine-checked theorems (0 sorry, 0 custom axioms): Lyapunov stability, Banach geometric contraction, D4 equivariance, Clifford Cl(2,0) rotors, and 1-Lipschitz Tropical morphology.',
    aboutRoiLead: 'Genuine ROI Localization:',
    aboutRoiBody:
      'Heatmaps and bounding boxes are computed live via occlusion sensitivity (fast 3×3 or precise 5×5) on the local ONNX graph by measuring the exact target probability drop per masked region.',
    aboutDisclaimerLead: 'Required clinical disclaimer:',
    aboutDisclaimerBody:
      'Open research software (MIT License · Author: Luis Eduardo Agreda Gonzalez, 1Quant Labs). Not cleared as a clinical diagnostic device.',
    aboutOk: 'Got it',
    cacheTitle: 'Offline Storage & Local Hardware',
    cacheReading: 'Reading Cache API and WASM/WebGPU capabilities…',
    cacheClear: 'Clear offline cache',
    cacheClose: 'Close',
    cacheEmpty: 'No extra models stored in Cache API yet.',
    cacheSummary: (backend, hasWebGpu, count, mb) =>
      `Active backend: ${backend} | WebGPU: ${hasWebGpu ? 'Available' : 'Unavailable (WASM SIMD)'} | Offline cached models: ${count} (${mb} MB)`,
    workerDownloading: 'Downloading ONNX from Hugging Face (cached offline)…',
    workerLoadingLocal: 'Loading bundled local ONNX model…',
    workerCompiling: 'Compiling ONNX graph on your device…',
    workerInferring: 'Running 224×224 neural inference…',
    workerSaliency: (g) => `Computing ROI saliency map (${g}×${g})…`,
    workerAuditProgress: (i, total) => `Auditing Official Test (${i}/${total})…`,
    workerErrorTitle: 'Local inference error',
    sourceBundle: (mb) => `Bundle ${mb} MB`,
    sourceCache: (mb) => `Offline Cache ${mb} MB`,
    sourceHf: (mb) => `HF → Cached ${mb} MB`,
    sampleTagOfficial: 'Official Test',
    localTagPrefix: 'Local',
    menuOpenAria: 'Open clinical menu',
    menuCloseAria: 'Close menu',
    menuTitle: 'Clinical Menu',
    menuLangTitle: 'Language',
    menuLangSub: 'Switch to Español',
    menuThemeTitle: 'Appearance',
    menuThemeLight: 'Light Mode',
    menuThemeDark: 'Dark Mode',
    menuCacheTitle: 'Offline Cache',
    menuCacheSub: 'Models & hardware',
    menuAboutTitle: 'Verification',
    menuAboutSub: 'Lean 4 · 66 theorems',
    menuCompareTitle: 'Compare 3 AI',
    menuCompareSub: 'v5 · v5.5 · ConvNeXt',
    menuExportTitle: 'Export PNG',
    menuExportSub: 'Local clinical report',
    menuApkTitle: 'Download Android App (.apk)',
    menuApkSub: 'v1.1.0 · 21.7 MB · 100% Offline',
  },
};
