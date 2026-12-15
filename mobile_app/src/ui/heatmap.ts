import type { RoiBox } from '../workers/inference.worker';

export type ColormapId = 'clinical' | 'turbo' | 'inferno' | 'viridis';

export interface ScanAnimState {
  active: boolean;
  phase: 'inferring' | 'saliency';
  progress: number; // 0..1
  gridSize: number;
  timeSec: number;
}

export interface OverlayOptions {
  showHeatmap: boolean;
  showContours: boolean;
  showBoxes: boolean;
  opacity: number; // 0..0.85
  colormap: ColormapId;
  detectedLabel: string;
  confidencePct: string;
  secondaryTag?: string;
  splitRatio: number | null; // null = full overlay, 0..1 = split curtain X
  splitLeftLabel?: string;
  splitRightLabel?: string;
  hoverPoint?: { nx: number; ny: number; value: number } | null;
  scanAnim?: ScanAnimState | null;
}

export interface ReportExportMeta {
  modalityName: string;
  organSystem: string;
  modelName: string;
  modelParams: string;
  latencyMs: number;
  saliencyMs: number | null;
  detectedPrimary: string;
  detectedSecondary: string;
  confidencePct: string;
  entropy: string;
  sampleTag: string;
  gtBadge: string | null;
  topProbs: { label: string; pct: string; prob: number; isTop: boolean }[];
  lang: 'es' | 'en';
}

const INTERNAL_SIZE = 512;
const FIELD_SIZE = 112;

/** Perceptually smooth scientific & botanical clinical colormaps. */
export function sampleColormap(t: number, map: ColormapId): [number, number, number] {
  const v = Math.max(0, Math.min(1, t));
  if (map === 'turbo') {
    // Google Turbo polynomial approximation (high perceptual contrast for radiology/histology)
    const r = Math.max(
      0,
      Math.min(
        1,
        0.13572138 +
          v * (4.6153926 + v * (-42.66032258 + v * (132.13108234 + v * (-152.94239396 + v * 59.28637943))))
      )
    );
    const g = Math.max(
      0,
      Math.min(
        1,
        0.09140261 +
          v * (2.19418839 + v * (4.84296658 + v * (-14.18503333 + v * (4.27729857 + v * 2.82956604))))
      )
    );
    const b = Math.max(
      0,
      Math.min(
        1,
        0.1066733 +
          v * (12.64194608 + v * (-60.58204836 + v * (110.36276771 + v * (-89.90310912 + v * 27.34824973))))
      )
    );
    return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
  }
  if (map === 'clinical') {
    // Botanical deep teal -> emerald -> luminous lime (#D4FF89) -> warm amber -> crisp coral
    if (v < 0.3) {
      const u = v / 0.3;
      return [Math.round(18 + 38 * u), Math.round(92 + 96 * u), Math.round(86 + 58 * u)];
    }
    if (v < 0.64) {
      const u = (v - 0.3) / 0.34;
      return [Math.round(56 + 156 * u), Math.round(188 + 67 * u), Math.round(144 - 7 * u)];
    }
    if (v < 0.85) {
      const u = (v - 0.64) / 0.21;
      return [Math.round(212 + 43 * u), Math.round(255 - 68 * u), Math.round(137 - 65 * u)];
    }
    const u = (v - 0.85) / 0.15;
    return [Math.round(255 - 8 * u), Math.round(187 - 95 * u), Math.round(72 - 12 * u)];
  }
  if (map === 'viridis') {
    if (v < 0.5) {
      const u = v * 2;
      return [Math.round(68 - 35 * u), Math.round(1 + 144 * u), Math.round(84 + 56 * u)];
    }
    const u = (v - 0.5) * 2;
    return [Math.round(33 + 220 * u), Math.round(145 + 86 * u), Math.round(140 - 103 * u)];
  }
  // Inferno
  if (v < 0.35) {
    const u = v / 0.35;
    return [Math.round(16 + 116 * u), Math.round(8 + 24 * u), Math.round(48 + 62 * u)];
  }
  if (v < 0.72) {
    const u = (v - 0.35) / 0.37;
    return [Math.round(132 + 104 * u), Math.round(32 + 78 * u), Math.round(110 - 66 * u)];
  }
  const u = (v - 0.72) / 0.28;
  return [Math.round(236 + 19 * u), Math.round(110 + 138 * u), Math.round(44 + 120 * u)];
}

function cubicWeight(t: number, p0: number, p1: number, p2: number, p3: number): number {
  const a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
  const b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
  const c = -0.5 * p0 + 0.5 * p2;
  const d = p1;
  return ((a * t + b) * t + c) * t + d;
}

function gridAt(grid: number[], size: number, r: number, c: number): number {
  const cr = Math.max(0, Math.min(size - 1, r));
  const cc = Math.max(0, Math.min(size - 1, c));
  return grid[cr * size + cc];
}

/** Catmull-Rom bicubic sampling for silky-smooth anatomical saliency fields (zero blocky diamond artifacts). */
export function bicubicSample(grid: number[], size: number, nx: number, ny: number): number {
  // Map cell centers [0.5/size .. (size-0.5)/size] cleanly to [0 .. size-1]
  const gx = nx * size - 0.5;
  const gy = ny * size - 0.5;
  const ix = Math.floor(gx);
  const iy = Math.floor(gy);
  const tx = gx - ix;
  const ty = gy - iy;

  const rowVals = [0, 0, 0, 0];
  for (let m = -1; m <= 2; m++) {
    const r = iy + m;
    rowVals[m + 1] = cubicWeight(
      tx,
      gridAt(grid, size, r, ix - 1),
      gridAt(grid, size, r, ix),
      gridAt(grid, size, r, ix + 1),
      gridAt(grid, size, r, ix + 2)
    );
  }
  const v = cubicWeight(ty, rowVals[0], rowVals[1], rowVals[2], rowVals[3]);
  return Math.max(0, Math.min(1, v));
}

/** Build a normalized 112x112 smooth bicubic field from coarse occlusion drops. */
function buildSmoothField(grid: number[], gridSize: number): Float32Array {
  const field = new Float32Array(FIELD_SIZE * FIELD_SIZE);
  let maxV = 0;
  for (let y = 0; y < FIELD_SIZE; y++) {
    const ny = (y + 0.5) / FIELD_SIZE;
    const row = y * FIELD_SIZE;
    for (let x = 0; x < FIELD_SIZE; x++) {
      const nx = (x + 0.5) / FIELD_SIZE;
      const v = bicubicSample(grid, gridSize, nx, ny);
      field[row + x] = v;
      if (v > maxV) maxV = v;
    }
  }
  if (maxV > 1e-5) {
    const inv = 1 / maxV;
    for (let i = 0; i < field.length; i++) field[i] *= inv;
  }
  return field;
}

/** Extract tight sub-cell anatomical ROI boxes directly from the continuous smooth field. */
export function extractSmoothRois(field: Float32Array, fallback: RoiBox[]): RoiBox[] {
  const N = FIELD_SIZE;
  const threshold = 0.58;
  const visited = new Uint8Array(N * N);
  const boxes: RoiBox[] = [];

  for (let i = 0; i < N * N; i++) {
    if (visited[i] || field[i] < threshold) continue;
    const stack = [i];
    visited[i] = 1;
    let minX = N;
    let maxX = -1;
    let minY = N;
    let maxY = -1;
    let sumW = 0;
    let sumX = 0;
    let sumY = 0;
    let bestV = 0;
    let count = 0;

    while (stack.length > 0) {
      const idx = stack.pop()!;
      const y = Math.floor(idx / N);
      const x = idx % N;
      const val = field[idx];
      count++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (val > bestV) bestV = val;
      const w = val * val;
      sumW += w;
      sumX += (x + 0.5) * w;
      sumY += (y + 0.5) * w;

      if (x > 0 && !visited[idx - 1] && field[idx - 1] >= threshold) {
        visited[idx - 1] = 1;
        stack.push(idx - 1);
      }
      if (x + 1 < N && !visited[idx + 1] && field[idx + 1] >= threshold) {
        visited[idx + 1] = 1;
        stack.push(idx + 1);
      }
      if (y > 0 && !visited[idx - N] && field[idx - N] >= threshold) {
        visited[idx - N] = 1;
        stack.push(idx - N);
      }
      if (y + 1 < N && !visited[idx + N] && field[idx + N] >= threshold) {
        visited[idx + N] = 1;
        stack.push(idx + N);
      }
    }

    if (count < 10) continue;
    const pad = 0.035;
    const x0 = Math.max(0.03, minX / N - pad);
    const y0 = Math.max(0.03, minY / N - pad);
    const x1 = Math.min(0.97, (maxX + 1) / N + pad);
    const y1 = Math.min(0.97, (maxY + 1) / N + pad);
    const wBox = Math.max(0.16, x1 - x0);
    const hBox = Math.max(0.16, y1 - y0);
    const cx = sumW > 0 ? sumX / sumW / N : (x0 + x1) * 0.5;
    const cy = sumW > 0 ? sumY / sumW / N : (y0 + y1) * 0.5;

    boxes.push({
      x: Math.max(0.03, Math.min(0.97 - wBox, x0)),
      y: Math.max(0.03, Math.min(0.97 - hBox, y0)),
      w: wBox,
      h: hBox,
      peakX: cx,
      peakY: cy,
      score: bestV,
    });
  }

  if (boxes.length === 0) return fallback;
  return boxes.sort((a, b) => b.score - a.score).slice(0, 2);
}

/** Exact 1:1 center-crop source coordinates shared by inference and canvas rendering. */
function getCenterCropRect(source: CanvasImageSource): {
  sx: number;
  sy: number;
  side: number;
} {
  let sw = 224;
  let sh = 224;
  if (source instanceof HTMLImageElement) {
    sw = source.naturalWidth || source.width;
    sh = source.naturalHeight || source.height;
  } else if (source instanceof HTMLCanvasElement) {
    sw = source.width;
    sh = source.height;
  } else if ('width' in source && 'height' in source) {
    sw = Number(source.width) || 224;
    sh = Number(source.height) || 224;
  }
  const side = Math.min(sw, sh);
  return {
    sx: Math.floor((sw - side) / 2),
    sy: Math.floor((sh - side) / 2),
    side,
  };
}

/** Draw subtle marching-squares topographic isocontours over the smooth saliency field. */
function drawIsocontours(
  ctx: CanvasRenderingContext2D,
  field: Float32Array,
  size: number,
  colormap: ColormapId
): void {
  const N = FIELD_SIZE;
  const scale = size / N;
  const levels = [
    { t: 0.48, alpha: 0.42, width: 1.15 },
    { t: 0.72, alpha: 0.68, width: 1.55 },
    { t: 0.88, alpha: 0.9, width: 1.85 },
  ];

  ctx.save();
  ctx.lineCap = 'round';
  for (const lvl of levels) {
    const [r, g, b] = sampleColormap(Math.min(1, lvl.t + 0.08), colormap);
    ctx.strokeStyle =
      lvl.t >= 0.88
        ? `rgba(255, 255, 255, ${lvl.alpha})`
        : `rgba(${Math.min(255, r + 42)}, ${Math.min(255, g + 42)}, ${Math.min(255, b + 42)}, ${lvl.alpha})`;
    ctx.lineWidth = lvl.width;
    ctx.beginPath();

    // Sample every 2 field cells for crisp, ultra-fast topographic contours
    const step = 2;
    for (let y = 0; y < N - step; y += step) {
      const r0 = y * N;
      const r1 = (y + step) * N;
      for (let x = 0; x < N - step; x += step) {
        const a = field[r0 + x];
        const bV = field[r0 + x + step];
        const c = field[r1 + x + step];
        const d = field[r1 + x];

        const pts: [number, number][] = [];
        if ((a < lvl.t) !== (bV < lvl.t)) {
          const f = (lvl.t - a) / (bV - a || 1e-6);
          pts.push([(x + f * step) * scale, y * scale]);
        }
        if ((bV < lvl.t) !== (c < lvl.t)) {
          const f = (lvl.t - bV) / (c - bV || 1e-6);
          pts.push([(x + step) * scale, (y + f * step) * scale]);
        }
        if ((c < lvl.t) !== (d < lvl.t)) {
          const f = (lvl.t - d) / (c - d || 1e-6);
          pts.push([(x + f * step) * scale, (y + step) * scale]);
        }
        if ((d < lvl.t) !== (a < lvl.t)) {
          const f = (lvl.t - a) / (d - a || 1e-6);
          pts.push([x * scale, (y + f * step) * scale]);
        }
        if (pts.length === 2) {
          ctx.moveTo(pts[0][0], pts[0][1]);
          ctx.lineTo(pts[1][0], pts[1][1]);
        }
      }
    }
    ctx.stroke();
  }
  ctx.restore();
}

/** Compact optical intensity colorbar scale along the bottom-right corner. */
function drawColorbarLegend(ctx: CanvasRenderingContext2D, size: number, colormap: ColormapId): void {
  const barW = 112;
  const barH = 8;
  const padX = 12;
  const padY = 12;
  const boxW = barW + 22;
  const boxH = 34;
  const bx = size - boxW - padX;
  const by = size - boxH - padY;

  ctx.save();
  ctx.fillStyle = 'rgba(9, 22, 19, 0.78)';
  ctx.beginPath();
  ctx.roundRect(bx, by, boxW, boxH, 10);
  ctx.fill();
  ctx.strokeStyle = 'rgba(212, 255, 137, 0.28)';
  ctx.lineWidth = 1;
  ctx.stroke();

  const gx = bx + 11;
  const gy = by + 9;
  const grad = ctx.createLinearGradient(gx, 0, gx + barW, 0);
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    const [r, g, b] = sampleColormap(t, colormap);
    grad.addColorStop(t, `rgb(${r},${g},${b})`);
  }
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.roundRect(gx, gy, barW, barH, 4);
  ctx.fill();

  ctx.fillStyle = 'rgba(235, 250, 243, 0.85)';
  ctx.font = '600 9.5px ui-monospace, Consolas, monospace';
  ctx.textBaseline = 'top';
  ctx.textAlign = 'left';
  ctx.fillText('0%', gx, gy + 11);
  ctx.textAlign = 'center';
  ctx.fillText('50%', gx + barW / 2, gy + 11);
  ctx.textAlign = 'right';
  ctx.fillText('100%', gx + barW, gy + 11);
  ctx.restore();
}

/** Live optical scanning laser + active occlusion tile pulse while Worker computes saliency. */
function drawLiveScanOverlay(
  ctx: CanvasRenderingContext2D,
  size: number,
  scan: ScanAnimState
): void {
  ctx.save();
  const g = Math.max(3, scan.gridSize);
  const cell = size / g;

  if (scan.phase === 'saliency') {
    // Subtle precision grid + glowing active cell matching Worker progress
    ctx.strokeStyle = 'rgba(212, 255, 137, 0.22)';
    ctx.lineWidth = 1;
    for (let i = 1; i < g; i++) {
      ctx.beginPath();
      ctx.moveTo(i * cell, 0);
      ctx.lineTo(i * cell, size);
      ctx.moveTo(0, i * cell);
      ctx.lineTo(size, i * cell);
      ctx.stroke();
    }
    const activeIdx = Math.min(g * g - 1, Math.floor(scan.progress * g * g));
    const ar = Math.floor(activeIdx / g);
    const ac = activeIdx % g;
    ctx.fillStyle = 'rgba(212, 255, 137, 0.22)';
    ctx.fillRect(ac * cell, ar * cell, cell, cell);
    ctx.strokeStyle = 'rgba(212, 255, 137, 0.9)';
    ctx.lineWidth = 2;
    ctx.strokeRect(ac * cell + 1, ar * cell + 1, cell - 2, cell - 2);
  }

  // Sweeping emerald optical laser band
  const sweepY = ((scan.timeSec * 0.85) % 1) * (size + 80) - 40;
  const laserGrad = ctx.createLinearGradient(0, sweepY - 56, 0, sweepY + 4);
  laserGrad.addColorStop(0, 'rgba(212, 255, 137, 0)');
  laserGrad.addColorStop(0.68, 'rgba(64, 212, 160, 0.26)');
  laserGrad.addColorStop(0.95, 'rgba(212, 255, 137, 0.92)');
  laserGrad.addColorStop(1, '#ffffff');
  ctx.fillStyle = laserGrad;
  ctx.fillRect(0, sweepY - 56, size, 60);
  ctx.restore();
}

/**
 * Render the 1:1 center-cropped medical scan, silky Catmull-Rom bicubic attention heatmap,
 * topographic isocontours, sub-cell precision ROI brackets, colorbar, and split-curtain comparison.
 */
export function renderDiagnosticCanvas(
  canvas: HTMLCanvasElement,
  sourceImage: CanvasImageSource | null,
  saliencyGrid: number[] | null,
  gridSize: number,
  rois: RoiBox[],
  options: OverlayOptions
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const size = INTERNAL_SIZE;
  if (canvas.width !== size || canvas.height !== size) {
    canvas.width = size;
    canvas.height = size;
  }

  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = '#070f0d';
  ctx.fillRect(0, 0, size, size);

  if (!sourceImage) return;

  // 1. Exact 1:1 center-cropped medical image (matches extractRgba224 pixel-for-pixel!)
  const { sx, sy, side } = getCenterCropRect(sourceImage);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(sourceImage, sx, sy, side, side, 0, 0, size, size);

  const hasValidGrid = Boolean(saliencyGrid && saliencyGrid.length === gridSize * gridSize);
  const field = hasValidGrid ? buildSmoothField(saliencyGrid!, gridSize) : null;
  const displayRois = field ? extractSmoothRois(field, rois) : rois;

  const splitX =
    options.splitRatio !== null
      ? Math.max(0.05, Math.min(0.95, options.splitRatio)) * size
      : 0;

  // Clip AI overlays cleanly to right half when Split-Compare curtain is active
  ctx.save();
  if (options.splitRatio !== null) {
    ctx.beginPath();
    ctx.rect(splitX, 0, size - splitX, size);
    ctx.clip();
  }

  // 2. Smooth bicubic saliency heatmap + optional topographic isocontours
  if (options.showHeatmap && field) {
    const heatCanvas = document.createElement('canvas');
    heatCanvas.width = FIELD_SIZE;
    heatCanvas.height = FIELD_SIZE;
    const hctx = heatCanvas.getContext('2d');
    if (hctx) {
      const imgData = hctx.createImageData(FIELD_SIZE, FIELD_SIZE);
      const buf = imgData.data;
      const floor = 0.16;
      const invRange = 1 / (1 - floor);

      for (let i = 0; i < field.length; i++) {
        const val = field[i];
        const idx = i * 4;
        if (val <= floor) {
          buf[idx + 3] = 0;
        } else {
          const norm = Math.min(1, (val - floor) * invRange);
          const shaped = Math.pow(norm, 0.88);
          const [r, g, b] = sampleColormap(shaped, options.colormap);
          buf[idx] = r;
          buf[idx + 1] = g;
          buf[idx + 2] = b;
          buf[idx + 3] = Math.round(Math.pow(norm, 1.05) * options.opacity * 255);
        }
      }
      hctx.putImageData(imgData, 0, 0);

      // Soft anatomical fusion pass
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(heatCanvas, 0, 0, size, size);

      // Subtle luminous highlight bloom on top 35% hotspot peaks (preserves dark radiological detail!)
      ctx.globalCompositeOperation = 'screen';
      ctx.globalAlpha = Math.min(0.45, options.opacity * 0.52);
      ctx.drawImage(heatCanvas, 0, 0, size, size);
      ctx.restore();
    }

    if (options.showContours) {
      drawIsocontours(ctx, field, size, options.colormap);
    }
  }

  // 3. Sub-cell Precision ROI Corner-Brackets + Optical Reticle + Smart Pill
  if (options.showBoxes && displayRois.length > 0) {
    displayRois.forEach((roi, index) => {
      const x = roi.x * size;
      const y = roi.y * size;
      const w = roi.w * size;
      const h = roi.h * size;
      const isPrimary = index === 0;
      const strokeColor = isPrimary ? '#d4ff89' : '#6ee7b7';
      const bracket = Math.min(28, w * 0.28, h * 0.28);

      ctx.save();
      // Subtle translucent botanical focus fill
      ctx.fillStyle = isPrimary ? 'rgba(212, 255, 137, 0.08)' : 'rgba(110, 231, 183, 0.06)';
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 10);
      ctx.fill();

      // Dashed perimeter hairline
      ctx.strokeStyle = isPrimary ? 'rgba(212, 255, 137, 0.48)' : 'rgba(110, 231, 183, 0.36)';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, 10);
      ctx.stroke();
      ctx.setLineDash([]);

      // High-contrast clinical corner brackets with crisp dark halo for light images
      ctx.shadowColor = 'rgba(4, 14, 11, 0.72)';
      ctx.shadowBlur = 8;
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = isPrimary ? 3.8 : 2.6;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x, y + bracket);
      ctx.lineTo(x, y);
      ctx.lineTo(x + bracket, y);
      ctx.moveTo(x + w - bracket, y);
      ctx.lineTo(x + w, y);
      ctx.lineTo(x + w, y + bracket);
      ctx.moveTo(x, y + h - bracket);
      ctx.lineTo(x, y + h);
      ctx.lineTo(x + bracket, y + h);
      ctx.moveTo(x + w - bracket, y + h);
      ctx.lineTo(x + w, y + h);
      ctx.lineTo(x + w, y + h - bracket);
      ctx.stroke();

      // Precision optical target reticle centered on weighted anatomical peak
      const px = roi.peakX * size;
      const py = roi.peakY * size;
      ctx.lineWidth = isPrimary ? 2.2 : 1.8;
      ctx.beginPath();
      ctx.arc(px, py, isPrimary ? 12 : 8, 0, Math.PI * 2);
      ctx.moveTo(px - 18, py);
      ctx.lineTo(px - 7, py);
      ctx.moveTo(px + 7, py);
      ctx.lineTo(px + 18, py);
      ctx.moveTo(px, py - 18);
      ctx.lineTo(px, py - 7);
      ctx.moveTo(px, py + 7);
      ctx.lineTo(px, py + 18);
      ctx.stroke();

      ctx.fillStyle = strokeColor;
      ctx.beginPath();
      ctx.arc(px, py, isPrimary ? 2.8 : 2.2, 0, Math.PI * 2);
      ctx.fill();

      // Floating frosted-emerald ROI pill on primary focus
      ctx.shadowBlur = 0;
      if (isPrimary && options.detectedLabel) {
        const tagText = `#1 · ${options.detectedLabel} (${options.confidencePct})`;
        ctx.font = '700 13.5px Outfit, system-ui, -apple-system, sans-serif';
        const textW = ctx.measureText(tagText).width;
        const padX = 12;
        const pillH = 28;
        const pillW = Math.min(size - 20, textW + padX * 2);
        const pillX = Math.max(10, Math.min(size - pillW - 10, x));
        const safeTop = 48;
        const safeBot = size - pillH - 54;
        const pillY =
          y >= safeTop + pillH + 6
            ? y - pillH - 6
            : Math.min(safeBot, Math.max(safeTop, y + h + 8));

        ctx.fillStyle = 'rgba(10, 31, 27, 0.88)';
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 999);
        ctx.fill();
        ctx.strokeStyle = 'rgba(212, 255, 137, 0.72)';
        ctx.lineWidth = 1.3;
        ctx.stroke();

        ctx.fillStyle = '#f5ffe3';
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'left';
        ctx.fillText(tagText, pillX + padX, pillY + pillH / 2, pillW - padX * 2);
      } else if (!isPrimary) {
        const subText = `#2 · ${Math.round(roi.score * 100)}%`;
        ctx.font = '700 11.5px ui-monospace, Consolas, monospace';
        const tw = ctx.measureText(subText).width;
        const pw = tw + 16;
        const ph = 22;
        const px2 = Math.max(10, Math.min(size - pw - 10, x));
        const py2 = Math.max(48, Math.min(size - ph - 54, y - ph - 4));
        ctx.fillStyle = 'rgba(10, 31, 27, 0.82)';
        ctx.beginPath();
        ctx.roundRect(px2, py2, pw, ph, 999);
        ctx.fill();
        ctx.strokeStyle = 'rgba(110, 231, 183, 0.58)';
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = '#d1fae5';
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'left';
        ctx.fillText(subText, px2 + 8, py2 + ph / 2);
      }
      ctx.restore();
    });
  }

  // 4. Compact Colorbar Scale Legend (bottom-right)
  if (options.showHeatmap && field) {
    drawColorbarLegend(ctx, size, options.colormap);
  }

  ctx.restore(); // End Split-Compare clip

  // 5. Split-Curtain Optical Divider + Handle + Side Labels
  if (options.splitRatio !== null) {
    ctx.save();
    ctx.shadowColor = 'rgba(0, 0, 0, 0.55)';
    ctx.shadowBlur = 10;
    ctx.strokeStyle = '#d4ff89';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(splitX, 0);
    ctx.lineTo(splitX, size);
    ctx.stroke();

    // Central circular drag grip
    const cy = size * 0.5;
    ctx.fillStyle = 'rgba(10, 34, 29, 0.92)';
    ctx.beginPath();
    ctx.arc(splitX, cy, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#d4ff89';
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.shadowBlur = 0;
    ctx.fillStyle = '#d4ff89';
    ctx.beginPath();
    ctx.moveTo(splitX - 9, cy);
    ctx.lineTo(splitX - 4, cy - 5);
    ctx.lineTo(splitX - 4, cy + 5);
    ctx.closePath();
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(splitX + 9, cy);
    ctx.lineTo(splitX + 4, cy - 5);
    ctx.lineTo(splitX + 4, cy + 5);
    ctx.closePath();
    ctx.fill();

    // Corner side tags ("Original" vs "IA")
    const drawSideChip = (text: string, xPos: number, alignRight: boolean) => {
      ctx.font = '700 11px ui-monospace, Consolas, monospace';
      const wChip = ctx.measureText(text).width + 16;
      const drawX = alignRight ? xPos - wChip : xPos;
      ctx.fillStyle = 'rgba(9, 22, 19, 0.8)';
      ctx.beginPath();
      ctx.roundRect(drawX, size - 36, wChip, 24, 999);
      ctx.fill();
      ctx.strokeStyle = 'rgba(212, 255, 137, 0.38)';
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = '#effbf5';
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'left';
      ctx.fillText(text, drawX + 8, size - 24);
    };
    if (splitX > 90) drawSideChip(options.splitLeftLabel ?? 'ORIGINAL', 12, false);
    if (size - splitX > 190) {
      drawSideChip(options.splitRightLabel ?? 'IA ROI', splitX + 10, false);
    }
    ctx.restore();
  }

  // 6. Live Scanning Optical Laser + Active Occlusion Cell while computing
  if (options.scanAnim?.active) {
    drawLiveScanOverlay(ctx, size, options.scanAnim);
  }

  // 7. Interactive Hover / Touch Saliency Probe Marker
  if (options.hoverPoint && field) {
    const hx = options.hoverPoint.nx * size;
    const hy = options.hoverPoint.ny * size;
    ctx.save();
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(hx, hy, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = '#d4ff89';
    ctx.beginPath();
    ctx.arc(hx, hy, 2.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

/** Sample normalized attribution intensity (0..1) at pointer coordinate (nx, ny). */
export function sampleAttentionAt(
  saliencyGrid: number[] | null,
  gridSize: number,
  nx: number,
  ny: number
): number | null {
  if (!saliencyGrid || saliencyGrid.length !== gridSize * gridSize) return null;
  const field = buildSmoothField(saliencyGrid, gridSize);
  const x = Math.max(0, Math.min(FIELD_SIZE - 1, Math.round(nx * (FIELD_SIZE - 1))));
  const y = Math.max(0, Math.min(FIELD_SIZE - 1, Math.round(ny * (FIELD_SIZE - 1))));
  return field[y * FIELD_SIZE + x];
}

/** Export a clean, high-DPI publication-ready clinical report PNG completely on-device (0 KB cloud). */
export function exportClinicalReportPng(
  diagnosticCanvas: HTMLCanvasElement,
  meta: ReportExportMeta
): Promise<Blob> {
  return new Promise((resolve, reject) => {
    const W = 960;
    const H = 1140;
    const out = document.createElement('canvas');
    out.width = W;
    out.height = H;
    const ctx = out.getContext('2d');
    if (!ctx) return reject(new Error('Canvas context unavailable'));

    // Botanical dark studio card background
    const bg = ctx.createLinearGradient(0, 0, W, H);
    bg.addColorStop(0, '#0a1c18');
    bg.addColorStop(0.55, '#071412');
    bg.addColorStop(1, '#040c0a');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Subtle emerald top accent glow
    const glow = ctx.createRadialGradient(W * 0.5, 0, 20, W * 0.5, 0, 520);
    glow.addColorStop(0, 'rgba(212, 255, 137, 0.14)');
    glow.addColorStop(1, 'rgba(25, 105, 90, 0)');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, W, 320);

    // Header
    ctx.fillStyle = '#d4ff89';
    ctx.font = '700 18px ui-monospace, Consolas, monospace';
    ctx.fillText('ZENITH-MEDFOUND · EDGE CLINICAL REPORT', 48, 56);

    ctx.fillStyle = '#ffffff';
    ctx.font = '800 32px Outfit, system-ui, sans-serif';
    ctx.fillText(`${meta.modalityName} · ${meta.sampleTag}`, 48, 96);

    ctx.fillStyle = '#9ac0b4';
    ctx.font = '500 18px Plus Jakarta Sans, system-ui, sans-serif';
    ctx.fillText(`${meta.organSystem}  |  ${meta.modelName} (${meta.modelParams})`, 48, 126);

    // Zero-cloud badge top-right
    const stamp = meta.lang === 'es' ? '100% LOCAL · 0 KB NUBE' : '100% LOCAL · 0 KB CLOUD';
    ctx.font = '700 15px ui-monospace, Consolas, monospace';
    const sw = ctx.measureText(stamp).width + 28;
    ctx.fillStyle = 'rgba(21, 92, 79, 0.65)';
    ctx.beginPath();
    ctx.roundRect(W - sw - 48, 38, sw, 34, 999);
    ctx.fill();
    ctx.strokeStyle = 'rgba(212, 255, 137, 0.55)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = '#d4ff89';
    ctx.textBaseline = 'middle';
    ctx.fillText(stamp, W - sw - 34, 55);

    // Annotated clinical canvas
    const imgSize = 620;
    const imgX = (W - imgSize) / 2;
    const imgY = 152;
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(imgX, imgY, imgSize, imgSize, 26);
    ctx.clip();
    ctx.drawImage(diagnosticCanvas, imgX, imgY, imgSize, imgSize);
    ctx.restore();
    ctx.strokeStyle = 'rgba(212, 255, 137, 0.35)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.roundRect(imgX, imgY, imgSize, imgSize, 26);
    ctx.stroke();

    // Diagnosis Summary Box
    const cardY = imgY + imgSize + 28;
    ctx.fillStyle = 'rgba(20, 74, 64, 0.42)';
    ctx.beginPath();
    ctx.roundRect(48, cardY, W - 96, 260, 24);
    ctx.fill();
    ctx.strokeStyle = 'rgba(212, 255, 137, 0.3)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = '#d4ff89';
    ctx.font = '700 15px ui-monospace, Consolas, monospace';
    ctx.fillText(
      meta.lang === 'es' ? 'HALLAZGO PRINCIPAL DETECTADO' : 'PRIMARY DETECTED FINDING',
      76,
      cardY + 38
    );

    ctx.fillStyle = '#ffffff';
    ctx.font = '800 38px Outfit, system-ui, sans-serif';
    ctx.fillText(meta.detectedPrimary, 76, cardY + 82, 540);

    ctx.fillStyle = '#b9ddd1';
    ctx.font = '500 18px Plus Jakarta Sans, system-ui, sans-serif';
    ctx.fillText(meta.detectedSecondary, 76, cardY + 110, 540);

    // Confidence & Latency right column
    ctx.textAlign = 'right';
    ctx.fillStyle = '#d4ff89';
    ctx.font = '800 46px Outfit, system-ui, sans-serif';
    ctx.fillText(meta.confidencePct, W - 76, cardY + 82);

    ctx.fillStyle = '#c8e5db';
    ctx.font = '600 16px ui-monospace, Consolas, monospace';
    const roiPart = meta.saliencyMs !== null ? ` · ROI ${meta.saliencyMs.toFixed(0)} ms` : '';
    ctx.fillText(
      `H=${meta.entropy} · ${meta.latencyMs.toFixed(1)} ms${roiPart}`,
      W - 76,
      cardY + 110
    );
    ctx.textAlign = 'left';

    // Top-3 Softmax bars
    const top3 = meta.topProbs.slice(0, 3);
    top3.forEach((p, i) => {
      const ry = cardY + 146 + i * 34;
      ctx.fillStyle = '#eaf7f1';
      ctx.font = '600 16px Plus Jakarta Sans, system-ui, sans-serif';
      ctx.fillText(p.label, 76, ry, 280);
      ctx.fillStyle = '#d4ff89';
      ctx.font = '700 16px ui-monospace, Consolas, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(p.pct, W - 76, ry);
      ctx.textAlign = 'left';

      const bx = 370;
      const bw = W - 76 - 84 - bx;
      ctx.fillStyle = 'rgba(255, 255, 255, 0.12)';
      ctx.beginPath();
      ctx.roundRect(bx, ry - 12, bw, 10, 999);
      ctx.fill();
      ctx.fillStyle = p.isTop ? '#d4ff89' : '#6ee7b7';
      ctx.beginPath();
      ctx.roundRect(bx, ry - 12, Math.max(8, bw * p.prob), 10, 999);
      ctx.fill();
    });

    // Footer disclaimer + DOI
    ctx.fillStyle = '#7ca397';
    ctx.font = '500 14px Plus Jakarta Sans, system-ui, sans-serif';
    const ts = new Date().toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
    const foot =
      meta.lang === 'es'
        ? `Investigación académica (no dispositivo FDA/CE) · DOI 10.5281/zenodo.25131443 · ${ts}`
        : `Academic research only (not FDA/CE cleared) · DOI 10.5281/zenodo.25131443 · ${ts}`;
    ctx.fillText(foot, 48, H - 30);

    out.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error('PNG export failed'));
    }, 'image/png');
  });
}

/** Draw any HTMLImageElement/Canvas to a square 224x224 center-cropped RGBA buffer. */
export function extractRgba224(image: HTMLImageElement): Uint8ClampedArray {
  const off = document.createElement('canvas');
  off.width = 224;
  off.height = 224;
  const ctx = off.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable');

  const { sx, sy, side } = getCenterCropRect(image);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, sx, sy, side, side, 0, 0, 224, 224);
  return ctx.getImageData(0, 0, 224, 224).data;
}
