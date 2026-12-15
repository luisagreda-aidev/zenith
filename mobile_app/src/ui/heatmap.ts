import type { RoiBox } from '../workers/inference.worker';

export type ColormapId = 'clinical' | 'inferno' | 'viridis';

export interface OverlayOptions {
  showHeatmap: boolean;
  showBoxes: boolean;
  opacity: number; // 0..0.85
  colormap: ColormapId;
  detectedLabel: string;
  confidencePct: string;
}

function sampleColormap(t: number, map: ColormapId): [number, number, number] {
  const v = Math.max(0, Math.min(1, t));
  if (map === 'clinical') {
    // Botanical emerald -> luminous lime (#D4FF89) -> warm amber -> clinical coral
    if (v < 0.36) {
      const u = v / 0.36;
      return [Math.round(25 + 62 * u), Math.round(105 + 95 * u), Math.round(90 + 42 * u)];
    }
    if (v < 0.72) {
      const u = (v - 0.36) / 0.36;
      return [Math.round(87 + 125 * u), Math.round(200 + 55 * u), Math.round(132 + 5 * u)];
    }
    const u = (v - 0.72) / 0.28;
    return [Math.round(212 + 37 * u), Math.round(255 - 129 * u), Math.round(137 - 65 * u)];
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
  if (v < 0.5) {
    const u = v * 2;
    return [Math.round(20 + 178 * u), Math.round(11 + 54 * u), Math.round(52 + 24 * u)];
  }
  const u = (v - 0.5) * 2;
  return [Math.round(198 + 54 * u), Math.round(65 + 185 * u), Math.round(76 + 88 * u)];
}

function bilinearSample(grid: number[], size: number, nx: number, ny: number): number {
  const gx = Math.max(0, Math.min(size - 1, nx * (size - 1)));
  const gy = Math.max(0, Math.min(size - 1, ny * (size - 1)));
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = Math.min(size - 1, x0 + 1);
  const y1 = Math.min(size - 1, y0 + 1);
  const dx = gx - x0;
  const dy = gy - y0;

  const v00 = grid[y0 * size + x0];
  const v10 = grid[y0 * size + x1];
  const v01 = grid[y1 * size + x0];
  const v11 = grid[y1 * size + x1];

  const top = v00 * (1 - dx) + v10 * dx;
  const bot = v01 * (1 - dx) + v11 * dx;
  return top * (1 - dy) + bot * dy;
}

/**
 * Render the 224x224 medical scan, smooth occlusion attention heatmap, and precision
 * diagnostic ROI corner-bracket bounding boxes onto a crisp high-DPI canvas.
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

  const size = 448; // 2x crisp internal resolution for retina mobile screens
  if (canvas.width !== size || canvas.height !== size) {
    canvas.width = size;
    canvas.height = size;
  }

  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = '#070b14';
  ctx.fillRect(0, 0, size, size);

  if (!sourceImage) return;

  // 1. Draw medical image (center-cropped square fill)
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(sourceImage, 0, 0, size, size);

  // 2. Smooth bilinear saliency heatmap overlay
  if (options.showHeatmap && saliencyGrid && saliencyGrid.length === gridSize * gridSize) {
    const heatCanvas = document.createElement('canvas');
    heatCanvas.width = 112;
    heatCanvas.height = 112;
    const hctx = heatCanvas.getContext('2d');
    if (hctx) {
      const imgData = hctx.createImageData(112, 112);
      const buf = imgData.data;
      for (let y = 0; y < 112; y++) {
        const ny = (y + 0.5) / 112;
        for (let x = 0; x < 112; x++) {
          const nx = (x + 0.5) / 112;
          const val = bilinearSample(saliencyGrid, gridSize, nx, ny);
          const idx = (y * 112 + x) * 4;
          // Keep low-activation background clean and transparent so clinicians still see anatomy
          if (val < 0.22) {
            buf[idx + 3] = 0;
          } else {
            const norm = (val - 0.22) / 0.78;
            const [r, g, b] = sampleColormap(norm, options.colormap);
            buf[idx] = r;
            buf[idx + 1] = g;
            buf[idx + 2] = b;
            buf[idx + 3] = Math.round(Math.pow(norm, 0.85) * options.opacity * 255);
          }
        }
      }
      hctx.putImageData(imgData, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(heatCanvas, 0, 0, size, size);
      ctx.restore();
    }
  }

  // 3. Precision diagnostic ROI corner-brackets + target reticle + floating label
  if (options.showBoxes && rois.length > 0) {
    rois.forEach((roi, index) => {
      const x = roi.x * size;
      const y = roi.y * size;
      const w = roi.w * size;
      const h = roi.h * size;
      const isPrimary = index === 0;
      const strokeColor = isPrimary ? '#d4ff89' : '#6ee7b7';
      const bracket = Math.min(26, w * 0.28, h * 0.28);

      ctx.save();
      // Subtle translucent botanical glass bounding fill
      ctx.fillStyle = isPrimary ? 'rgba(212, 255, 137, 0.10)' : 'rgba(110, 231, 183, 0.07)';
      ctx.fillRect(x, y, w, h);

      // Dashed perimeter hairline
      ctx.strokeStyle = isPrimary ? 'rgba(212, 255, 137, 0.50)' : 'rgba(110, 231, 183, 0.38)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 5]);
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);

      // Solid high-contrast clinical corner brackets
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = isPrimary ? 3.5 : 2.5;
      ctx.lineCap = 'round';
      ctx.beginPath();
      // Top-left
      ctx.moveTo(x, y + bracket);
      ctx.lineTo(x, y);
      ctx.lineTo(x + bracket, y);
      // Top-right
      ctx.moveTo(x + w - bracket, y);
      ctx.lineTo(x + w, y);
      ctx.lineTo(x + w, y + bracket);
      // Bottom-left
      ctx.moveTo(x, y + h - bracket);
      ctx.lineTo(x, y + h);
      ctx.lineTo(x + bracket, y + h);
      // Bottom-right
      ctx.moveTo(x + w - bracket, y + h);
      ctx.lineTo(x + w, y + h);
      ctx.lineTo(x + w, y + h - bracket);
      ctx.stroke();

      // Peak focus reticle crosshair
      const px = roi.peakX * size;
      const py = roi.peakY * size;
      ctx.strokeStyle = isPrimary ? '#d4ff89' : '#6ee7b7';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, isPrimary ? 10 : 7, 0, Math.PI * 2);
      ctx.moveTo(px - 15, py);
      ctx.lineTo(px - 6, py);
      ctx.moveTo(px + 6, py);
      ctx.lineTo(px + 15, py);
      ctx.moveTo(px, py - 15);
      ctx.lineTo(px, py - 6);
      ctx.moveTo(px, py + 6);
      ctx.lineTo(px, py + 15);
      ctx.stroke();

      // Floating frosted-emerald ROI pill on primary region
      if (isPrimary && options.detectedLabel) {
        const tagText = `ROI · ${options.detectedLabel} (${options.confidencePct})`;
        ctx.font = '600 13px Outfit, system-ui, -apple-system, BlinkMacSystemFont, sans-serif';
        const textW = ctx.measureText(tagText).width;
        const padX = 11;
        const pillH = 26;
        const pillW = Math.min(size - 16, textW + padX * 2);
        const pillX = Math.max(8, Math.min(size - pillW - 8, x));
        const pillY = Math.max(42, y >= 74 ? y - 32 : Math.min(size - pillH - 8, y + h + 8));

        ctx.fillStyle = 'rgba(13, 38, 33, 0.86)';
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 999);
        ctx.fill();
        ctx.strokeStyle = 'rgba(212, 255, 137, 0.65)';
        ctx.lineWidth = 1.25;
        ctx.stroke();

        ctx.fillStyle = '#f4ffe0';
        ctx.textBaseline = 'middle';
        ctx.fillText(tagText, pillX + padX, pillY + pillH / 2, pillW - padX * 2);
      }
      ctx.restore();
    });
  }
}

/** Draw any HTMLImageElement/Canvas to a square 224x224 center-cropped RGBA buffer. */
export function extractRgba224(image: HTMLImageElement): Uint8ClampedArray {
  const off = document.createElement('canvas');
  off.width = 224;
  off.height = 224;
  const ctx = off.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable');

  const sw = image.naturalWidth || image.width;
  const sh = image.naturalHeight || image.height;
  const side = Math.min(sw, sh);
  const sx = Math.floor((sw - side) / 2);
  const sy = Math.floor((sh - side) / 2);

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, sx, sy, side, side, 0, 0, 224, 224);
  return ctx.getImageData(0, 0, 224, 224).data;
}
