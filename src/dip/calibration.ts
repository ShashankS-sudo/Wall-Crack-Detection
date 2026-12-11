import type { CalibrationConfig, CalibrationInfo, Point2D, SurfacePreset, PipelineConfig } from './types';

export const PAPER_DEFAULT_MU_MM_PER_PX = 0.92;

export function createDefaultCalibrationConfig(width = 640, height = 480): CalibrationConfig {
  return {
    mode: 'paper_default',
    manualMu: 0.92,
    rulerP1: { x: Math.min(40, width - 1), y: Math.min(432, height - 1) },
    rulerP2: { x: Math.min(240, width - 1), y: Math.min(432, height - 1) },
    rulerDistanceMm: 100,
    quadPoints: [
      { x: Math.round(width * 0.2), y: Math.round(height * 0.2) },
      { x: Math.round(width * 0.72), y: Math.round(height * 0.2) },
      { x: Math.round(width * 0.76), y: Math.round(height * 0.65) },
      { x: Math.round(width * 0.16), y: Math.round(height * 0.65) },
    ],
    quadWidthMm: 210,
    quadHeightMm: 297,
  };
}

export function getPresetConfig(
  preset: SurfacePreset,
  prev?: Partial<PipelineConfig>
): PipelineConfig {
  const base: PipelineConfig = {
    detectorMethod: prev?.detectorMethod ?? 'blackhat',
    surfacePreset: preset,
    skeletonMethod: prev?.skeletonMethod ?? 'refined',
    normalizeIllumination: prev?.normalizeIllumination ?? true,
    applyClahe: prev?.applyClahe ?? true,
    claheClipLimit: 2.5,
    useChromaticStainVeto: prev?.useChromaticStainVeto ?? true,
    suppressSoftShadows: prev?.suppressSoftShadows ?? true,
    shadowSharpnessRatio: 0.36,
    minCrackContrast: 22,
    minCrackArea: 35,
    filterRoundBlobs: prev?.filterRoundBlobs ?? true,
    maxLinkGap: prev?.maxLinkGap ?? 36,
    showSkeleton: prev?.showSkeleton ?? true,
    showWidthLines: prev?.showWidthLines ?? true,
    showBboxes: prev?.showBboxes ?? true,
  };

  switch (preset) {
    case 'Concrete':
      return { ...base, minCrackContrast: 24, minCrackArea: 42, claheClipLimit: 2.2 };
    case 'Building Wall / Plaster':
      return { ...base, minCrackContrast: 17, minCrackArea: 26, claheClipLimit: 2.8 };
    case 'Road / Asphalt':
      return { ...base, minCrackContrast: 26, minCrackArea: 50, claheClipLimit: 2.0 };
    case 'Structural (Beam/Column/Bridge)':
      return { ...base, minCrackContrast: 22, minCrackArea: 38, claheClipLimit: 2.5 };
    default:
      return base;
  }
}

export function resolveCalibrationInfo(cfg: CalibrationConfig): CalibrationInfo {
  if (cfg.mode === 'uncalibrated') {
    return {
      muMmPerPx: null,
      scale: 1.0,
      isCalibrated: false,
      mode: 'uncalibrated',
      lengthUnit: 'px',
      areaUnit: 'px²',
    };
  }
  if (cfg.mode === 'paper_default') {
    return {
      muMmPerPx: PAPER_DEFAULT_MU_MM_PER_PX,
      scale: PAPER_DEFAULT_MU_MM_PER_PX,
      isCalibrated: true,
      mode: 'paper_default',
      lengthUnit: 'mm',
      areaUnit: 'mm²',
    };
  }
  if (cfg.mode === 'manual_scale') {
    const mu = Math.max(0.001, Number(cfg.manualMu) || 0.92);
    return {
      muMmPerPx: mu,
      scale: mu,
      isCalibrated: true,
      mode: 'manual_scale',
      lengthUnit: 'mm',
      areaUnit: 'mm²',
    };
  }
  if (cfg.mode === 'ruler_points') {
    const dx = cfg.rulerP1.x - cfg.rulerP2.x;
    const dy = cfg.rulerP1.y - cfg.rulerP2.y;
    const distPx = Math.hypot(dx, dy);
    const distMm = Math.max(0.1, Number(cfg.rulerDistanceMm) || 100);
    if (distPx < 1) {
      return {
        muMmPerPx: null,
        scale: 1.0,
        isCalibrated: false,
        mode: 'uncalibrated',
        lengthUnit: 'px',
        areaUnit: 'px²',
      };
    }
    const mu = distMm / distPx;
    return {
      muMmPerPx: mu,
      scale: mu,
      isCalibrated: true,
      mode: 'ruler_points',
      lengthUnit: 'mm',
      areaUnit: 'mm²',
      rulerP1: cfg.rulerP1,
      rulerP2: cfg.rulerP2,
      rulerDistanceMm: distMm,
      rulerDistancePx: distPx,
    };
  }

  // 4-point perspective quad scale estimate
  const [tl, tr, , bl] = cfg.quadPoints;
  const pxW = Math.max(5, Math.hypot(tr.x - tl.x, tr.y - tl.y));
  const pxH = Math.max(5, Math.hypot(bl.x - tl.x, bl.y - tl.y));
  const wMm = Math.max(1, cfg.quadWidthMm || 210);
  const hMm = Math.max(1, cfg.quadHeightMm || 297);
  const mu = 0.5 * (wMm / pxW + hMm / pxH);
  return {
    muMmPerPx: mu,
    scale: mu,
    isCalibrated: true,
    mode: 'perspective_quad',
    lengthUnit: 'mm',
    areaUnit: 'mm²',
  };
}

/** Solve 8x8 linear system Ax = b via Gaussian elimination with partial pivoting */
function solve8x8(A: number[][], b: number[]): number[] | null {
  const n = 8;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-10) return null;
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const div = M[col][col];
    for (let c = col; c <= n; c++) M[col][c] /= div;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= n; c++) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row) => row[n]);
}

function computeHomography(src: Point2D[], dst: Point2D[]): number[] | null {
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const { x, y } = src[i];
    const { x: u, y: v } = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const sol = solve8x8(A, b);
  return sol ? [...sol, 1] : null;
}

/** Apply 4-point fronto-parallel perspective rectification onto a uniform scale canvas */
export function rectifyPerspectiveImageData(
  source: ImageData,
  cfg: CalibrationConfig
): ImageData {
  const { width: sw, height: sh, data: sData } = source;
  const srcQuad = cfg.quadPoints;
  const [tl, tr, , bl] = srcQuad;
  const pxW = Math.max(10, Math.hypot(tr.x - tl.x, tr.y - tl.y));
  const pxH = Math.max(10, Math.hypot(bl.x - tl.x, bl.y - tl.y));
  const wMm = Math.max(1, cfg.quadWidthMm || 210);
  const hMm = Math.max(1, cfg.quadHeightMm || 297);
  const mu = 0.5 * (wMm / pxW + hMm / pxH);

  const dstQuadW = wMm / mu;
  const dstQuadH = hMm / mu;
  const offX = (sw - dstQuadW) * 0.5;
  const offY = (sh - dstQuadH) * 0.5;
  const dstQuad: Point2D[] = [
    { x: offX, y: offY },
    { x: offX + dstQuadW, y: offY },
    { x: offX + dstQuadW, y: offY + dstQuadH },
    { x: offX, y: offY + dstQuadH },
  ];

  // Inverse homography maps destination pixels back into source coordinates
  const Hinv = computeHomography(dstQuad, srcQuad);
  if (!Hinv) return source;

  const out = new ImageData(sw, sh);
  const dData = out.data;

  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      const denom = Hinv[6] * x + Hinv[7] * y + Hinv[8];
      if (Math.abs(denom) < 1e-8) continue;
      const sx = (Hinv[0] * x + Hinv[1] * y + Hinv[2]) / denom;
      const sy = (Hinv[3] * x + Hinv[4] * y + Hinv[5]) / denom;
      const ix = Math.floor(sx);
      const iy = Math.floor(sy);
      const di = (y * sw + x) * 4;
      if (ix >= 0 && ix < sw - 1 && iy >= 0 && iy < sh - 1) {
        const fx = sx - ix;
        const fy = sy - iy;
        const i00 = (iy * sw + ix) * 4;
        const i10 = i00 + 4;
        const i01 = i00 + sw * 4;
        const i11 = i01 + 4;
        for (let c = 0; c < 3; c++) {
          const top = sData[i00 + c] * (1 - fx) + sData[i10 + c] * fx;
          const bot = sData[i01 + c] * (1 - fx) + sData[i11 + c] * fx;
          dData[di + c] = Math.round(top * (1 - fy) + bot * fy);
        }
        dData[di + 3] = 255;
      } else {
        dData[di] = 28;
        dData[di + 1] = 32;
        dData[di + 2] = 38;
        dData[di + 3] = 255;
      }
    }
  }
  return out;
}
