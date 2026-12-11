import concretePhotoUrl from '../assets/images/sample_concrete_crack_1797003255630.jpg';
import plasterPhotoUrl from '../assets/images/sample_plaster_crack_1797003259054.jpg';
import masonryPhotoUrl from '../assets/images/sample_masonry_crack_1797003259995.jpg';
import pavementPhotoUrl from '../assets/images/sample_asphalt_crack_1797003259744.jpg';
import type { SurfacePreset } from './types';

export type SampleId =
  | 'photo-concrete'
  | 'photo-plaster'
  | 'photo-masonry'
  | 'photo-pavement'
  | 'Concrete Linear Crack'
  | 'Branched Network Crack'
  | 'Thin Hairline Plaster Crack'
  | 'Incipient Pre-Crack & Coalescing Tips'
  | 'Shadow & Stain Only (Negative Sample)'
  | 'Asphalt Road Crack + Reference Ruler';

export interface WallSampleItem {
  id: SampleId;
  title: string;
  shortLabel: string;
  kind: 'photo' | 'synthetic';
  preset: SurfacePreset;
  description: string;
  imageUrl?: string;
  recommendedMu?: number;
}

export const WALL_SAMPLES: WallSampleItem[] = [
  {
    id: 'photo-concrete',
    title: 'Cast Concrete Shear Wall',
    shortLabel: 'Concrete Wall',
    kind: 'photo',
    preset: 'Concrete',
    description: 'Poured concrete structural wall with diagonal fracture and branching hairline tips',
    imageUrl: concretePhotoUrl,
  },
  {
    id: 'photo-plaster',
    title: 'Interior Plaster Branching Crack',
    shortLabel: 'Plaster Network',
    kind: 'photo',
    preset: 'Building Wall / Plaster',
    description: 'Matte gypsum plaster wall with forked network crack and surface crazing web',
    imageUrl: plasterPhotoUrl,
  },
  {
    id: 'photo-masonry',
    title: 'Rendered Facade Diagonal Shear',
    shortLabel: 'Rendered Facade',
    kind: 'photo',
    preset: 'Structural (Beam/Column/Bridge)',
    description: 'Weathered exterior render exhibiting primary shear opening and dense micro-fissures',
    imageUrl: masonryPhotoUrl,
  },
  {
    id: 'photo-pavement',
    title: 'Spalling Concrete Slab Fracture',
    shortLabel: 'Spalling Slab',
    kind: 'photo',
    preset: 'Road / Asphalt',
    description: 'Wide structural fracture with lip delamination and coarse aggregate spalling',
    imageUrl: pavementPhotoUrl,
  },
  {
    id: 'Incipient Pre-Crack & Coalescing Tips',
    title: 'Coalescing Tips Benchmark',
    shortLabel: 'Coalescing Tips',
    kind: 'synthetic',
    preset: 'General',
    description: 'Opposing fractures bridged by faint sub-threshold proto-crack precursors',
  },
  {
    id: 'Branched Network Crack',
    title: 'Branched Network Benchmark',
    shortLabel: 'Network Test',
    kind: 'synthetic',
    preset: 'Concrete',
    description: 'Interconnected trunk fracture with two active secondary junctions',
  },
  {
    id: 'Concrete Linear Crack',
    title: 'Uneven Lighting Benchmark',
    shortLabel: 'Linear Test',
    kind: 'synthetic',
    preset: 'Concrete',
    description: 'Primary diagonal fracture under strong left-to-right illumination gradient',
  },
  {
    id: 'Thin Hairline Plaster Crack',
    title: '2 px Hairline Benchmark',
    shortLabel: 'Hairline Test',
    kind: 'synthetic',
    preset: 'Building Wall / Plaster',
    description: 'Fine 2 px plaster shrinkage fissure with low surface contrast',
  },
  {
    id: 'Shadow & Stain Only (Negative Sample)',
    title: 'Shadow & Stain Control',
    shortLabel: 'Negative Control',
    kind: 'synthetic',
    preset: 'General',
    description: 'Soft cast shadow + circular stain to verify false-positive rejection',
  },
  {
    id: 'Asphalt Road Crack + Reference Ruler',
    title: 'Ruler Calibration Benchmark',
    shortLabel: 'Ruler Test',
    kind: 'synthetic',
    preset: 'Road / Asphalt',
    description: 'Asphalt fracture with an embedded 100 mm (200 px) metric reference bar',
    recommendedMu: 0.5,
  },
];

function createRng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianNoise(rng: () => number, mean: number, std: number): number {
  const u1 = Math.max(1e-6, rng());
  const u2 = rng();
  const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z * std;
}

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

function drawPolyline(
  ctx: CanvasRenderingContext2D,
  pts: Array<[number, number]>,
  color: string,
  lineWidth: number
) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length; i++) {
    ctx.lineTo(pts[i][0], pts[i][1]);
  }
  ctx.stroke();
  ctx.restore();
}

export function generateSyntheticImageData(sampleName: SampleId): ImageData {
  const w = 640;
  const h = 480;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not acquire 2D canvas context');

  const rng = createRng(42);
  const imgData = ctx.createImageData(w, h);
  const data = imgData.data;

  if (sampleName === 'Concrete Linear Crack') {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const grad = 0.85 + (0.2 * x) / (w - 1);
        const v = clampByte(gaussianNoise(rng, 185, 7.5) * grad);
        const i = (y * w + x) * 4;
        data[i] = v;
        data[i + 1] = v;
        data[i + 2] = v;
        data[i + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
    drawPolyline(
      ctx,
      [
        [60, 120],
        [180, 155],
        [310, 210],
        [450, 275],
        [580, 340],
      ],
      'rgb(34, 34, 34)',
      6.5
    );
    drawPolyline(
      ctx,
      [
        [420, 110],
        [475, 130],
        [520, 150],
      ],
      'rgb(72, 72, 72)',
      2.2
    );
    return ctx.getImageData(0, 0, w, h);
  }

  if (sampleName === 'Branched Network Crack') {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = clampByte(gaussianNoise(rng, 176, 9));
        const i = (y * w + x) * 4;
        data[i] = v;
        data[i + 1] = v;
        data[i + 2] = v;
        data[i + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
    drawPolyline(
      ctx,
      [
        [70, 240],
        [220, 220],
        [360, 245],
        [560, 230],
      ],
      'rgb(28, 28, 28)',
      6
    );
    drawPolyline(
      ctx,
      [
        [220, 220],
        [280, 120],
        [340, 60],
      ],
      'rgb(38, 38, 38)',
      3.5
    );
    drawPolyline(
      ctx,
      [
        [360, 245],
        [430, 350],
        [510, 420],
      ],
      'rgb(36, 36, 36)',
      4.5
    );
    drawPolyline(
      ctx,
      [
        [560, 230],
        [605, 226],
      ],
      'rgb(138, 138, 138)',
      2
    );
    return ctx.getImageData(0, 0, w, h);
  }

  if (sampleName === 'Thin Hairline Plaster Crack') {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = clampByte(gaussianNoise(rng, 216, 3.8));
        const i = (y * w + x) * 4;
        data[i] = v;
        data[i + 1] = v;
        data[i + 2] = v;
        data[i + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
    drawPolyline(
      ctx,
      [
        [100, 80],
        [190, 140],
        [270, 230],
        [330, 320],
        [420, 410],
      ],
      'rgb(65, 65, 65)',
      2.4
    );
    return ctx.getImageData(0, 0, w, h);
  }

  if (sampleName === 'Incipient Pre-Crack & Coalescing Tips') {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = clampByte(gaussianNoise(rng, 188, 4.8));
        const i = (y * w + x) * 4;
        data[i] = v;
        data[i + 1] = v;
        data[i + 2] = v;
        data[i + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
    drawPolyline(
      ctx,
      [
        [48, 228],
        [150, 232],
        [235, 235],
      ],
      'rgb(32, 32, 32)',
      5.5
    );
    drawPolyline(
      ctx,
      [
        [235, 235],
        [270, 237],
        [305, 239],
      ],
      'rgb(150, 150, 150)',
      2.2
    );
    drawPolyline(
      ctx,
      [
        [312, 240],
        [445, 242],
        [578, 246],
      ],
      'rgb(30, 30, 30)',
      6.2
    );
    drawPolyline(
      ctx,
      [
        [130, 95],
        [220, 115],
        [325, 130],
      ],
      'rgb(154, 154, 154)',
      2.1
    );
    return ctx.getImageData(0, 0, w, h);
  }

  if (sampleName === 'Shadow & Stain Only (Negative Sample)') {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const base = gaussianNoise(rng, 190, 5.5);
        const shadow = 1.0 - 0.35 / (1.0 + Math.exp(-(x + y - 560) / 36.0));
        const dist = Math.hypot(x - 210, y - 180);
        const stain = 34.0 * Math.exp(-(dist * dist) / (2 * 38.0 * 38.0));
        const val = clampByte(base * shadow - stain);
        const i = (y * w + x) * 4;
        const stainWarm = Math.exp(-(dist * dist) / (2 * 38.0 * 38.0)) * 18;
        data[i] = clampByte(val + stainWarm * 0.5);
        data[i + 1] = val;
        data[i + 2] = clampByte(val - stainWarm * 0.6);
        data[i + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);
    return ctx.getImageData(0, 0, w, h);
  }

  // Asphalt Road Crack + Reference Ruler
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = clampByte(gaussianNoise(rng, 126, 10.5));
      const i = (y * w + x) * 4;
      data[i] = v;
      data[i + 1] = v;
      data[i + 2] = v;
      data[i + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
  drawPolyline(
    ctx,
    [
      [90, 360],
      [210, 290],
      [340, 250],
      [490, 160],
    ],
    'rgb(18, 18, 18)',
    7.5
  );
  ctx.fillStyle = 'rgb(232, 212, 58)';
  ctx.fillRect(40, 420, 200, 24);
  ctx.strokeStyle = 'rgb(22, 22, 22)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(40, 432);
  ctx.lineTo(240, 432);
  ctx.stroke();
  ctx.fillStyle = 'rgb(232, 212, 58)';
  ctx.font = '600 13px "IBM Plex Mono", monospace';
  ctx.fillText('100 mm ref (200 px)', 42, 411);
  return ctx.getImageData(0, 0, w, h);
}

/** Generate a tiny thumbnail data URL for synthetic samples */
const synthThumbCache = new Map<string, string>();
export function getSampleThumbnailUrl(sample: WallSampleItem): string {
  if (sample.imageUrl) return sample.imageUrl;
  const cached = synthThumbCache.get(sample.id);
  if (cached) return cached;
  const imgData = generateSyntheticImageData(sample.id);
  const c = document.createElement('canvas');
  c.width = imgData.width;
  c.height = imgData.height;
  c.getContext('2d')?.putImageData(imgData, 0, 0);
  const small = document.createElement('canvas');
  small.width = 160;
  small.height = 120;
  small.getContext('2d')?.drawImage(c, 0, 0, 160, 120);
  const url = small.toDataURL('image/jpeg', 0.8);
  synthThumbCache.set(sample.id, url);
  return url;
}

export async function loadImageUrlToImageData(
  url: string,
  maxSide = 740
): Promise<ImageData> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Could not load sample wall photograph.'));
    el.src = url;
  });
  const scale = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(64, Math.round(img.naturalWidth * scale));
  const h = Math.max(64, Math.round(img.naturalHeight * scale));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable');
  ctx.drawImage(img, 0, 0, w, h);
  return ctx.getImageData(0, 0, w, h);
}

export async function loadSampleImageData(sampleId: SampleId): Promise<ImageData> {
  const meta = WALL_SAMPLES.find((s) => s.id === sampleId);
  if (meta?.kind === 'photo' && meta.imageUrl) {
    return loadImageUrlToImageData(meta.imageUrl);
  }
  return generateSyntheticImageData(sampleId);
}

export function generateTemporalFollowupImageData(baseline: ImageData): ImageData {
  const { width: w, height: h } = baseline;
  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = w;
  srcCanvas.height = h;
  const sctx = srcCanvas.getContext('2d');
  if (!sctx) throw new Error('Could not acquire 2D canvas context');
  sctx.putImageData(baseline, 0, 0);

  drawPolyline(
    sctx,
    [
      [Math.round(w * 0.48), Math.round(h * 0.5)],
      [Math.round(w * 0.62), Math.round(h * 0.53)],
      [Math.round(w * 0.76), Math.round(h * 0.56)],
    ],
    'rgb(28, 28, 28)',
    6.2
  );
  drawPolyline(
    sctx,
    [
      [Math.round(w * 0.35), Math.round(h * 0.45)],
      [Math.round(w * 0.42), Math.round(h * 0.24)],
    ],
    'rgb(36, 36, 36)',
    3.5
  );
  drawPolyline(
    sctx,
    [
      [Math.round(w * 0.76), Math.round(h * 0.56)],
      [Math.round(w * 0.89), Math.round(h * 0.6)],
    ],
    'rgb(138, 138, 138)',
    2.4
  );

  return sctx.getImageData(0, 0, w, h);
}

export async function loadImageFileToImageData(
  file: File,
  maxSide = 820
): Promise<ImageData> {
  const url = URL.createObjectURL(file);
  try {
    return await loadImageUrlToImageData(url, maxSide);
  } finally {
    URL.revokeObjectURL(url);
  }
}
