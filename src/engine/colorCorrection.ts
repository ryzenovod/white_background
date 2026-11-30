import type {
  CorrectionSettings,
  ExportFormat,
  LabColor,
  RgbColor,
  WallColorSample,
} from '../types/photo';

export const MAX_BATCH_PHOTOS = 500;

export const DEFAULT_SETTINGS: CorrectionSettings = {
  intensity: 84,
  brightness: 16,
  temperature: -6,
  saturation: -10,
  protection: 80,
};

export interface CorrectionPreset {
  id: string;
  label: string;
  settings: CorrectionSettings;
}

export const PRESETS: CorrectionPreset[] = [
  {
    id: 'soft-white',
    label: 'Мягкий белый',
    settings: {
      intensity: 68,
      brightness: 10,
      temperature: 4,
      saturation: -4,
      protection: 84,
    },
  },
  {
    id: 'studio-white',
    label: 'Студийный белый',
    settings: {
      intensity: 84,
      brightness: 16,
      temperature: -6,
      saturation: -10,
      protection: 80,
    },
  },
  {
    id: 'crisp-daylight',
    label: 'Холодный дневной',
    settings: {
      intensity: 95,
      brightness: 22,
      temperature: -18,
      saturation: -18,
      protection: 78,
    },
  },
];

// --- Fast sRGB <-> Linear lookup tables ---
const SRGB_TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

const LINEAR_LUT_SIZE = 4096;
const LINEAR_TO_SRGB = new Uint8ClampedArray(LINEAR_LUT_SIZE + 1);
for (let i = 0; i <= LINEAR_LUT_SIZE; i++) {
  const c = i / LINEAR_LUT_SIZE;
  const s = c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
  LINEAR_TO_SRGB[i] = Math.round(Math.max(0, Math.min(1, s)) * 255);
}

// D65 reference white
const XN = 0.95047;
const YN = 1.0;
const ZN = 1.08883;
const LAB_EPSILON = 216 / 24389; // 0.008856
const LAB_KAPPA = 24389 / 27; // 903.3

function labF(t: number): number {
  return t > LAB_EPSILON ? Math.cbrt(t) : (LAB_KAPPA * t + 16) / 116;
}

function labFInv(t: number): number {
  const t3 = t * t * t;
  return t3 > LAB_EPSILON ? t3 : (116 * t - 16) / LAB_KAPPA;
}

export function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}

export function smoothstep(edge0: number, edge1: number, x: number): number {
  if (edge0 === edge1) return x < edge0 ? 0 : 1;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

export function srgbToLab(r: number, g: number, b: number): LabColor {
  const rl = SRGB_TO_LINEAR[r & 255];
  const gl = SRGB_TO_LINEAR[g & 255];
  const bl = SRGB_TO_LINEAR[b & 255];

  const x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / XN;
  const y = (0.2126729 * rl + 0.7151522 * gl + 0.072175 * bl) / YN;
  const z = (0.0193339 * rl + 0.119192 * gl + 0.9503041 * bl) / ZN;

  const fx = labF(x);
  const fy = labF(y);
  const fz = labF(z);

  return {
    L: 116 * fy - 16,
    a: 500 * (fx - fy),
    b: 200 * (fy - fz),
  };
}

export function labToSrgb(L: number, a: number, b: number): RgbColor {
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;

  const x = XN * labFInv(fx);
  const y = YN * labFInv(fy);
  const z = ZN * labFInv(fz);

  const rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
  const gl = -0.969266 * x + 1.8760108 * y + 0.041556 * z;
  const bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;

  const ri = Math.round(clamp(rl, 0, 1) * LINEAR_LUT_SIZE);
  const gi = Math.round(clamp(gl, 0, 1) * LINEAR_LUT_SIZE);
  const bi = Math.round(clamp(bl, 0, 1) * LINEAR_LUT_SIZE);

  return {
    r: LINEAR_TO_SRGB[ri],
    g: LINEAR_TO_SRGB[gi],
    b: LINEAR_TO_SRGB[bi],
  };
}

export function rgbToHex(r: number, g: number, b: number): string {
  const toHex = (v: number) => clamp(Math.round(v), 0, 255).toString(16).padStart(2, '0');
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`.toUpperCase();
}

export function rgbToYCbCr(r: number, g: number, b: number): { y: number; cb: number; cr: number } {
  const y = 0.299 * r + 0.587 * g + 0.114 * b;
  const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
  const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  return { y, cb, cr };
}

/**
 * Evaluates human skin probability in [0, 1] using both YCbCr and CIE Lab skin loci.
 * Carefully distinguishes pink/peach skin (elevated a*, higher a/b ratio, Cr in [133..175])
 * from warm yellow/beige walls (low a* relative to b*).
 */
export function computeSkinScore(
  r: number,
  g: number,
  b: number,
  L: number,
  a: number,
  bLab: number
): number {
  if (L < 18 || L > 90 || a < 5.5 || bLab < 3) return 0;

  const { cb, cr } = rgbToYCbCr(r, g, b);
  // Soft YCbCr skin window
  const cbScore = smoothstep(74, 86, cb) * (1 - smoothstep(123, 132, cb));
  const crScore = smoothstep(131, 139, cr) * (1 - smoothstep(170, 180, cr));
  const ycbcrSkin = cbScore * crScore;

  // CIE Lab skin locus: skin has noticeably stronger red (+a*) relative to yellow (+b*)
  const ratio = a / Math.max(bLab, 1);
  const aScore = smoothstep(7.2, 13.5, a);
  const bScore = smoothstep(4.5, 11.0, bLab) * (1 - smoothstep(32, 44, bLab));
  const ratioScore = smoothstep(0.36, 0.56, ratio);
  const labSkin = aScore * bScore * ratioScore;

  // Warm lips / blush / rosy cheeks have even stronger a*
  const rosySkin = smoothstep(13.5, 19.5, a) * smoothstep(22, 40, L) * (1 - smoothstep(82, 92, L));

  return clamp(Math.max(ycbcrSkin * smoothstep(6.5, 11.5, a), labSkin, rosySkin), 0, 1);
}

/**
 * Automatically estimates the dominant yellow/beige/cream wall color from border & upper low-gradient regions.
 */
export function estimateWallColor(
  data: Uint8ClampedArray,
  width: number,
  height: number
): WallColorSample {
  const stepX = Math.max(1, Math.floor(width / 96));
  const stepY = Math.max(1, Math.floor(height / 72));

  let sumL = 0;
  let sumA = 0;
  let sumB = 0;
  let sumWeight = 0;

  const candidates: Array<{ L: number; a: number; b: number; w: number }> = [];

  for (let y = stepY; y < height - stepY; y += stepY) {
    const ny = y / height;
    for (let x = stepX; x < width - stepX; x += stepX) {
      const nx = x / width;
      const idx = (y * width + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];

      // Fast local gradient check to skip sharp text, logos, hair, clothes edges
      const idxR = (y * width + Math.min(width - 1, x + stepX)) * 4;
      const idxD = (Math.min(height - 1, y + stepY) * width + x) * 4;
      const grad =
        Math.abs(r - data[idxR]) +
        Math.abs(g - data[idxR + 1]) +
        Math.abs(b - data[idxR + 2]) +
        Math.abs(r - data[idxD]) +
        Math.abs(g - data[idxD + 1]) +
        Math.abs(b - data[idxD + 2]);
      if (grad > 68) continue;

      const lab = srgbToLab(r, g, b);
      // Plausible wall range: mid-to-bright, neutral to warm yellow/beige, excluding vivid colors & dark objects
      if (lab.L < 42 || lab.L > 96) continue;
      if (lab.a < -7 || lab.a > 13.5) continue;
      if (lab.b < 1.5 || lab.b > 48) continue;

      const skin = computeSkinScore(r, g, b, lab.L, lab.a, lab.b);
      if (skin > 0.35) continue;

      // Favor upper portion and left/right borders where walls usually sit behind people
      const isUpper = ny < 0.55 ? 1.5 : ny < 0.78 ? 1.0 : 0.45;
      const isSide = nx < 0.28 || nx > 0.72 ? 1.35 : 0.9;
      const flatness = 1 - grad / 75;
      const warmWallBias = smoothstep(2.5, 10, lab.b) * (1 - smoothstep(9.5, 14, lab.a));
      const weight = isUpper * isSide * flatness * (0.35 + 0.65 * warmWallBias);

      if (weight > 0.05) {
        candidates.push({ L: lab.L, a: lab.a, b: lab.b, w: weight });
        sumL += lab.L * weight;
        sumA += lab.a * weight;
        sumB += lab.b * weight;
        sumWeight += weight;
      }
    }
  }

  if (sumWeight < 0.5 || candidates.length < 8) {
    const fallbackLab: LabColor = { L: 78, a: 3, b: 18 };
    const fallbackRgb = labToSrgb(fallbackLab.L, fallbackLab.a, fallbackLab.b);
    return {
      lab: fallbackLab,
      rgb: fallbackRgb,
      hex: rgbToHex(fallbackRgb.r, fallbackRgb.g, fallbackRgb.b),
      source: 'auto',
    };
  }

  // Initial weighted mean, then one robust outlier-trimmed refinement pass
  const meanA = sumA / sumWeight;
  const meanB = sumB / sumWeight;
  const meanL = sumL / sumWeight;

  let refL = 0;
  let refA = 0;
  let refB = 0;
  let refW = 0;

  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    const da = c.a - meanA;
    const db = c.b - meanB;
    const dist = Math.sqrt(da * da + db * db);
    if (dist < 14) {
      const rw = c.w * (1 - dist / 18);
      refL += c.L * rw;
      refA += c.a * rw;
      refB += c.b * rw;
      refW += rw;
    }
  }

  const finalLab: LabColor =
    refW > 0.2
      ? { L: refL / refW, a: refA / refW, b: refB / refW }
      : { L: meanL, a: meanA, b: meanB };

  const rgb = labToSrgb(finalLab.L, finalLab.a, finalLab.b);
  return {
    lab: finalLab,
    rgb,
    hex: rgbToHex(rgb.r, rgb.g, rgb.b),
    source: 'auto',
  };
}

/**
 * Samples wall color around a normalized (0..1, 0..1) image point for the eyedropper tool.
 */
export function sampleWallColorAtPoint(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  normX: number,
  normY: number
): WallColorSample {
  const cx = clamp(Math.round(normX * (width - 1)), 0, width - 1);
  const cy = clamp(Math.round(normY * (height - 1)), 0, height - 1);
  const radius = Math.max(2, Math.min(8, Math.round(Math.min(width, height) * 0.01)));

  let rSum = 0;
  let gSum = 0;
  let bSum = 0;
  let count = 0;

  for (let dy = -radius; dy <= radius; dy++) {
    const y = clamp(cy + dy, 0, height - 1);
    for (let dx = -radius; dx <= radius; dx++) {
      const x = clamp(cx + dx, 0, width - 1);
      const idx = (y * width + x) * 4;
      rSum += data[idx];
      gSum += data[idx + 1];
      bSum += data[idx + 2];
      count++;
    }
  }

  const r = Math.round(rSum / count);
  const g = Math.round(gSum / count);
  const b = Math.round(bSum / count);
  const lab = srgbToLab(r, g, b);

  return {
    lab,
    rgb: { r, g, b },
    hex: rgbToHex(r, g, b),
    source: 'eyedropper',
  };
}

/**
 * Computes per-pixel chromatic + luminance + skin wall probability in [0, 1].
 * Uses CIE Lab hue-angle (atan2(b*, a*)) so both bright spotlight wall areas AND
 * deeper warm-tungsten cast shadows on the same yellow/beige wall stay continuously
 * inside the wall mask without yellow blotches or speckles, while strictly protecting
 * pink/peach skin, dark hair/text, wood trim, green plants, and blue/red logos.
 */
function evaluatePixelWallLikelihood(
  r: number,
  g: number,
  b: number,
  L: number,
  a: number,
  bLab: number,
  wallLab: LabColor,
  protectionNorm: number
): number {
  // Distinguish warm wall paint from red/pink skin and strongly colored objects.
  // A single broad hue envelope covers both highlights and yellow cast shadows.
  const chroma = Math.hypot(a, bLab);
  const ratio = a / Math.max(bLab, 1);
  const light = smoothstep(28 + protectionNorm * 8, 49 + protectionNorm * 4, L);
  const notGreen = smoothstep(-12, -4, a);
  const notBlue = smoothstep(-7, 1, bLab);
  const warm = smoothstep(3, 10, bLab) *
    (1 - smoothstep(75, 92, bLab)) *
    (1 - smoothstep(0.29 + (1 - protectionNorm) * 0.05, 0.53, ratio)) *
    light;
  const neutral = (1 - smoothstep(7, 15, chroma)) *
    smoothstep(56, 78, L);
  const skin = computeSkinScore(r, g, b, L, a, bLab);
  // The old detector rejected strongly yellow shadows as skin solely due to a*.
  // Only suppress skin-like reds here; yellow-dominant regions remain eligible.
  const skinGuard = 1 - skin * smoothstep(0.30, 0.52, ratio);
  return clamp(Math.max(warm, neutral) * notGreen * notBlue * skinGuard, 0, 1);
}

/**
 * Fast separable 1D box blur on a Float32Array mask.
 */
function boxBlurMask(
  src: Float32Array,
  width: number,
  height: number,
  radius: number
): Float32Array {
  if (radius <= 0) return src;
  const tmp = new Float32Array(src.length);
  const dst = new Float32Array(src.length);
  const windowSize = radius * 2 + 1;

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const row = y * width;
    let acc = 0;
    for (let dx = -radius; dx <= radius; dx++) {
      acc += src[row + clamp(dx, 0, width - 1)];
    }
    tmp[row] = acc / windowSize;
    for (let x = 1; x < width; x++) {
      const addX = Math.min(width - 1, x + radius);
      const remX = Math.max(0, x - radius - 1);
      acc += src[row + addX] - src[row + remX];
      tmp[row + x] = acc / windowSize;
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let acc = 0;
    for (let dy = -radius; dy <= radius; dy++) {
      acc += tmp[clamp(dy, 0, height - 1) * width + x];
    }
    dst[x] = acc / windowSize;
    for (let y = 1; y < height; y++) {
      const addY = Math.min(height - 1, y + radius);
      const remY = Math.max(0, y - radius - 1);
      acc += tmp[addY * width + x] - tmp[remY * width + x];
      dst[y * width + x] = acc / windowSize;
    }
  }

  return dst;
}

/**
 * Computes a downsampled spatial connectivity prior (max 256px longest side).
 * Uses border-seeded region propagation so wall regions connected to image borders / upper area
 * stay strong while small isolated beige patches inside a person's body are suppressed.
 */
function computeSpatialWallPrior(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  wallLab: LabColor,
  protectionNorm: number
): { prior: Float32Array; pw: number; ph: number } {
  const maxDim = 220;
  const scale = Math.min(1, maxDim / Math.max(width, height));
  const pw = Math.max(16, Math.round(width * scale));
  const ph = Math.max(16, Math.round(height * scale));

  const raw = new Float32Array(pw * ph);
  const luma = new Float32Array(pw * ph);

  for (let py = 0; py < ph; py++) {
    const sy = Math.min(height - 1, Math.floor((py / ph) * height));
    for (let px = 0; px < pw; px++) {
      const sx = Math.min(width - 1, Math.floor((px / pw) * width));
      const idx = (sy * width + sx) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const lab = srgbToLab(r, g, b);
      const pIdx = py * pw + px;
      luma[pIdx] = lab.L;
      raw[pIdx] = evaluatePixelWallLikelihood(r, g, b, lab.L, lab.a, lab.b, wallLab, protectionNorm);
    }
  }

  // Suppress high-edge / high-frequency zones (text, logos, hair details) in the coarse map
  const edgeProtected = new Float32Array(pw * ph);
  for (let py = 0; py < ph; py++) {
    for (let px = 0; px < pw; px++) {
      const i = py * pw + px;
      const lx0 = luma[py * pw + Math.max(0, px - 1)];
      const lx1 = luma[py * pw + Math.min(pw - 1, px + 1)];
      const ly0 = luma[Math.max(0, py - 1) * pw + px];
      const ly1 = luma[Math.min(ph - 1, py + 1) * pw + px];
      const grad = Math.abs(lx1 - lx0) + Math.abs(ly1 - ly0);
      const edgePenalty = 1 - smoothstep(16, 42, grad) * protectionNorm * 0.65;
      edgeProtected[i] = raw[i] * edgePenalty;
    }
  }

  // Border-seeded geodesic propagation (4 directional sweeps, fast O(N))
  const conn = new Float32Array(pw * ph);
  for (let px = 0; px < pw; px++) {
    conn[px] = edgeProtected[px]; // top edge
    conn[(ph - 1) * pw + px] = edgeProtected[(ph - 1) * pw + px] * 0.85; // bottom edge
  }
  for (let py = 0; py < ph; py++) {
    conn[py * pw] = edgeProtected[py * pw]; // left edge
    conn[py * pw + (pw - 1)] = edgeProtected[py * pw + (pw - 1)]; // right edge
  }

  // Also seed broad interior low-gradient wall pockets (so wall gaps between people are included)
  const smoothedRaw = boxBlurMask(edgeProtected, pw, ph, 4);
  for (let i = 0; i < conn.length; i++) {
    if (smoothedRaw[i] > 0.62) {
      conn[i] = Math.max(conn[i], smoothedRaw[i]);
    }
  }

  const decay = 0.992;
  for (let pass = 0; pass < 3; pass++) {
    // Top-left to bottom-right
    for (let py = 1; py < ph - 1; py++) {
      const row = py * pw;
      for (let px = 1; px < pw - 1; px++) {
        const i = row + px;
        const bestNeighbor = Math.max(conn[i - 1], conn[i - pw]);
        const candidate = Math.min(edgeProtected[i], bestNeighbor * decay);
        if (candidate > conn[i]) conn[i] = candidate;
      }
    }
    // Bottom-right to top-left
    for (let py = ph - 2; py >= 1; py--) {
      const row = py * pw;
      for (let px = pw - 2; px >= 1; px--) {
        const i = row + px;
        const bestNeighbor = Math.max(conn[i + 1], conn[i + pw]);
        const candidate = Math.min(edgeProtected[i], bestNeighbor * decay);
        if (candidate > conn[i]) conn[i] = candidate;
      }
    }
  }

  // Smooth the spatial prior slightly for natural transitions
  const blurredConn = boxBlurMask(conn, pw, ph, 2);

  // Blend border connectivity with local wall score based on protection strength
  const spatialWeight = 0.25 + protectionNorm * 0.55;
  const prior = new Float32Array(pw * ph);
  for (let i = 0; i < prior.length; i++) {
    prior[i] = clamp(
      edgeProtected[i] * (1 - spatialWeight) + blurredConn[i] * spatialWeight,
      0,
      1
    );
  }

  return { prior, pw, ph };
}

function sampleBilinear(
  grid: Float32Array,
  gw: number,
  gh: number,
  nx: number,
  ny: number
): number {
  const gx = clamp(nx * (gw - 1), 0, gw - 1);
  const gy = clamp(ny * (gh - 1), 0, gh - 1);
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = Math.min(gw - 1, x0 + 1);
  const y1 = Math.min(gh - 1, y0 + 1);
  const fx = gx - x0;
  const fy = gy - y0;

  const v00 = grid[y0 * gw + x0];
  const v10 = grid[y0 * gw + x1];
  const v01 = grid[y1 * gw + x0];
  const v11 = grid[y1 * gw + x1];

  const top = v00 + (v10 - v00) * fx;
  const bottom = v01 + (v11 - v01) * fx;
  return top + (bottom - top) * fy;
}

export interface PersonMask {
  width: number;
  height: number;
  // Conservative foreground alpha; 1 = pixel must remain exactly as captured.
  data: Float32Array;
}

export interface ProcessImageOptions {
  personMask?: PersonMask;
  wallMask?: PersonMask;
  settings: CorrectionSettings;
  wallSampleOverride?: WallColorSample | null;
  referenceWall?: WallColorSample | null;
  generateMaskOverlay?: boolean;
}

export interface ProcessImageResult {
  output: Uint8ClampedArray;
  maskOverlay?: Uint8ClampedArray;
  detectedWall: WallColorSample;
  wallCoveragePercent: number;
  protectedCoveragePercent: number;
}

/**
 * Pure, DOM-independent batch color-correction engine.
 * Converts yellow/beige walls into natural white while preserving people, clothing,
 * logos, signage, shadows, and wall texture.
 */
export function processImageBuffer(
  source: Uint8ClampedArray,
  width: number,
  height: number,
  options: ProcessImageOptions
): ProcessImageResult {
  const { settings, wallSampleOverride, referenceWall, generateMaskOverlay, personMask, wallMask } = options;
  if (personMask && (personMask.width < 1 || personMask.height < 1 || personMask.data.length !== personMask.width * personMask.height)) {
    throw new Error('Invalid person protection mask');
  }

  const autoWall = estimateWallColor(source, width, height);
  let activeWall: WallColorSample = autoWall;

  if (wallSampleOverride) {
    activeWall = wallSampleOverride;
  } else if (referenceWall) {
    // Blend 65% reference wall profile with 35% per-photo auto estimate for series consistency
    const blendedLab: LabColor = {
      L: referenceWall.lab.L * 0.65 + autoWall.lab.L * 0.35,
      a: referenceWall.lab.a * 0.65 + autoWall.lab.a * 0.35,
      b: referenceWall.lab.b * 0.65 + autoWall.lab.b * 0.35,
    };
    const rgb = labToSrgb(blendedLab.L, blendedLab.a, blendedLab.b);
    activeWall = {
      lab: blendedLab,
      rgb,
      hex: rgbToHex(rgb.r, rgb.g, rgb.b),
      source: 'reference',
    };
  }

  const intensityNorm = clamp(settings.intensity, 0, 100) / 100;
  const protectionNorm = clamp(settings.protection, 0, 100) / 100;
  const brightnessDelta = clamp(settings.brightness, -50, 50);
  const tempShift = clamp(settings.temperature, -50, 50);
  const satShift = clamp(settings.saturation, -50, 50);

  // Target white point on b* axis (slightly cool daylight vs softer warm gallery white)
  const targetB = tempShift * 0.06;
  const targetA = tempShift * 0.015;
  const satScale = 1 + (satShift / 100) * 0.7;

  // Step 1: Fast downsampled spatial prior for subject vs. wall separation
  const { prior, pw, ph } = computeSpatialWallPrior(
    source,
    width,
    height,
    activeWall.lab,
    protectionNorm
  );

  // A local illumination field separates broad shadows from dark, sharp-edged
  // letters/signs painted or mounted on the wall. Work at a bounded resolution.
  const lw = Math.max(1, Math.round(width * Math.min(1, 512 / Math.max(width, height))));
  const lh = Math.max(1, Math.round(height * Math.min(1, 512 / Math.max(width, height))));
  let illumination: Float32Array | undefined;
  let trimMask: Float32Array | undefined;
  if (wallMask) {
    const local = new Float32Array(lw * lh);
    const warmth = new Float32Array(lw * lh);
    for (let y = 0; y < lh; y++) for (let x = 0; x < lw; x++) {
      const i = (Math.round(y * (height - 1) / Math.max(1, lh - 1)) * width +
        Math.round(x * (width - 1) / Math.max(1, lw - 1))) * 4;
      const lab = srgbToLab(source[i], source[i+1], source[i+2]);
      local[y * lw + x] = lab.L;
      warmth[y * lw + x] = lab.b;
    }
    const fine = boxBlurMask(local, lw, lh, Math.max(2, Math.round(Math.max(lw, lh) * 0.014)));
    const broad = boxBlurMask(local, lw, lh, Math.max(4, Math.round(Math.max(lw, lh) * 0.037)));
    illumination = new Float32Array(local.length);
    for (let i = 0; i < local.length; i++) illumination[i] = Math.max(fine[i], broad[i]);
    // Long straight wooden strips are often mislabeled as wall. Find
    // narrow bands of dark warm material and require line-length support.
    // Short isolated candidates (e.g. spotlight shadows) cannot veto paint.
    trimMask = new Float32Array(local.length);
    const maxSpan = Math.max(6, Math.round(Math.max(lw, lh)*0.065));
    const candidatesV=new Float32Array(local.length),candidatesH=new Float32Array(local.length);
    for(let y=0;y<lh;y++)for(let x=0;x<lw;x++){
      const i=y*lw+x,L=local[i],B=warmth[i];
      if(L>65||B<18)continue;
      let left=0,right=0,top=0,bottom=0;
      for(let d=2;d<=maxSpan;d+=2){
        if(x-d>=0)left=Math.max(left,local[i-d]-L);
        if(x+d<lw)right=Math.max(right,local[i+d]-L);
        if(y-d>=0)top=Math.max(top,local[i-d*lw]-L);
        if(y+d<lh)bottom=Math.max(bottom,local[i+d*lw]-L);
      }
      candidatesV[i]=smoothstep(2,9,Math.min(left,right))*smoothstep(15,28,Math.max(left,right))*smoothstep(18,30,B);
      candidatesH[i]=smoothstep(2,9,Math.min(top,bottom))*smoothstep(15,28,Math.max(top,bottom))*smoothstep(18,30,B);
    }
    for(const vertical of [true,false]){
      const cand=vertical?candidatesV:candidatesH;
      const along=vertical?lh:lw,across=vertical?lw:lh;
      const pad=Math.ceil(along*.22)+2,bins=across+2*pad;
      for(const slope of [-.20,-.16,-.12,-.08,-.04,0,.04,.08,.12,.16,.20]){
        const count=new Float32Array(bins),first=new Int32Array(bins),last=new Int32Array(bins);
        first.fill(along);last.fill(-1);
        for(let y=0;y<lh;y++)for(let x=0;x<lw;x++){
          const i=y*lw+x,v=cand[i];if(v<.45)continue;
          const a=vertical?y:x,c=vertical?x:y,r=Math.round(c-slope*a)+pad;
          count[r]+=v;first[r]=Math.min(first[r],a);last[r]=Math.max(last[r],a);
        }
        const score=new Float32Array(bins);
        for(let r=0;r<bins;r++){
          const span=last[r]-first[r]+1;
          // Require a substantial continuous straight feature, not local blobs.
          if(span>=along*.20 && count[r]>=along*.16 && count[r]/span>.48)score[r]=1;
        }
        for(let y=0;y<lh;y++)for(let x=0;x<lw;x++){
          const i=y*lw+x;if(local[i]>66||warmth[i]<20)continue;
          const a=vertical?y:x,c=vertical?x:y,r=Math.round(c-slope*a)+pad;
          if(score[r]&&a>=first[r]-4&&a<=last[r]+4)trimMask[i]=1;
        }
      }
    }
  }
  const output = new Uint8ClampedArray(source.length);
  const maskOverlay = generateMaskOverlay ? new Uint8ClampedArray(source.length) : undefined;

  let wallWeightSum = 0;
  const totalPixels = width * height;
  const invW = width > 1 ? 1 / (width - 1) : 0;
  const invH = height > 1 ? 1 / (height - 1) : 0;

  for (let y = 0; y < height; y++) {
    const ny = y * invH;
    const rowOffset = y * width;
    for (let x = 0; x < width; x++) {
      const idx = (rowOffset + x) * 4;
      const r = source[idx];
      const g = source[idx + 1];
      const b = source[idx + 2];
      const alpha = source[idx + 3];

      const lab = srgbToLab(r, g, b);

      // Full-resolution pixel-accurate likelihood (guarantees razor-sharp hair, clothing & logo edges)
      const pixelWall = evaluatePixelWallLikelihood(
        r,
        g,
        b,
        lab.L,
        lab.a,
        lab.b,
        activeWall.lab,
        protectionNorm
      );

      let m = 0;
      if (pixelWall > 0.005) {
        const spatial = sampleBilinear(prior, pw, ph, x * invW, ny);
        // Geometric-weighted fusion: both full-res pixel chroma AND smooth spatial prior must agree
        // when protection is high; stays crisp along logo and hair edges without halos.
        // Strong wall evidence is enough on its own. Spatial support only rescues
        // weaker pixels in a contiguous wall; it must not attenuate clear wall interiors.
        const core = smoothstep(0.35, 0.79, pixelWall);
        const supported = smoothstep(0.16, 0.54, pixelWall) * smoothstep(0.35, 0.74, spatial);
        m = Math.max(core, supported);
      }

      if (wallMask) {
        const wall = sampleBilinear(wallMask.data, wallMask.width, wallMask.height, x * invW, ny);
        // Wall semantics drive the correction, not pixel color. Preserve dark
        // lettering and clearly non-paint colors even inside the coarse wall mask.
        const chroma = Math.hypot(lab.a, lab.b);
        const localL = illumination ? sampleBilinear(illumination, lw, lh, x * invW, ny) : lab.L;
        const contrast = Math.max(0, localL - lab.L);
        // Dark local detail is protected; broad, smooth shadows may be very dark.
        // A shadow has smooth luminance, whereas dark ink usually has a
        // sharp local drop. Protect low-chroma dark ink more aggressively.
        const darkInk = smoothstep(12, 25, lab.L) * (1 - smoothstep(10, 24, contrast));
        const redInk = 1 - smoothstep(0.50, 0.90, lab.a / Math.max(lab.b, 1)) * smoothstep(12, 25, chroma);
        const coolInk = 1 - Math.max(1 - smoothstep(-12, -3, lab.b), 1 - smoothstep(-13, -4, lab.a)) * smoothstep(7, 17, chroma);
        const trim = trimMask ? sampleBilinear(trimMask, lw, lh, x * invW, ny) : 0;
        const objectGuard = darkInk * redInk * coolInk * (1 - smoothstep(0.15, 0.60, trim));
        const coreWall = smoothstep(0.18, 0.82, wall);
        // Keep uncertain edges conservative and avoid bleaching furniture or floors.
        m = coreWall * objectGuard;
        if (wall > 0.88 && objectGuard > 0.98) m = 1;
      }

      // Semantic protection is a veto, independent of the color similarity or
      // protection slider. At the person boundary favor preserving original pixels.
      if (personMask) {
        const foreground = sampleBilinear(personMask.data, personMask.width, personMask.height, x * invW, ny);
        m *= 1 - smoothstep(0.02, 0.20, foreground);
      }

      wallWeightSum += m;

      if (m <= 0.002 || intensityNorm === 0) {
        output[idx] = r;
        output[idx + 1] = g;
        output[idx + 2] = b;
        output[idx + 3] = alpha;
      } else {
        // At studio strength and above, wall interiors reach the neutral white
        // point instead of retaining a fraction of the original yellow pigment.
        const strength = m * smoothstep(0, 0.80, intensityNorm);
        const newA = lab.a + (targetA * satScale - lab.a) * strength;
        const newB = lab.b + (targetB * satScale - lab.b) * strength;

        // Lift the estimated wall to near-white while keeping its luminance
        // variations (natural shadows and texture). The brightness slider still
        // changes the target, rather than leaving low-confidence yellow patches.
        const lift = Math.max(0, 94 - activeWall.lab.L) * 0.85 + 4 + brightnessDelta * 0.35;
        const shadowFactor = lift > 0 ? 0.78 + 0.22 * smoothstep(50, 85, lab.L) : 1;
        const targetL = clamp(lab.L + lift * shadowFactor, 0, 99.5);
        const newL = lab.L + (targetL - lab.L) * strength;

        const outRgb = labToSrgb(newL, newA, newB);
        output[idx] = outRgb.r;
        output[idx + 1] = outRgb.g;
        output[idx + 2] = outRgb.b;
        output[idx + 3] = alpha;
      }

      if (maskOverlay) {
        // Visualization: detected wall tinted crisp studio cobalt (#3B82F6), protected areas dimmed natural
        const blend = m * 0.58;
        maskOverlay[idx] = Math.round(r * (1 - blend) + 59 * blend);
        maskOverlay[idx + 1] = Math.round(g * (1 - blend) + 130 * blend);
        maskOverlay[idx + 2] = Math.round(b * (1 - blend) + 246 * blend);
        maskOverlay[idx + 3] = alpha;
      }
    }
  }

  const wallCoveragePercent = totalPixels > 0 ? Math.round((wallWeightSum / totalPixels) * 100) : 0;

  return {
    output,
    maskOverlay,
    detectedWall: activeWall,
    wallCoveragePercent,
    protectedCoveragePercent: Math.max(0, 100 - wallCoveragePercent),
  };
}

/**
 * Analyzes a reference photograph and computes recommended correction settings
 * tailored to its measured wall yellowness and lightness.
 */
export function calibrateFromReference(
  source: Uint8ClampedArray,
  width: number,
  height: number
): {
  wallSample: WallColorSample;
  recommendedSettings: CorrectionSettings;
  wallCoveragePercent: number;
} {
  const autoWall = estimateWallColor(source, width, height);
  const wallSample: WallColorSample = {
    ...autoWall,
    source: 'reference',
  };

  // Stronger yellow cast (higher b*) -> higher neutralization intensity and slight cool counterbalance
  const yellowness = clamp(wallSample.lab.b, 0, 42);
  const intensity = Math.round(clamp(55 + yellowness * 1.45, 55, 96));

  // Darker beige walls (L ~ 62..76) benefit from stronger brightness lift; bright cream walls need subtle lift
  const targetL = 88;
  const lightnessGap = clamp(targetL - wallSample.lab.L, -10, 30);
  const brightness = Math.round(clamp(lightnessGap * 1.05, 2, 32));

  // Counterbalance warm wall slightly cool without introducing blue cast
  const temperature = Math.round(clamp(-Math.round(yellowness * 0.32), -16, -2));
  const saturation = Math.round(clamp(-Math.round(yellowness * 0.45), -20, -4));

  const recommendedSettings: CorrectionSettings = {
    intensity,
    brightness,
    temperature,
    saturation,
    protection: 80,
  };

  // Measure wall coverage quickly using the calibrated sample
  const probe = processImageBuffer(source, width, height, {
    settings: recommendedSettings,
    wallSampleOverride: wallSample,
    generateMaskOverlay: false,
  });

  return {
    wallSample,
    recommendedSettings,
    wallCoveragePercent: probe.wallCoveragePercent,
  };
}

/**
 * Resolves the exported filename inside the ZIP archive while preserving original names
 * and guaranteeing uniqueness (no silent overwrites in ZIP).
 */
export function resolveOutputFilename(
  originalName: string,
  format: ExportFormat,
  usedNames: Set<string>
): string {
  const lastDot = originalName.lastIndexOf('.');
  const rawBase = lastDot > 0 ? originalName.slice(0, lastDot) : originalName;
  const rawExt = lastDot > 0 ? originalName.slice(lastDot + 1).toLowerCase() : 'jpg';

  let ext = rawExt;
  if (format === 'image/jpeg') ext = 'jpg';
  else if (format === 'image/png') ext = 'png';
  else if (format === 'image/webp') ext = 'webp';
  else if (!['jpg', 'jpeg', 'png', 'webp'].includes(rawExt)) ext = 'jpg';

  let candidate = `${rawBase}.${ext}`;
  let counter = 2;
  while (usedNames.has(candidate.toLowerCase())) {
    candidate = `${rawBase}_${counter}.${ext}`;
    counter++;
  }
  usedNames.add(candidate.toLowerCase());
  return candidate;
}

export function resolveOutputMimeType(originalMime: string, originalName: string, format: ExportFormat): string {
  if (format !== 'original') return format;
  if (originalMime === 'image/png' || originalName.toLowerCase().endsWith('.png')) return 'image/png';
  if (originalMime === 'image/webp' || originalName.toLowerCase().endsWith('.webp')) return 'image/webp';
  return 'image/jpeg';
}

export function enforceBatchLimit<T>(
  existingCount: number,
  incoming: T[],
  limit = MAX_BATCH_PHOTOS
): { accepted: T[]; skippedCount: number } {
  const remaining = Math.max(0, limit - existingCount);
  if (incoming.length <= remaining) {
    return { accepted: incoming, skippedCount: 0 };
  }
  return {
    accepted: incoming.slice(0, remaining),
    skippedCount: incoming.length - remaining,
  };
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} Б`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
}
