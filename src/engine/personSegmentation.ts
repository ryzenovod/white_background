import { FilesetResolver, ImageSegmenter } from '@mediapipe/tasks-vision';
import type { PersonMask } from './colorCorrection';

let segmenterPromise: Promise<ImageSegmenter> | undefined;
const assetRoot = new URL('./vision/', document.baseURI).href;

async function getSegmenter(): Promise<ImageSegmenter> {
  if (!segmenterPromise) {
    segmenterPromise = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(assetRoot + 'wasm');
      return ImageSegmenter.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: assetRoot + 'selfie_multiclass_256x256.tflite', delegate: 'CPU' },
        runningMode: 'IMAGE',
        outputCategoryMask: false,
        outputConfidenceMasks: true,
      });
    })().catch((err) => { segmenterPromise = undefined; throw err; });
  }
  return segmenterPromise;
}

// A small margin protects hair, neck edges and clothing from downsampled mask uncertainty.
export function expandForeground(data: Float32Array, width: number, height: number, radius: number): Float32Array {
  const tmp = new Float32Array(data.length);
  const dst = new Float32Array(data.length);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let max = 0;
    for (let d = -radius; d <= radius; d++) max = Math.max(max, data[y * width + Math.max(0, Math.min(width - 1, x + d))]);
    tmp[y * width + x] = max;
  }
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    let max = 0;
    for (let d = -radius; d <= radius; d++) max = Math.max(max, tmp[Math.max(0, Math.min(height - 1, y + d)) * width + x]);
    dst[y * width + x] = max;
  }
  return dst;
}

export async function buildPersonMask(image: CanvasImageSource, width: number, height: number): Promise<PersonMask> {
  const model = await getSegmenter();
  const canvas = document.createElement('canvas');
  const scale = Math.min(1, 512 / Math.max(width, height));
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  try {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Canvas 2D недоступен');
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    // Use the synchronous callback API and copy the data before the result expires.
    let mask: PersonMask | undefined;
    model.segment(canvas, (result) => {
      const background = result.confidenceMasks?.[0];
      if (!background || (result.confidenceMasks?.length ?? 0) !== 6) throw new Error('Некорректная маска человека');
      const w = background.width, h = background.height;
      const bg = background.getAsFloat32Array();
      if (bg.length !== w * h || w < 1 || h < 1) throw new Error('Некорректный размер маски');
      const fg = new Float32Array(bg.length);
      for (let i = 0; i < bg.length; i++) {
        if (!Number.isFinite(bg[i])) throw new Error('Некорректная вероятность маски');
        // Multiclass softmax leaves a small nonzero probability even on clear walls.
        // Remove that noise floor before expanding the foreground.
        const t = Math.max(0, Math.min(1, (1 - bg[i] - 0.10) / 0.30));
        fg[i] = t * t * (3 - 2 * t);
      }
      mask = { width: w, height: h, data: expandForeground(fg, w, h, Math.max(1, Math.round(Math.max(w, h) * 0.006))) };
    });
    if (!mask) throw new Error('Модель не вернула маску человека');
    return mask;
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}
