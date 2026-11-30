import JSZip from 'jszip';
import { buildWallMask } from './wallSegmentation';
import { buildPersonMask } from './personSegmentation';
import type { PersonMask } from './colorCorrection';
import type {
  BatchProgress,
  CorrectionSettings,
  ExportSettings,
  PhotoItem,
  PreviewStats,
  ReferenceProfile,
  WallColorSample,
} from '../types/photo';
import {
  calibrateFromReference,
  processImageBuffer,
  resolveOutputFilename,
  resolveOutputMimeType,
  sampleWallColorAtPoint,
} from './colorCorrection';

const THUMB_MAX_SIDE = 180;
const PREVIEW_MAX_SIDE = 1280;
type PhotoMasks = { width: number; height: number; personMask: PersonMask; wallMask: PersonMask };
let cachedMasks: { file: File; value: Promise<PhotoMasks>; width: number; height: number } | undefined;
let segmentationQueue: Promise<unknown> = Promise.resolve();

// Keep only the latest mask pair. Reuse it on full-resolution preview/export
// when dimensions match exactly and serialize model calls to avoid contention.
function getPhotoMasks(file: File, canvas: HTMLCanvasElement): Promise<PhotoMasks> {
  const width = canvas.width, height = canvas.height;
  if (cachedMasks?.file === file && cachedMasks.width === width && cachedMasks.height === height) return cachedMasks.value;
  const value = segmentationQueue.catch(() => undefined).then(async () => {
    const start = performance.now();
    const personMask = await buildPersonMask(canvas, width, height);
    const personMs = performance.now() - start;
    const wallMask = await buildWallMask(canvas, personMask);
    console.info('SEGMENTATION_TIMING', JSON.stringify({width,height,personMs:Math.round(personMs),wallMs:Math.round(performance.now()-start-personMs)}));
    return {width,height,personMask,wallMask};
  });
  cachedMasks = {file,value,width,height};
  segmentationQueue = value;
  void value.catch(() => { if (cachedMasks?.value === value) cachedMasks = undefined; });
  return value;
}


function yieldToMain(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

async function decodeFileToBitmap(file: File): Promise<ImageBitmap> {
  return createImageBitmap(file);
}

/**
 * Reads exact natural image dimensions and builds a compact thumbnail Object URL.
 * Immediately closes the decoded ImageBitmap so loading 500 photos uses minimal RAM.
 */
export async function createPhotoItemMetadata(file: File): Promise<{
  width: number;
  height: number;
  thumbnailUrl: string;
}> {
  const bitmap = await decodeFileToBitmap(file);
  try {
    const { width, height } = bitmap;
    const scale = Math.min(1, THUMB_MAX_SIDE / Math.max(width, height));
    const tw = Math.max(1, Math.round(width * scale));
    const th = Math.max(1, Math.round(height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = tw;
    canvas.height = th;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Не удалось инициализировать Canvas 2D');
    ctx.drawImage(bitmap, 0, 0, tw, th);

    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Ошибка создания миниатюры'))),
        'image/jpeg',
        0.72
      );
    });

    canvas.width = 0;
    canvas.height = 0;

    return {
      width,
      height,
      thumbnailUrl: URL.createObjectURL(blob),
    };
  } finally {
    bitmap.close();
  }
}

export interface DecodedPreviewSource {
  photoId: string;
  width: number;
  height: number;
  originalData: ImageData;
  personMask: PersonMask;
  wallMask: PersonMask;
}

/**
 * Decodes a single selected photo into a capped preview ImageData (<= 1280px)
 * so slider changes re-render interactively without re-decoding the file from disk.
 */
export async function decodePreviewSource(photo: PhotoItem): Promise<DecodedPreviewSource> {
  const bitmap = await decodeFileToBitmap(photo.file);
  try {
    const scale = Math.min(1, PREVIEW_MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const pw = Math.max(1, Math.round(bitmap.width * scale));
    const ph = Math.max(1, Math.round(bitmap.height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = pw;
    canvas.height = ph;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D недоступен');
    ctx.drawImage(bitmap, 0, 0, pw, ph);
    const originalData = ctx.getImageData(0, 0, pw, ph);
    const {personMask,wallMask} = await getPhotoMasks(photo.file, canvas);

    canvas.width = 0;
    canvas.height = 0;

    return {
      photoId: photo.id,
      width: pw,
      height: ph,
      originalData,
      personMask,
      wallMask,
    };
  } finally {
    bitmap.close();
  }
}

export interface RenderedPreviewBuffers {
  correctedData: ImageData;
  maskOverlayData: ImageData;
  stats: PreviewStats;
}

export function renderPreviewBuffers(
  source: DecodedPreviewSource,
  settings: CorrectionSettings,
  wallSampleOverride: WallColorSample | null,
  referenceWall: WallColorSample | null
): RenderedPreviewBuffers {
  const t0 = performance.now();
  const res = processImageBuffer(source.originalData.data, source.width, source.height, {
    settings,
    wallSampleOverride,
    referenceWall,
    generateMaskOverlay: true,
    wallMask: source.wallMask,
  });
  const processingMs = Math.round(performance.now() - t0);

  const correctedData = new ImageData(
    new Uint8ClampedArray(res.output),
    source.width,
    source.height
  );
  const maskOverlayData = new ImageData(
    new Uint8ClampedArray(res.maskOverlay ?? res.output),
    source.width,
    source.height
  );

  return {
    correctedData,
    maskOverlayData,
    stats: {
      detectedWall: res.detectedWall,
      wallCoveragePercent: res.wallCoveragePercent,
      protectedCoveragePercent: res.protectedCoveragePercent,
      processingMs,
    },
  };
}

export function samplePreviewWallAtNormalizedPoint(
  source: DecodedPreviewSource,
  normX: number,
  normY: number
): WallColorSample {
  return sampleWallColorAtPoint(
    source.originalData.data,
    source.width,
    source.height,
    normX,
    normY
  );
}

/**
 * Analyzes an uploaded reference photo locally in browser and returns a ReferenceProfile.
 */
export async function analyzeReferenceFile(file: File): Promise<ReferenceProfile> {
  const bitmap = await decodeFileToBitmap(file);
  try {
    const scale = Math.min(1, 640 / Math.max(bitmap.width, bitmap.height));
    const pw = Math.max(1, Math.round(bitmap.width * scale));
    const ph = Math.max(1, Math.round(bitmap.height * scale));

    const canvas = document.createElement('canvas');
    canvas.width = pw;
    canvas.height = ph;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas 2D недоступен');
    ctx.drawImage(bitmap, 0, 0, pw, ph);
    const imgData = ctx.getImageData(0, 0, pw, ph);

    const calibration = calibrateFromReference(imgData.data, pw, ph);

    // Compact reference thumbnail
    const thumbScale = Math.min(1, 240 / Math.max(pw, ph));
    const tw = Math.max(1, Math.round(pw * thumbScale));
    const th = Math.max(1, Math.round(ph * thumbScale));
    const thumbCanvas = document.createElement('canvas');
    thumbCanvas.width = tw;
    thumbCanvas.height = th;
    const tCtx = thumbCanvas.getContext('2d');
    if (!tCtx) throw new Error('Canvas 2D недоступен');
    tCtx.drawImage(canvas, 0, 0, tw, th);

    const previewBlob = await new Promise<Blob>((resolve, reject) => {
      thumbCanvas.toBlob(
        (b) => (b ? resolve(b) : reject(new Error('Ошибка превью эталона'))),
        'image/jpeg',
        0.82
      );
    });

    canvas.width = 0;
    canvas.height = 0;
    thumbCanvas.width = 0;
    thumbCanvas.height = 0;

    return {
      fileName: file.name,
      previewUrl: URL.createObjectURL(previewBlob),
      wallSample: calibration.wallSample,
      recommendedSettings: calibration.recommendedSettings,
      wallCoveragePercent: calibration.wallCoveragePercent,
    };
  } finally {
    bitmap.close();
  }
}

export interface BatchRunCallbacks {
  onPhotoStatus: (id: string, status: PhotoItem['status'], errorMessage?: string) => void;
  onProgress: (progress: BatchProgress) => void;
}

/**
 * Processes up to 500 photos STRICTLY SEQUENTIALLY at their exact original resolution & aspect ratio,
 * releasing canvas & bitmap memory after every single image to prevent OOM crashes,
 * and packages them into a single ZIP archive preserving original filenames.
 */
export async function processBatchToZip(
  photos: PhotoItem[],
  settings: CorrectionSettings,
  exportSettings: ExportSettings,
  wallSampleOverride: WallColorSample | null,
  referenceWall: WallColorSample | null,
  signal: AbortSignal,
  callbacks: BatchRunCallbacks
): Promise<BatchProgress> {
  const zip = new JSZip();
  const usedNames = new Set<string>();
  const total = photos.length;
  let processedCount = 0;
  let failedCount = 0;

  // Reuse one processing canvas across the sequential loop and release it on completion
  const workCanvas = document.createElement('canvas');

  try {
    for (let i = 0; i < total; i++) {
      if (signal.aborted) {
        const cancelled: BatchProgress = {
          active: false,
          phase: 'cancelled',
          currentIndex: i,
          total,
          currentFileName: '',
          percent: Math.round((i / total) * 100),
          processedCount,
          failedCount,
        };
        callbacks.onProgress(cancelled);
        return cancelled;
      }

      const photo = photos[i];
      callbacks.onPhotoStatus(photo.id, 'processing');
      callbacks.onProgress({
        active: true,
        phase: 'processing',
        currentIndex: i + 1,
        total,
        currentFileName: photo.name,
        percent: Math.round((i / total) * 92),
        processedCount,
        failedCount,
      });

      // Yield to browser paint & GC between photos
      await yieldToMain();

      let bitmap: ImageBitmap | null = null;
      try {
        bitmap = await decodeFileToBitmap(photo.file);
        const origW = bitmap.width;
        const origH = bitmap.height;

        workCanvas.width = origW;
        workCanvas.height = origH;
        const ctx = workCanvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) throw new Error('Не удалось получить 2D-контекст');

        ctx.drawImage(bitmap, 0, 0, origW, origH);
        bitmap.close();
        bitmap = null;

        const {wallMask} = await getPhotoMasks(photo.file, workCanvas);
        const imgData = ctx.getImageData(0, 0, origW, origH);
        const result = processImageBuffer(imgData.data, origW, origH, {
          settings,
          wallSampleOverride,
          referenceWall,
          generateMaskOverlay: false,
          wallMask,
        });

        // Write corrected pixels back into the same ImageData buffer to avoid extra allocation
        imgData.data.set(result.output);
        ctx.putImageData(imgData, 0, 0);

        const mimeType = resolveOutputMimeType(photo.mimeType, photo.name, exportSettings.format);
        const quality = mimeType === 'image/png' ? undefined : exportSettings.quality / 100;

        const encodedBlob = await new Promise<Blob>((resolve, reject) => {
          workCanvas.toBlob(
            (b) => (b ? resolve(b) : reject(new Error('Ошибка кодирования изображения'))),
            mimeType,
            quality
          );
        });

        // Immediately release canvas backing store between images
        workCanvas.width = 0;
        workCanvas.height = 0;

        const outFileName = resolveOutputFilename(photo.name, exportSettings.format, usedNames);
        // STORE avoids redundant deflate of already-compressed JPG/PNG/WebP and saves RAM/CPU
        zip.file(outFileName, encodedBlob, { compression: 'STORE' });

        processedCount++;
        callbacks.onPhotoStatus(photo.id, 'done');
      } catch (err) {
        if (bitmap) {
          bitmap.close();
          bitmap = null;
        }
        workCanvas.width = 0;
        workCanvas.height = 0;
        failedCount++;
        const msg = err instanceof Error ? err.message : 'Ошибка обработки';
        callbacks.onPhotoStatus(photo.id, 'error', msg);
      }
    }

    if (signal.aborted) {
      const cancelled: BatchProgress = {
        active: false,
        phase: 'cancelled',
        currentIndex: total,
        total,
        currentFileName: '',
        percent: Math.round((processedCount / Math.max(1, total)) * 100),
        processedCount,
        failedCount,
      };
      callbacks.onProgress(cancelled);
      return cancelled;
    }

    callbacks.onProgress({
      active: true,
      phase: 'zipping',
      currentIndex: total,
      total,
      currentFileName: 'Упаковка ZIP-архива…',
      percent: 94,
      processedCount,
      failedCount,
    });

    await yieldToMain();

    const zipBlob = await zip.generateAsync(
      { type: 'blob', compression: 'STORE' },
      (meta) => {
        const pct = 92 + Math.round((meta.percent / 100) * 8);
        callbacks.onProgress({
          active: true,
          phase: 'zipping',
          currentIndex: total,
          total,
          currentFileName: 'Упаковка ZIP-архива…',
          percent: Math.min(99, pct),
          processedCount,
          failedCount,
        });
      }
    );

    const timestamp = new Date().toISOString().slice(0, 10);
    const zipFileName = `belyi-fon-${timestamp}-${processedCount}foto.zip`;
    const zipBlobUrl = URL.createObjectURL(zipBlob);

    const completed: BatchProgress = {
      active: false,
      phase: 'completed',
      currentIndex: total,
      total,
      currentFileName: zipFileName,
      percent: 100,
      processedCount,
      failedCount,
      zipBlobUrl,
      zipFileName,
      zipSizeBytes: zipBlob.size,
    };
    callbacks.onProgress(completed);
    return completed;
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Неизвестная ошибка экспорта';
    const errored: BatchProgress = {
      active: false,
      phase: 'error',
      currentIndex: processedCount,
      total,
      currentFileName: '',
      percent: 0,
      processedCount,
      failedCount,
      errorMessage: message,
    };
    callbacks.onProgress(errored);
    return errored;
  } finally {
    workCanvas.width = 0;
    workCanvas.height = 0;
  }
}

export function triggerBrowserDownload(blobUrl: string, fileName: string): void {
  const link = document.createElement('a');
  link.href = blobUrl;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}
