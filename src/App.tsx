import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  BatchProgress,
  CorrectionSettings,
  ExportSettings,
  PhotoItem,
  PreviewMode,
  ReferenceProfile,
  WallColorSample,
  WorkspaceTab,
} from './types/photo';
import {
  DEFAULT_SETTINGS,
  MAX_BATCH_PHOTOS,
  enforceBatchLimit,
} from './engine/colorCorrection';
import {
  type DecodedPreviewSource,
  type RenderedPreviewBuffers,
  analyzeReferenceFile,
  createPhotoItemMetadata,
  decodePreviewSource,
  processBatchToZip,
  renderPreviewBuffers,
  samplePreviewWallAtNormalizedPoint,
  triggerBrowserDownload,
} from './engine/batchProcessor';
import { subscribeInferenceProgress, type InferenceProgress } from './engine/inferenceClient';
import { loadDemoPhotoFiles } from './data/demoPhotos';
import { TopBar } from './components/TopBar';
import { PhotoQueueRail } from './components/PhotoQueueRail';
import { BeforeAfterCanvas } from './components/BeforeAfterCanvas';
import { InspectorPanel } from './components/InspectorPanel';
import { BatchGridView } from './components/BatchGridView';

const INITIAL_PROGRESS: BatchProgress = {
  active: false,
  phase: 'idle',
  currentIndex: 0,
  total: 0,
  currentFileName: '',
  percent: 0,
  processedCount: 0,
  failedCount: 0,
};

const SUPPORTED_IMAGE_PATTERN = /\.(jpe?g|png|webp)$/i;

function isSupportedImageFile(file: File): boolean {
  if (
    file.type === 'image/jpeg' ||
    file.type === 'image/png' ||
    file.type === 'image/webp'
  ) {
    return true;
  }
  return SUPPORTED_IMAGE_PATTERN.test(file.name);
}

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('studio');
  const [photos, setPhotos] = useState<PhotoItem[]>([]);
  const [selectedPhotoId, setSelectedPhotoId] = useState<string | null>(null);
  const [isLoadingFiles, setIsLoadingFiles] = useState(false);
  const [isLoadingDemo, setIsLoadingDemo] = useState(false);
  const [limitWarning, setLimitWarning] = useState<string | null>(null);

  const [settings, setSettings] = useState<CorrectionSettings>({ ...DEFAULT_SETTINGS });
  const [appliedToSeriesCount, setAppliedToSeriesCount] = useState<number | null>(null);
  const [customWallSample, setCustomWallSample] = useState<WallColorSample | null>(null);
  const [referenceProfile, setReferenceProfile] = useState<ReferenceProfile | null>(null);
  const [isAnalyzingReference, setIsAnalyzingReference] = useState(false);

  const [previewMode, setPreviewMode] = useState<PreviewMode>('split');
  const [eyedropperActive, setEyedropperActive] = useState(false);
  const [previewSource, setPreviewSource] = useState<DecodedPreviewSource | null>(null);
  const [renderedPreview, setRenderedPreview] = useState<RenderedPreviewBuffers | null>(null);
  const [isRenderingPreview, setIsRenderingPreview] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [inferenceProgress,setInferenceProgress]=useState<InferenceProgress|null>(null);
  const [originalPreview,setOriginalPreview]=useState<{id:string;url:string}|null>(null);
  useEffect(()=>subscribeInferenceProgress(setInferenceProgress),[]);

  const [exportSettings, setExportSettings] = useState<ExportSettings>({
    format: 'original',
    quality: 92,
  });
  const [batchProgress, setBatchProgress] = useState<BatchProgress>(INITIAL_PROGRESS);

  const abortControllerRef = useRef<AbortController | null>(null);
  const photosRef = useRef<PhotoItem[]>([]);
  const zipUrlRef = useRef<string | undefined>(undefined);
  const referenceUrlRef = useRef<string | undefined>(undefined);

  photosRef.current = photos;
  zipUrlRef.current = batchProgress.zipBlobUrl;
  referenceUrlRef.current = referenceProfile?.previewUrl;

  // Cleanup all created Object URLs on unmount
  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      for (const p of photosRef.current) {
        URL.revokeObjectURL(p.thumbnailUrl);
      }
      if (zipUrlRef.current) URL.revokeObjectURL(zipUrlRef.current);
      if (referenceUrlRef.current) URL.revokeObjectURL(referenceUrlRef.current);
    };
  }, []);

  const selectedPhotoIndex = useMemo(() => {
    if (!selectedPhotoId) return -1;
    return photos.findIndex((p) => p.id === selectedPhotoId);
  }, [photos, selectedPhotoId]);

  const selectedPhoto = selectedPhotoIndex >= 0 ? photos[selectedPhotoIndex] : null;

  useEffect(()=>{
    if(!selectedPhoto){setOriginalPreview(null);return;}
    const url=URL.createObjectURL(selectedPhoto.file);
    setOriginalPreview({id:selectedPhoto.id,url});
    return ()=>URL.revokeObjectURL(url);
  },[selectedPhoto?.id,selectedPhoto?.file]);

  // Decode selected photo into preview ImageData whenever selection changes
  useEffect(() => {
    let cancelled = false;
    if (!selectedPhoto) {
      setPreviewSource(null);
      setRenderedPreview(null);
      return;
    }

    setPreviewError(null);
    setInferenceProgress(null);
    setPreviewSource(null);
    setRenderedPreview(null);
    setIsRenderingPreview(true);
    decodePreviewSource(selectedPhoto)
      .then((decoded) => {
        if (!cancelled) {
          setPreviewSource(decoded);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setPreviewError('Не удалось загрузить защиту человека. Обновите страницу и повторите попытку. ' + (err instanceof Error ? err.message : ''));
          setPreviewSource(null);
          setRenderedPreview(null);
          setIsRenderingPreview(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [selectedPhoto?.id, selectedPhoto?.file]);

  // Re-run local color-correction preview when settings, reference, or preview source change
  useEffect(() => {
    if (!previewSource) return;
    setIsRenderingPreview(true);
    const timer = window.setTimeout(() => {
      try {
        const buffers = renderPreviewBuffers(
          previewSource,
          settings,
          customWallSample,
          referenceProfile?.wallSample ?? null
        );
        setRenderedPreview(buffers);
      } catch (err) {
        setRenderedPreview(null);
        setPreviewError('Ошибка обработки: ' + (err instanceof Error ? err.message : 'неизвестная ошибка'));
      } finally {
        setIsRenderingPreview(false);
      }
    }, 18);

    return () => window.clearTimeout(timer);
  }, [previewSource, settings, customWallSample, referenceProfile]);

  // Keyboard navigation between photos in Studio view
  useEffect(() => {
    if (activeTab !== 'studio' || photos.length <= 1) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.getAttribute('role') === 'slider')
      ) {
        return;
      }
      if (e.key === 'ArrowLeft' && selectedPhotoIndex > 0) {
        setSelectedPhotoId(photos[selectedPhotoIndex - 1].id);
      } else if (e.key === 'ArrowRight' && selectedPhotoIndex < photos.length - 1) {
        setSelectedPhotoId(photos[selectedPhotoIndex + 1].id);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeTab, photos, selectedPhotoIndex]);

  const invalidateZip = useCallback(() => {
    setBatchProgress((prev) => {
      if (prev.active) return prev;
      if (prev.zipBlobUrl) URL.revokeObjectURL(prev.zipBlobUrl);
      return INITIAL_PROGRESS;
    });
  }, []);

  const handleAddFiles = useCallback(
    async (incomingList: FileList | File[]) => {
      const rawFiles = Array.from(incomingList).filter(isSupportedImageFile);
      if (rawFiles.length === 0) {
        setLimitWarning('Поддерживаются только изображения JPG, PNG и WebP.');
        return;
      }

      const { accepted, skippedCount } = enforceBatchLimit(
        photosRef.current.length,
        rawFiles,
        MAX_BATCH_PHOTOS
      );

      if (skippedCount > 0) {
        setLimitWarning(
          `Достигнут лимит ${MAX_BATCH_PHOTOS} фотографий: пропущено ${skippedCount} файлов.`
        );
      } else {
        setLimitWarning(null);
      }

      if (accepted.length === 0) return;

      invalidateZip();
      setIsLoadingFiles(true);

      // Process thumbnails strictly sequentially so adding 500 photos stays memory-safe
      const newItems: PhotoItem[] = [];
      let firstAddedId: string | null = null;

      for (let i = 0; i < accepted.length; i++) {
        const file = accepted[i];
        try {
          const meta = await createPhotoItemMetadata(file);
          const item: PhotoItem = {
            id: `${Date.now()}-${i}-${Math.random().toString(36).slice(2, 8)}`,
            file,
            name: file.name,
            size: file.size,
            mimeType: file.type || 'image/jpeg',
            width: meta.width,
            height: meta.height,
            thumbnailUrl: meta.thumbnailUrl,
            status: 'pending',
          };
          newItems.push(item);
          if (!firstAddedId) firstAddedId = item.id;

          // Flush incrementally in small batches of 12 so the user sees thumbnails right away
          if (newItems.length >= 12 || i === accepted.length - 1) {
            const batchSlice = newItems.splice(0, newItems.length);
            setPhotos((prev) => [...prev, ...batchSlice]);
            if (firstAddedId) {
              const idToSelect = firstAddedId;
              setSelectedPhotoId((current) => current ?? idToSelect);
            }
          }
        } catch {
          // Skip unreadable corrupted files cleanly without breaking the batch
        }
      }

      setAppliedToSeriesCount(null);
      setIsLoadingFiles(false);
    },
    [invalidateZip]
  );

  const handleLoadDemo = useCallback(async () => {
    setIsLoadingDemo(true);
    setLimitWarning(null);
    try {
      const files = await loadDemoPhotoFiles();
      await handleAddFiles(files);
    } catch {
      setLimitWarning('Не удалось загрузить демонстрационную серию.');
    } finally {
      setIsLoadingDemo(false);
    }
  }, [handleAddFiles]);

  const handleRemovePhoto = useCallback(
    (id: string) => {
      invalidateZip();
      setPhotos((prev) => {
        const idx = prev.findIndex((p) => p.id === id);
        if (idx === -1) return prev;
        URL.revokeObjectURL(prev[idx].thumbnailUrl);
        const next = prev.filter((p) => p.id !== id);
        setSelectedPhotoId((current) => {
          if (current !== id) return current;
          if (next.length === 0) return null;
          return next[Math.min(idx, next.length - 1)].id;
        });
        return next;
      });
      setAppliedToSeriesCount(null);
    },
    [invalidateZip]
  );

  const handleClearAll = useCallback(() => {
    invalidateZip();
    for (const p of photosRef.current) {
      URL.revokeObjectURL(p.thumbnailUrl);
    }
    setPhotos([]);
    setSelectedPhotoId(null);
    setCustomWallSample(null);
    setAppliedToSeriesCount(null);
    setLimitWarning(null);
  }, [invalidateZip]);

  const handleSettingsChange = useCallback(
    (next: CorrectionSettings) => {
      setSettings(next);
      setAppliedToSeriesCount(null);
      invalidateZip();
    },
    [invalidateZip]
  );

  const handleApplyToSeries = useCallback(() => {
    if (photos.length === 0) return;
    setPhotos((prev) =>
      prev.map((p) => ({
        ...p,
        status: 'pending',
        errorMessage: undefined,
      }))
    );
    setAppliedToSeriesCount(photos.length);
    invalidateZip();
  }, [photos.length, invalidateZip]);

  const handlePickWallPoint = useCallback(
    (normX: number, normY: number) => {
      if (!previewSource) return;
      const sample = samplePreviewWallAtNormalizedPoint(previewSource, normX, normY);
      setCustomWallSample(sample);
      setEyedropperActive(false);
      setAppliedToSeriesCount(null);
      invalidateZip();
    },
    [previewSource, invalidateZip]
  );

  const handleUploadReference = useCallback(
    async (file: File) => {
      if (!isSupportedImageFile(file)) return;
      setIsAnalyzingReference(true);
      try {
        const profile = await analyzeReferenceFile(file);
        setReferenceProfile((prev) => {
          if (prev) URL.revokeObjectURL(prev.previewUrl);
          return profile;
        });
        setCustomWallSample(null);
        setSettings(profile.recommendedSettings);
        setAppliedToSeriesCount(null);
        invalidateZip();
      } finally {
        setIsAnalyzingReference(false);
      }
    },
    [invalidateZip]
  );

  const handleUseCurrentAsReference = useCallback(() => {
    if (!selectedPhoto) return;
    void handleUploadReference(selectedPhoto.file);
  }, [selectedPhoto, handleUploadReference]);

  const handleApplyReferencePreset = useCallback(() => {
    if (!referenceProfile) return;
    setSettings({ ...referenceProfile.recommendedSettings });
    setCustomWallSample(null);
    setAppliedToSeriesCount(null);
    invalidateZip();
  }, [referenceProfile, invalidateZip]);

  const handleClearReference = useCallback(() => {
    setReferenceProfile((prev) => {
      if (prev) URL.revokeObjectURL(prev.previewUrl);
      return null;
    });
    setAppliedToSeriesCount(null);
    invalidateZip();
  }, [invalidateZip]);

  const handleStartExport = useCallback(async () => {
    if (photosRef.current.length === 0 || batchProgress.active) return;

    if (batchProgress.zipBlobUrl) {
      URL.revokeObjectURL(batchProgress.zipBlobUrl);
    }

    const controller = new AbortController();
    abortControllerRef.current = controller;

    // Reset statuses to pending before sequential run
    setPhotos((prev) => prev.map((p) => ({ ...p, status: 'pending', errorMessage: undefined })));

    const result = await processBatchToZip(
      photosRef.current,
      settings,
      exportSettings,
      customWallSample,
      referenceProfile?.wallSample ?? null,
      controller.signal,
      {
        onPhotoStatus: (id, status, errorMessage) => {
          setPhotos((prev) =>
            prev.map((p) => (p.id === id ? { ...p, status, errorMessage } : p))
          );
        },
        onProgress: (progress) => {
          setBatchProgress(progress);
        },
      }
    );

    if (result.phase === 'completed' && result.zipBlobUrl && result.zipFileName) {
      triggerBrowserDownload(result.zipBlobUrl, result.zipFileName);
    }
  }, [batchProgress.active, batchProgress.zipBlobUrl, settings, exportSettings, customWallSample, referenceProfile]);

  const handleCancelExport = useCallback(() => {
    abortControllerRef.current?.abort();
  }, []);

  const handleDownloadZip = useCallback(() => {
    if (batchProgress.zipBlobUrl && batchProgress.zipFileName) {
      triggerBrowserDownload(batchProgress.zipBlobUrl, batchProgress.zipFileName);
    }
  }, [batchProgress.zipBlobUrl, batchProgress.zipFileName]);

  return (
    <div id="top" className="min-h-screen lg:h-screen flex flex-col bg-[#111214] text-[#F4F5F7]">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        photoCount={photos.length}
        batchProgress={batchProgress}
        onStartExport={handleStartExport}
        onDownloadZip={handleDownloadZip}
      />

      {batchProgress.phase === 'completed' && batchProgress.zipBlobUrl && batchProgress.zipFileName && (
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 bg-[#1B2638] text-sm" role="status">
          <span>Архив готов: {batchProgress.processedCount} из {batchProgress.total} фото{batchProgress.failedCount > 0 ? ' · Ошибок: ' + batchProgress.failedCount : ''}</span>
          <a href={batchProgress.zipBlobUrl} download={batchProgress.zipFileName} className="rounded bg-blue-600 px-3 py-2 text-white" data-testid="ready-zip">Скачать готовый ZIP</a>
        </div>
      )}
      {batchProgress.phase === 'error' && <div role="alert" className="px-4 py-2 bg-red-950 text-red-200 text-sm">{batchProgress.errorMessage}</div>}
      {previewError && selectedPhoto && <div role="alert" className="px-4 py-2 bg-red-950 text-red-200 text-sm">{previewError}</div>}
      {activeTab === 'studio' ? (
        <main className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-y-auto lg:overflow-hidden">
          <PhotoQueueRail
            photos={photos}
            selectedPhotoId={selectedPhotoId}
            isLoadingFiles={isLoadingFiles}
            isBatchRunning={batchProgress.active}
            limitWarning={limitWarning}
            onSelectPhoto={setSelectedPhotoId}
            onAddFiles={handleAddFiles}
            onRemovePhoto={handleRemovePhoto}
            onClearAll={handleClearAll}
          />

          {selectedPhoto && !renderedPreview ? (
            <section className="flex-1 min-w-0 min-h-[380px] flex flex-col bg-[#0e1012]" data-testid="original-while-loading">
              <div className="px-4 py-3 border-b border-[#25272c] text-sm">Оригинал · {selectedPhoto.name}</div>
              <div className="relative flex-1 min-h-0 flex items-center justify-center p-4">
                {originalPreview?.id===selectedPhoto.id && <img src={originalPreview.url} alt="Исходная фотография" className="max-w-full max-h-[70vh] object-contain rounded" />}
                <div className="absolute bottom-5 left-4 right-4 rounded bg-[#181a1f]/95 p-3 text-sm" role="status">
                  {previewError ? 'Предпросмотр не обработан. Исходная фотография не изменена.' :
                    inferenceProgress?.phase==='download' ?
                      'Загрузка модели '+(inferenceProgress.kind==='walls'?'стен':'людей')+' · '+Math.round((inferenceProgress.loaded??0)/1048576)+' / '+(inferenceProgress.total?Math.round(inferenceProgress.total/1048576):'…')+' МБ' :
                    inferenceProgress?.phase==='initialize'?'Подготовка модели…':
                    inferenceProgress?.phase==='inference'?'Распознавание '+(inferenceProgress.kind==='walls'?'стен':'людей')+'…':'Подготовка фотографии…'}
                  {!previewError && inferenceProgress?.phase==='download' && !!inferenceProgress.total && <progress className="block w-full mt-2" value={inferenceProgress.loaded??0} max={inferenceProgress.total} />}
                  {!previewError && <div className="mt-1 text-xs text-gray-400">Первая загрузка модели может занять несколько минут. Фото не отправляются на сервер.</div>}
                </div>
              </div>
            </section>
          ) : (
          <BeforeAfterCanvas
            photo={selectedPhoto}
            photoIndex={selectedPhotoIndex}
            totalPhotos={photos.length}
            previewSource={previewSource}
            rendered={renderedPreview}
            isRendering={isRenderingPreview}
            isLoadingDemo={isLoadingDemo}
            previewMode={previewMode}
            onPreviewModeChange={setPreviewMode}
            eyedropperActive={eyedropperActive}
            onToggleEyedropper={() => setEyedropperActive((v) => !v)}
            customWallSample={customWallSample}
            onPickWallPoint={handlePickWallPoint}
            onClearWallSample={() => {
              setCustomWallSample(null);
              invalidateZip();
            }}
            onPrevPhoto={() => {
              if (selectedPhotoIndex > 0) {
                setSelectedPhotoId(photos[selectedPhotoIndex - 1].id);
              }
            }}
            onNextPhoto={() => {
              if (selectedPhotoIndex >= 0 && selectedPhotoIndex < photos.length - 1) {
                setSelectedPhotoId(photos[selectedPhotoIndex + 1].id);
              }
            }}
            onAddFiles={handleAddFiles}
            onLoadDemo={handleLoadDemo}
            stats={renderedPreview?.stats ?? null}
          />
          )}

          <InspectorPanel
            settings={settings}
            onSettingsChange={handleSettingsChange}
            appliedToSeriesCount={appliedToSeriesCount}
            onApplyToSeries={handleApplyToSeries}
            photoCount={photos.length}
            hasActivePhoto={Boolean(selectedPhoto)}
            referenceProfile={referenceProfile}
            isAnalyzingReference={isAnalyzingReference}
            onUploadReference={handleUploadReference}
            onUseCurrentAsReference={handleUseCurrentAsReference}
            onApplyReferencePreset={handleApplyReferencePreset}
            onClearReference={handleClearReference}
            exportSettings={exportSettings}
            onExportSettingsChange={(next) => {
              setExportSettings(next);
              invalidateZip();
            }}
            batchProgress={batchProgress}
            onStartExport={handleStartExport}
            onCancelExport={handleCancelExport}
            onDownloadZip={handleDownloadZip}
          />
        </main>
      ) : (
        <BatchGridView
          photos={photos}
          selectedPhotoId={selectedPhotoId}
          isBatchRunning={batchProgress.active}
          onOpenInStudio={(id) => {
            setSelectedPhotoId(id);
            setActiveTab('studio');
          }}
          onAddFiles={handleAddFiles}
          onRemovePhoto={handleRemovePhoto}
          onClearAll={handleClearAll}
          onLoadDemo={handleLoadDemo}
        />
      )}
    </div>
  );
}
