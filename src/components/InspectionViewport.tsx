import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Download,
  GripVertical,
  Moon,
  RotateCcw,
  Search,
  Sun,
  Upload,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { renderHighlightedOverlayCanvas } from '../dip/engine';
import type { FullInspectionResult, PipelineConfig, Point2D } from '../dip/types';

type ViewMode = 'split' | 'overlay' | 'original' | 'mask';

interface InspectionViewportProps {
  result: FullInspectionResult;
  config: PipelineConfig;
  selectedCrackId: number | null;
  onSelectCrackId: (id: number | null) => void;
  isPickingRuler: boolean;
  pendingRulerStart: Point2D | null;
  onCanvasPointPick: (pt: Point2D) => void;
  onDownloadPng: (dataUrl: string, suffix: string) => void;
  onDropImageFile: (file: File) => void;
  scanPulseKey: number;
  theme: 'dark' | 'light';
  onToggleTheme: () => void;
}

export const InspectionViewport: React.FC<InspectionViewportProps> = ({
  result,
  config,
  selectedCrackId,
  onSelectCrackId,
  isPickingRuler,
  pendingRulerStart,
  onCanvasPointPick,
  onDownloadPng,
  onDropImageFile,
  scanPulseKey,
  theme,
  onToggleTheme,
}) => {
  const [viewMode, setViewMode] = useState<ViewMode>('split');
  const [zoom, setZoom] = useState<number>(1);
  const [splitPos, setSplitPos] = useState<number>(48);
  const [isDraggingSplit, setIsDraggingSplit] = useState<boolean>(false);
  const [loupeEnabled, setLoupeEnabled] = useState<boolean>(false);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [probe, setProbe] = useState<{
    x: number;
    y: number;
    pctX: number;
    pctY: number;
    clientOffsetX: number;
    clientOffsetY: number;
    lum: number;
  } | null>(null);

  const stageRef = useRef<HTMLDivElement>(null);

  // Keyboard shortcut 'L' toggles the optical magnifier loupe
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLSelectElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.key === 'l' || e.key === 'L') {
        setLoupeEnabled((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const liveOverlayUrl = useMemo(() => {
    return renderHighlightedOverlayCanvas(
      result.workingImageData,
      result.maskBuffer,
      result.skeletonBuffer,
      result.summary,
      {
        showSkeleton: config.showSkeleton,
        showWidthLines: config.showWidthLines,
        showBboxes: config.showBboxes,
        highlightCrackId: selectedCrackId,
        majorCrackId: result.majorBrief.majorCrackId,
      }
    );
  }, [
    result,
    config.showSkeleton,
    config.showWidthLines,
    config.showBboxes,
    selectedCrackId,
  ]);

  const computeStageCoords = (clientX: number, clientY: number) => {
    const el = stageRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const relX = Math.max(0, Math.min(rect.width, clientX - rect.left));
    const relY = Math.max(0, Math.min(rect.height, clientY - rect.top));
    const pctX = (relX / rect.width) * 100;
    const pctY = (relY / rect.height) * 100;
    const x = Math.max(
      0,
      Math.min(result.workingWidth - 1, Math.round((relX / rect.width) * result.workingWidth))
    );
    const y = Math.max(
      0,
      Math.min(result.workingHeight - 1, Math.round((relY / rect.height) * result.workingHeight))
    );
    return { x, y, pctX, pctY, relX, relY, rectW: rect.width, rectH: rect.height };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const coords = computeStageCoords(e.clientX, e.clientY);
    if (!coords) return;

    if (isDraggingSplit && viewMode === 'split') {
      setSplitPos(Math.max(4, Math.min(96, Number(coords.pctX.toFixed(1)))));
    }

    const idx = (coords.y * result.workingWidth + coords.x) * 4;
    const d = result.workingImageData.data;
    const lum = Math.round(0.299 * d[idx] + 0.587 * d[idx + 1] + 0.114 * d[idx + 2]);
    setProbe({
      x: coords.x,
      y: coords.y,
      pctX: coords.pctX,
      pctY: coords.pctY,
      clientOffsetX: coords.relX,
      clientOffsetY: coords.relY,
      lum,
    });
  };

  const handlePointerUp = () => {
    setIsDraggingSplit(false);
  };

  const handleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (isDraggingSplit) return;
    const coords = computeStageCoords(e.clientX, e.clientY);
    if (!coords) return;
    if (isPickingRuler) {
      onCanvasPointPick({ x: coords.x, y: coords.y });
      return;
    }
    const hit = result.summary.regions.find(
      (r) =>
        coords.x >= r.bboxX1 - 8 &&
        coords.x <= r.bboxX2 + 8 &&
        coords.y >= r.bboxY1 - 8 &&
        coords.y <= r.bboxY2 + 8
    );
    onSelectCrackId(hit ? hit.crackId : null);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      onDropImageFile(file);
    }
  };

  const activeImageSrc =
    viewMode === 'original'
      ? result.visuals.originalDataUrl
      : viewMode === 'mask'
        ? result.visuals.maskDataUrl
        : liveOverlayUrl;

  const loupeImageSrc =
    viewMode === 'split' && probe
      ? probe.pctX < splitPos
        ? result.visuals.originalDataUrl
        : liveOverlayUrl
      : activeImageSrc;

  return (
    <section
      aria-label="Crack inspection viewport"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragOver(true);
      }}
      onDragLeave={() => setIsDragOver(false)}
      onDrop={handleDrop}
      className="relative bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden"
    >
      {/* Toolbar */}
      <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div
          role="group"
          aria-label="Viewport display mode"
          className="flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-900 rounded-md"
        >
          {(
            [
              ['split', 'Split Curtain'],
              ['overlay', 'Detected Overlay'],
              ['original', 'Original Wall'],
              ['mask', 'Binary Mask'],
            ] as Array<[ViewMode, string]>
          ).map(([mode, label]) => (
            <button
              key={mode}
              type="button"
              onClick={() => setViewMode(mode)}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                viewMode === mode
                  ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {/* Optical Magnifier Loupe Toggle */}
          <button
            type="button"
            onClick={() => setLoupeEnabled((v) => !v)}
            aria-pressed={loupeEnabled}
            className={`h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
              loupeEnabled
                ? 'bg-blue-700 dark:bg-sky-500 text-white dark:text-slate-950 border-blue-700 dark:border-sky-500'
                : 'bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800'
            }`}
          >
            <Search className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Optical Loupe</span>
          </button>

          {/* Zoom Controls */}
          <div className="inline-flex items-center border border-slate-200 dark:border-slate-700 rounded-md overflow-hidden bg-slate-50 dark:bg-slate-900">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
              aria-label="Zoom out"
              className="h-8 w-8 inline-flex items-center justify-center text-slate-600 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-800"
            >
              <ZoomOut className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
            <span className="px-2 text-xs font-mono tabular-nums text-slate-700 dark:text-slate-200">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
              aria-label="Zoom in"
              className="h-8 w-8 inline-flex items-center justify-center text-slate-600 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-800"
            >
              <ZoomIn className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
            {zoom > 1 && (
              <button
                type="button"
                onClick={() => setZoom(1)}
                aria-label="Reset zoom"
                className="h-8 w-8 inline-flex items-center justify-center border-l border-slate-200 dark:border-slate-700 text-slate-600 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-800"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            )}
          </div>

          <button
            type="button"
            onClick={() => onDownloadPng(liveOverlayUrl, 'overlay')}
            className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 rounded-md whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Save PNG</span>
          </button>

          {/* Studio Dark / Daylight Lab Switch */}
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark studio mode'}
            className="h-8 w-8 inline-flex items-center justify-center text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 rounded-md shrink-0"
          >
            {theme === 'dark' ? (
              <Sun className="w-3.5 h-3.5" aria-hidden="true" />
            ) : (
              <Moon className="w-3.5 h-3.5" aria-hidden="true" />
            )}
          </button>
        </div>
      </div>

      {/* Ruler picking instruction bar */}
      {isPickingRuler && (
        <div className="px-4 py-2 bg-sky-50 dark:bg-sky-950/60 border-b border-sky-200 dark:border-sky-800 text-xs text-sky-900 dark:text-sky-200">
          {pendingRulerStart
            ? `Point 1 set at (${pendingRulerStart.x}, ${pendingRulerStart.y}). Click Point 2 on your physical reference to calibrate μ.`
            : 'Ruler calibration active: click two endpoints along a known physical scale bar on the wall image.'}
        </div>
      )}

      {/* Main Optical Stage */}
      <div className="relative bg-[#06080D] overflow-auto max-h-[580px] flex items-center justify-center p-4 sm:p-6">
        <div
          ref={stageRef}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => {
            setProbe(null);
            setIsDraggingSplit(false);
          }}
          onClick={handleClick}
          style={{
            width: `${Math.round(zoom * 100)}%`,
            maxWidth: zoom === 1 ? '880px' : 'none',
          }}
          className="relative select-none cursor-crosshair shrink-0 rounded-sm overflow-hidden shadow-2xl ring-1 ring-white/10 touch-none"
        >
          {viewMode === 'split' ? (
            <div className="relative w-full">
              <img
                src={liveOverlayUrl}
                alt="Crack detection overlay"
                referrerPolicy="no-referrer"
                draggable={false}
                className="block w-full h-auto"
              />
              <div
                className="absolute inset-0 overflow-hidden pointer-events-none"
                style={{ clipPath: `inset(0 ${100 - splitPos}% 0 0)` }}
              >
                <img
                  src={result.visuals.originalDataUrl}
                  alt="Original wall surface"
                  referrerPolicy="no-referrer"
                  draggable={false}
                  className="block w-full h-auto"
                />
              </div>

              {/* Draggable Split Handle Curtain */}
              <div
                role="slider"
                tabIndex={0}
                aria-label="Drag to compare original wall and crack overlay"
                aria-valuemin={4}
                aria-valuemax={96}
                aria-valuenow={Math.round(splitPos)}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft') setSplitPos((p) => Math.max(4, p - 3));
                  if (e.key === 'ArrowRight') setSplitPos((p) => Math.min(96, p + 3));
                }}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  (e.currentTarget as HTMLDivElement).setPointerCapture(e.pointerId);
                  setIsDraggingSplit(true);
                }}
                style={{ left: `${splitPos}%` }}
                className="absolute top-0 bottom-0 -ml-4 w-8 flex items-center justify-center cursor-ew-resize z-20 group focus-visible:outline-none"
              >
                <div className="w-0.5 h-full bg-white/90 shadow-[0_0_12px_rgba(56,189,248,0.85)]" />
                <div className="absolute w-7 h-10 rounded-md bg-slate-950/90 border border-sky-400/80 text-sky-300 flex items-center justify-center shadow-lg transition-transform group-hover:scale-105">
                  <GripVertical className="w-3.5 h-3.5" aria-hidden="true" />
                </div>
              </div>

              <div className="absolute top-3 left-3 px-2.5 py-1 text-[11px] font-mono bg-slate-950/80 text-slate-100 rounded-sm pointer-events-none">
                Original Surface
              </div>
              <div className="absolute top-3 right-3 px-2.5 py-1 text-[11px] font-mono bg-slate-950/80 text-sky-300 rounded-sm pointer-events-none">
                Detected Overlay
              </div>
            </div>
          ) : (
            <img
              src={activeImageSrc}
              alt={`${result.imageName} — ${viewMode}`}
              referrerPolicy="no-referrer"
              draggable={false}
              className="block w-full h-auto"
            />
          )}

          {/* Animated Optical Scan Sweep */}
          <div
            key={scanPulseKey}
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 overflow-hidden z-10"
          >
            <div className="w-full h-24 bg-gradient-to-b from-transparent via-sky-400/25 to-sky-400/70 border-b border-sky-300/90 animate-scan-sweep" />
          </div>

          {/* 2.6x Precision Optical Magnifier Loupe */}
          {loupeEnabled && probe && !isDraggingSplit && (
            <div
              aria-hidden="true"
              style={{
                left: `${probe.clientOffsetX}px`,
                top: `${probe.clientOffsetY}px`,
                backgroundImage: `url(${loupeImageSrc})`,
                backgroundRepeat: 'no-repeat',
                backgroundSize: `${(stageRef.current?.clientWidth ?? 640) * 2.6}px ${
                  (stageRef.current?.clientHeight ?? 480) * 2.6
                }px`,
                backgroundPosition: `${-probe.clientOffsetX * 2.6 + 76}px ${
                  -probe.clientOffsetY * 2.6 + 76
                }px`,
              }}
              className="pointer-events-none absolute -ml-[76px] -mt-[76px] w-[152px] h-[152px] rounded-full border-2 border-sky-400 shadow-[0_12px_36px_rgba(0,0,0,0.7)] z-30 overflow-hidden bg-slate-950"
            >
              {/* Engraved Optical Reticle */}
              <div className="absolute inset-x-0 top-1/2 h-px bg-sky-400/45" />
              <div className="absolute inset-y-0 left-1/2 w-px bg-sky-400/45" />
              <div className="absolute top-1/2 left-1/2 w-3 h-3 -ml-1.5 -mt-1.5 rounded-full border border-sky-300/80" />
              <div className="absolute bottom-1.5 inset-x-0 text-center">
                <span className="px-1.5 py-0.5 text-[10px] font-mono tabular-nums bg-slate-950/85 text-sky-300 rounded-xs">
                  2.6× · L{probe.lum}
                </span>
              </div>
            </div>
          )}

          {/* Pending ruler first point marker */}
          {isPickingRuler && pendingRulerStart && (
            <div
              className="absolute w-3.5 h-3.5 -ml-[7px] -mt-[7px] rounded-full bg-sky-400 border-2 border-white pointer-events-none z-30"
              style={{
                left: `${(pendingRulerStart.x / result.workingWidth) * 100}%`,
                top: `${(pendingRulerStart.y / result.workingHeight) * 100}%`,
              }}
            />
          )}
        </div>

        {/* Floating Coordinate Crosshair HUD */}
        {probe && (
          <div className="absolute bottom-3 left-3 px-2.5 py-1 bg-slate-950/85 border border-slate-800 text-slate-100 text-xs font-mono tabular-nums rounded-sm pointer-events-none">
            X {probe.x} px · Y {probe.y} px · Lum {probe.lum}
          </div>
        )}

        {/* Drag-and-Drop Overlay */}
        {isDragOver && (
          <div className="absolute inset-0 z-40 bg-slate-950/85 backdrop-blur-xs flex flex-col items-center justify-center gap-2 border-2 border-dashed border-sky-400 m-3 rounded-lg pointer-events-none">
            <Upload className="w-8 h-8 text-sky-400" aria-hidden="true" />
            <p className="text-sm font-semibold text-white">Drop wall photograph to inspect</p>
            <p className="text-xs text-slate-400">PNG, JPG, WebP, BMP, or TIFF supported</p>
          </div>
        )}
      </div>

      {/* Clean Legend Footer */}
      <div className="px-4 py-2.5 bg-slate-50 dark:bg-[#0D111A] border-t border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500 dark:text-slate-400">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span>Crimson: Crack Mask</span>
          <span aria-hidden="true">·</span>
          <span>Yellow: Centerline</span>
          <span aria-hidden="true">·</span>
          <span>Green: Width Normals</span>
          <span aria-hidden="true">·</span>
          <span>Amber Frame: Major Crack</span>
          <span aria-hidden="true">·</span>
          <span>Press L for Optical Loupe</span>
        </div>
        <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
          {result.workingWidth}×{result.workingHeight} px · {result.processingMs} ms
        </span>
      </div>
    </section>
  );
};
