import React, { useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Crosshair,
  Play,
  SlidersHorizontal,
  Upload,
} from 'lucide-react';
import { WALL_SAMPLES, type SampleId } from '../dip/samples';
import type {
  CalibrationConfig,
  CalibrationInfo,
  CalibrationMode,
  DetectorMethod,
  PipelineConfig,
  SurfacePreset,
} from '../dip/types';

interface ControlSidebarProps {
  sourceMode: 'sample' | 'upload';
  selectedSample: SampleId;
  uploadedFileName: string | null;
  onSelectSample: (id: SampleId) => void;
  onTriggerUpload: () => void;
  config: PipelineConfig;
  onChangeConfig: (next: PipelineConfig) => void;
  onSelectPreset: (preset: SurfacePreset) => void;
  calConfig: CalibrationConfig;
  calInfo: CalibrationInfo;
  onChangeCalConfig: (next: CalibrationConfig) => void;
  isPickingRuler: boolean;
  onTogglePickRuler: () => void;
  onRunDetection: () => void;
  isRunning: boolean;
  imageWidth: number;
  imageHeight: number;
}

const SURFACE_PRESETS: SurfacePreset[] = [
  'General',
  'Concrete',
  'Building Wall / Plaster',
  'Road / Asphalt',
  'Structural (Beam/Column/Bridge)',
];

const CAL_MODES: Array<{ value: CalibrationMode; label: string }> = [
  { value: 'paper_default', label: 'Paper Default (0.92 mm/px)' },
  { value: 'uncalibrated', label: 'Uncalibrated (Pixels)' },
  { value: 'manual_scale', label: 'Manual Scale (mm/px)' },
  { value: 'ruler_points', label: '2-Point Ruler Calibration' },
  { value: 'perspective_quad', label: '4-Point Perspective Rectification' },
];

export const ControlSidebar: React.FC<ControlSidebarProps> = ({
  sourceMode,
  selectedSample,
  uploadedFileName,
  onSelectSample,
  onTriggerUpload,
  config,
  onChangeConfig,
  onSelectPreset,
  calConfig,
  calInfo,
  onChangeCalConfig,
  isPickingRuler,
  onTogglePickRuler,
  onRunDetection,
  isRunning,
  imageWidth,
  imageHeight,
}) => {
  const [tuningOpen, setTuningOpen] = useState(false);

  const activeSampleMeta = WALL_SAMPLES.find((s) => s.id === selectedSample);

  const setMethod = (detectorMethod: DetectorMethod) =>
    onChangeConfig({ ...config, detectorMethod });

  return (
    <aside className="w-full lg:w-[320px] shrink-0 bg-white dark:bg-[#0D111A] border-b lg:border-b-0 lg:border-r border-slate-200 dark:border-slate-800 flex flex-col">
      <div className="p-5 space-y-6 flex-1 overflow-y-auto">
        {/* 1. Surface Input */}
        <section aria-labelledby="section-input">
          <div className="flex items-center justify-between mb-3">
            <h2
              id="section-input"
              className="text-sm font-semibold text-slate-900 dark:text-slate-100"
            >
              1. Wall Surface Input
            </h2>
            <span className="text-xs font-mono tabular-nums text-slate-500 dark:text-slate-400">
              {imageWidth} × {imageHeight}
            </span>
          </div>

          <div className="space-y-2.5">
            <label className="block">
              <span className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
                Active Sample Surface
              </span>
              <select
                value={selectedSample}
                onChange={(e) => onSelectSample(e.target.value as SampleId)}
                className="w-full h-10 px-3 text-sm bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-sky-500"
              >
                <optgroup label="Real Architectural Wall Photos">
                  {WALL_SAMPLES.filter((s) => s.kind === 'photo').map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.title}
                    </option>
                  ))}
                </optgroup>
                <optgroup label="Synthetic Validation Benchmarks">
                  {WALL_SAMPLES.filter((s) => s.kind === 'synthetic').map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.title}
                    </option>
                  ))}
                </optgroup>
              </select>
            </label>

            {sourceMode === 'sample' && activeSampleMeta && (
              <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                {activeSampleMeta.description}
              </p>
            )}

            <button
              type="button"
              onClick={onTriggerUpload}
              className="w-full h-10 px-3 inline-flex items-center justify-center gap-2 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-300 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap"
            >
              <Upload className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span className="truncate">
                {sourceMode === 'upload' && uploadedFileName
                  ? `Active Upload: ${uploadedFileName}`
                  : 'Upload Wall Photo (or Drop on Canvas)'}
              </span>
            </button>
          </div>
        </section>

        <hr className="border-slate-200 dark:border-slate-800" />

        {/* 2. Detection Pipeline */}
        <section aria-labelledby="section-detector">
          <h2
            id="section-detector"
            className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-3"
          >
            2. Detection Technique
          </h2>

          <div
            role="group"
            aria-label="Traditional DIP Method"
            className="grid grid-cols-2 gap-1 p-1 bg-slate-100 dark:bg-slate-900 rounded-md mb-3"
          >
            <button
              type="button"
              onClick={() => setMethod('blackhat')}
              className={`h-8 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap truncate ${
                config.detectorMethod === 'blackhat'
                  ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              Black-Hat + Frangi
            </button>
            <button
              type="button"
              onClick={() => setMethod('steger')}
              className={`h-8 px-2 text-xs font-medium rounded transition-colors whitespace-nowrap truncate ${
                config.detectorMethod === 'steger'
                  ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              Steger Valley
            </button>
          </div>

          <label className="block mb-3">
            <span className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1">
              Surface Material Preset
            </span>
            <select
              value={config.surfacePreset}
              onChange={(e) => onSelectPreset(e.target.value as SurfacePreset)}
              className="w-full h-10 px-3 text-sm bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-sky-500"
            >
              {SURFACE_PRESETS.map((p) => (
                <option key={p} value={p}>
                  {p}
                </option>
              ))}
            </select>
          </label>

          {/* Collapsible Tuning */}
          <button
            type="button"
            onClick={() => setTuningOpen((v) => !v)}
            className="w-full flex items-center justify-between py-2 text-xs font-medium text-slate-700 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white"
          >
            <span className="inline-flex items-center gap-1.5">
              <SlidersHorizontal
                className="w-3.5 h-3.5 text-slate-500 dark:text-slate-400"
                aria-hidden="true"
              />
              <span>Pipeline Thresholds &amp; Filters</span>
            </span>
            {tuningOpen ? (
              <ChevronDown className="w-4 h-4 text-slate-500" aria-hidden="true" />
            ) : (
              <ChevronRight className="w-4 h-4 text-slate-500" aria-hidden="true" />
            )}
          </button>

          {tuningOpen && (
            <div className="pt-2 pb-1 space-y-3.5 border-t border-slate-100 dark:border-slate-800">
              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor="min-contrast" className="text-slate-600 dark:text-slate-400">
                    Min Crack Contrast
                  </label>
                  <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100">
                    {config.minCrackContrast.toFixed(0)}
                  </span>
                </div>
                <input
                  id="min-contrast"
                  type="range"
                  min={8}
                  max={55}
                  step={1}
                  value={config.minCrackContrast}
                  onChange={(e) =>
                    onChangeConfig({ ...config, minCrackContrast: Number(e.target.value) })
                  }
                  className="w-full accent-blue-700 dark:accent-sky-400"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor="min-area" className="text-slate-600 dark:text-slate-400">
                    Min Crack Area
                  </label>
                  <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100">
                    {config.minCrackArea} px
                  </span>
                </div>
                <input
                  id="min-area"
                  type="range"
                  min={12}
                  max={220}
                  step={4}
                  value={config.minCrackArea}
                  onChange={(e) =>
                    onChangeConfig({ ...config, minCrackArea: Number(e.target.value) })
                  }
                  className="w-full accent-blue-700 dark:accent-sky-400"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor="clahe-clip" className="text-slate-600 dark:text-slate-400">
                    CLAHE Clip Limit
                  </label>
                  <span className="font-mono tabular-nums text-slate-900 dark:text-slate-100">
                    {config.claheClipLimit.toFixed(1)}
                  </span>
                </div>
                <input
                  id="clahe-clip"
                  type="range"
                  min={1.0}
                  max={4.5}
                  step={0.1}
                  value={config.claheClipLimit}
                  onChange={(e) =>
                    onChangeConfig({ ...config, claheClipLimit: Number(e.target.value) })
                  }
                  className="w-full accent-blue-700 dark:accent-sky-400"
                />
              </div>

              <div className="space-y-2 pt-1">
                {(
                  [
                    ['normalizeIllumination', 'Illumination Normalization'],
                    ['useChromaticStainVeto', 'Chromatic Stain / Rust Veto'],
                    ['suppressSoftShadows', 'Cast Shadow Sharpness Gate'],
                    ['filterRoundBlobs', 'Reject Round Stains & Blobs'],
                  ] as const
                ).map(([key, label]) => (
                  <label
                    key={key}
                    className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer"
                  >
                    <input
                      type="checkbox"
                      checked={config[key]}
                      onChange={(e) => onChangeConfig({ ...config, [key]: e.target.checked })}
                      className="rounded border-slate-300 dark:border-slate-700 accent-blue-700 dark:accent-sky-400"
                    />
                    <span>{label}</span>
                  </label>
                ))}
              </div>

              <div className="pt-1">
                <span className="block text-xs font-medium text-slate-600 dark:text-slate-400 mb-1.5">
                  Skeletonization Mode
                </span>
                <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 dark:bg-slate-900 rounded-md">
                  <button
                    type="button"
                    onClick={() => onChangeConfig({ ...config, skeletonMethod: 'refined' })}
                    className={`h-7 px-2 text-xs font-medium rounded whitespace-nowrap ${
                      config.skeletonMethod === 'refined'
                        ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    Refined 1-px
                  </button>
                  <button
                    type="button"
                    onClick={() => onChangeConfig({ ...config, skeletonMethod: 'lantuejoul' })}
                    className={`h-7 px-2 text-xs font-medium rounded whitespace-nowrap ${
                      config.skeletonMethod === 'lantuejoul'
                        ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                        : 'text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    Lantuéjoul
                  </button>
                </div>
              </div>
            </div>
          )}
        </section>

        <hr className="border-slate-200 dark:border-slate-800" />

        {/* 3. Spatial Calibration */}
        <section aria-labelledby="section-cal">
          <div className="flex items-center justify-between mb-3">
            <h2
              id="section-cal"
              className="text-sm font-semibold text-slate-900 dark:text-slate-100"
            >
              3. Spatial Calibration
            </h2>
            <span className="text-xs font-mono tabular-nums text-sky-700 dark:text-sky-400">
              μ = {calInfo.scale.toFixed(3)} {calInfo.lengthUnit}/px
            </span>
          </div>

          <select
            aria-label="Calibration Mode"
            value={calConfig.mode}
            onChange={(e) =>
              onChangeCalConfig({ ...calConfig, mode: e.target.value as CalibrationMode })
            }
            className="w-full h-10 px-3 text-sm bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-sky-500"
          >
            {CAL_MODES.map((m) => (
              <option key={m.value} value={m.value}>
                {m.label}
              </option>
            ))}
          </select>

          {calConfig.mode === 'manual_scale' && (
            <label className="block mt-2.5">
              <span className="block text-xs text-slate-600 dark:text-slate-400 mb-1">
                Scale Factor μ (mm per pixel)
              </span>
              <input
                type="number"
                step={0.01}
                min={0.001}
                max={100}
                value={calConfig.manualMu}
                onChange={(e) =>
                  onChangeCalConfig({ ...calConfig, manualMu: Number(e.target.value) || 0.01 })
                }
                className="w-full h-9 px-3 text-sm font-mono tabular-nums bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-900 dark:text-slate-100"
              />
            </label>
          )}

          {calConfig.mode === 'ruler_points' && (
            <div className="mt-3 space-y-2.5">
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <span className="block text-xs text-slate-500 dark:text-slate-400">P1 (X, Y)</span>
                  <span className="block mt-0.5 text-xs font-mono tabular-nums text-slate-800 dark:text-slate-200">
                    ({Math.round(calConfig.rulerP1.x)}, {Math.round(calConfig.rulerP1.y)})
                  </span>
                </div>
                <div>
                  <span className="block text-xs text-slate-500 dark:text-slate-400">P2 (X, Y)</span>
                  <span className="block mt-0.5 text-xs font-mono tabular-nums text-slate-800 dark:text-slate-200">
                    ({Math.round(calConfig.rulerP2.x)}, {Math.round(calConfig.rulerP2.y)})
                  </span>
                </div>
              </div>
              <label className="block">
                <span className="block text-xs text-slate-600 dark:text-slate-400 mb-1">
                  Known Ruler Length (mm)
                </span>
                <input
                  type="number"
                  min={1}
                  max={10000}
                  step={1}
                  value={calConfig.rulerDistanceMm}
                  onChange={(e) =>
                    onChangeCalConfig({
                      ...calConfig,
                      rulerDistanceMm: Math.max(0.1, Number(e.target.value) || 100),
                    })
                  }
                  className="w-full h-9 px-3 text-sm font-mono tabular-nums bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-900 dark:text-slate-100"
                />
              </label>
              <button
                type="button"
                onClick={onTogglePickRuler}
                className={`w-full h-9 px-3 inline-flex items-center justify-center gap-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                  isPickingRuler
                    ? 'bg-blue-700 dark:bg-sky-500 text-white dark:text-slate-950 border-blue-700 dark:border-sky-500'
                    : 'bg-slate-50 dark:bg-slate-900 text-slate-700 dark:text-slate-200 border-slate-300 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800'
                }`}
              >
                <Crosshair className="w-3.5 h-3.5" aria-hidden="true" />
                <span>
                  {isPickingRuler ? 'Click 2 Points on Canvas…' : 'Pick Ruler Points on Canvas'}
                </span>
              </button>
            </div>
          )}

          {calConfig.mode === 'perspective_quad' && (
            <div className="mt-3 space-y-2">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Physical dimensions of coplanar reference card:
              </p>
              <div className="grid grid-cols-2 gap-2">
                <label className="block">
                  <span className="block text-xs text-slate-600 dark:text-slate-400 mb-1">
                    Width (mm)
                  </span>
                  <input
                    type="number"
                    min={10}
                    max={5000}
                    value={calConfig.quadWidthMm}
                    onChange={(e) =>
                      onChangeCalConfig({
                        ...calConfig,
                        quadWidthMm: Math.max(1, Number(e.target.value) || 210),
                      })
                    }
                    className="w-full h-9 px-2.5 text-xs font-mono tabular-nums bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-900 dark:text-slate-100"
                  />
                </label>
                <label className="block">
                  <span className="block text-xs text-slate-600 dark:text-slate-400 mb-1">
                    Height (mm)
                  </span>
                  <input
                    type="number"
                    min={10}
                    max={5000}
                    value={calConfig.quadHeightMm}
                    onChange={(e) =>
                      onChangeCalConfig({
                        ...calConfig,
                        quadHeightMm: Math.max(1, Number(e.target.value) || 297),
                      })
                    }
                    className="w-full h-9 px-2.5 text-xs font-mono tabular-nums bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 rounded-md text-slate-900 dark:text-slate-100"
                  />
                </label>
              </div>
            </div>
          )}
        </section>

        <hr className="border-slate-200 dark:border-slate-800" />

        {/* 4. Overlay Display */}
        <section aria-labelledby="section-overlay">
          <h2
            id="section-overlay"
            className="text-sm font-semibold text-slate-900 dark:text-slate-100 mb-2.5"
          >
            4. Measurement Overlays
          </h2>
          <div className="space-y-2">
            {(
              [
                ['showSkeleton', 'Skeleton Centerline (Eqs. 16–18)'],
                ['showWidthLines', 'Perpendicular Width Normals (Eq. 19)'],
                ['showBboxes', 'Circumscribed Bounding Boxes (Eq. 22)'],
              ] as const
            ).map(([key, label]) => (
              <label
                key={key}
                className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 cursor-pointer"
              >
                <input
                  type="checkbox"
                  checked={config[key]}
                  onChange={(e) => onChangeConfig({ ...config, [key]: e.target.checked })}
                  className="rounded border-slate-300 dark:border-slate-700 accent-blue-700 dark:accent-sky-400"
                />
                <span>{label}</span>
              </label>
            ))}
          </div>
        </section>
      </div>

      {/* Anchored Execution Bar */}
      <div className="p-4 border-t border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-[#090C12]">
        <button
          type="button"
          onClick={onRunDetection}
          disabled={isRunning}
          className="w-full h-10 px-4 inline-flex items-center justify-center gap-2 text-sm font-medium text-white dark:text-slate-950 bg-slate-900 hover:bg-slate-800 dark:bg-sky-400 dark:hover:bg-sky-300 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
        >
          <Play className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>{isRunning ? 'Scanning Surface…' : 'Run Detection Scan'}</span>
        </button>
      </div>
    </aside>
  );
};
