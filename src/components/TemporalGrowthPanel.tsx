import React, { useMemo, useRef, useState } from 'react';
import { Upload } from 'lucide-react';
import { runTemporalComparison } from '../dip/engine';
import {
  generateTemporalFollowupImageData,
  loadImageFileToImageData,
} from '../dip/samples';
import type {
  CalibrationConfig,
  FullInspectionResult,
  PipelineConfig,
} from '../dip/types';

interface TemporalGrowthPanelProps {
  baselineResult: FullInspectionResult;
  config: PipelineConfig;
  calConfig: CalibrationConfig;
}

export const TemporalGrowthPanel: React.FC<TemporalGrowthPanelProps> = ({
  baselineResult,
  config,
  calConfig,
}) => {
  const [t2Mode, setT2Mode] = useState<'synthetic' | 'upload'>('synthetic');
  const [uploadedT2, setUploadedT2] = useState<{ name: string; data: ImageData } | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const growth = useMemo(() => {
    const t2Data =
      t2Mode === 'upload' && uploadedT2
        ? uploadedT2.data
        : generateTemporalFollowupImageData(baselineResult.workingImageData);
    return runTemporalComparison(baselineResult, t2Data, config, calConfig);
  }, [baselineResult, t2Mode, uploadedT2, config, calConfig]);

  const handleT2File = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    try {
      const data = await loadImageFileToImageData(file);
      setUploadedT2({ name: file.name, data });
      setT2Mode('upload');
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Could not load follow-up image.');
    }
    e.target.value = '';
  };

  return (
    <div className="space-y-6">
      <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Temporal Growth Tracking (Baseline T1 → Follow-Up T2)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Aligns a follow-up inspection image onto the T1 metric frame to isolate newly formed crack area, width expansion, and emerging pre-crack darkening.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-900 rounded-md">
            <button
              type="button"
              onClick={() => setT2Mode('synthetic')}
              className={`px-3 py-1.5 text-xs font-medium rounded whitespace-nowrap ${
                t2Mode === 'synthetic'
                  ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              Synthetic T2 Growth Demo
            </button>
            <button
              type="button"
              onClick={() => {
                if (uploadedT2) setT2Mode('upload');
                else fileRef.current?.click();
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded whitespace-nowrap ${
                t2Mode === 'upload'
                  ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
              }`}
            >
              {uploadedT2 ? `Uploaded: ${uploadedT2.name}` : 'Upload T2 Image'}
            </button>
          </div>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 rounded-md whitespace-nowrap"
          >
            <Upload className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Load Follow-Up</span>
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="image/*"
            onChange={handleT2File}
            className="hidden"
          />
        </div>
      </div>

      {uploadError && (
        <div className="p-3 bg-rose-50 dark:bg-rose-950/60 border border-rose-200 dark:border-rose-800 rounded-md text-xs text-rose-800 dark:text-rose-200">
          {uploadError}
        </div>
      )}

      {/* Delta Metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">New Crack Pixels</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold tabular-nums text-rose-700 dark:text-rose-400">
              +{growth.newCrackPixels.toLocaleString()}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">px</span>
          </div>
        </div>
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Area Growth</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
              {growth.growthPercentArea >= 0 ? '+' : ''}
              {growth.growthPercentArea.toFixed(1)}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">%</span>
          </div>
        </div>
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Δ Arc Length</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
              {growth.deltaLengthCalibrated >= 0 ? '+' : ''}
              {growth.deltaLengthCalibrated.toFixed(1)}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">
              {growth.unit}
            </span>
          </div>
        </div>
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Δ Max Width</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
              {growth.deltaMaxWidthCalibrated >= 0 ? '+' : ''}
              {growth.deltaMaxWidthCalibrated.toFixed(2)}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">
              {growth.unit}
            </span>
          </div>
        </div>
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Precursor Darkening</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold tabular-nums text-amber-700 dark:text-amber-400">
              {growth.precursorPixels.toLocaleString()}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">px</span>
          </div>
        </div>
      </div>

      {/* 3-Column Visual Comparison */}
      <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
            T1 → T2 Comparison Frames
          </h3>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500 dark:text-slate-400">
            <span>Green: Stable Crack</span>
            <span aria-hidden="true">·</span>
            <span>Crimson: New Crack Growth</span>
            <span aria-hidden="true">·</span>
            <span>Amber: Pre-Crack Darkening</span>
          </div>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 p-5">
          <figure className="space-y-2">
            <div className="bg-slate-950 rounded border border-slate-200 dark:border-slate-800 overflow-hidden">
              <img
                src={growth.baselineDataUrl}
                alt="Baseline T1 surface"
                referrerPolicy="no-referrer"
                className="w-full h-auto block"
              />
            </div>
            <figcaption className="text-xs font-medium text-slate-700 dark:text-slate-300">
              Baseline (T1)
            </figcaption>
          </figure>
          <figure className="space-y-2">
            <div className="bg-slate-950 rounded border border-slate-200 dark:border-slate-800 overflow-hidden">
              <img
                src={growth.followupDataUrl}
                alt="Aligned follow-up T2 surface"
                referrerPolicy="no-referrer"
                className="w-full h-auto block"
              />
            </div>
            <figcaption className="text-xs font-medium text-slate-700 dark:text-slate-300">
              Aligned Follow-Up (T2)
            </figcaption>
          </figure>
          <figure className="space-y-2">
            <div className="bg-slate-950 rounded border border-slate-200 dark:border-slate-800 overflow-hidden">
              <img
                src={growth.growthOverlayDataUrl}
                alt="Temporal crack growth overlay"
                referrerPolicy="no-referrer"
                className="w-full h-auto block"
              />
            </div>
            <figcaption className="text-xs font-medium text-slate-700 dark:text-slate-300">
              Quantified Growth Overlay
            </figcaption>
          </figure>
        </div>
      </div>
    </div>
  );
};
