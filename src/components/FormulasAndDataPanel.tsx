import React from 'react';
import { Download, FileSpreadsheet } from 'lucide-react';
import type { FullInspectionResult } from '../dip/types';

interface FormulasAndDataPanelProps {
  result: FullInspectionResult;
  onSelectCrackRow: (crackId: number) => void;
  onExportCsv: () => void;
  onDownloadPng: (dataUrl: string, suffix: string) => void;
}

export const FormulasAndDataPanel: React.FC<FormulasAndDataPanelProps> = ({
  result,
  onSelectCrackRow,
  onExportCsv,
  onDownloadPng,
}) => {
  const { summary, majorBrief, visuals } = result;
  const unit = summary.calibration.lengthUnit;
  const areaUnit = summary.calibration.areaUnit;
  const mu = summary.calibration.scale;
  const [x1, x2, y1, y2] = summary.overallBbox;

  return (
    <div className="space-y-6">
      {/* Per-Crack Measurement Table + Exports */}
      <section className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Per-Crack Geometric Measurements
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Click any detected region row to highlight it on the inspection canvas.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onExportCsv}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-white dark:text-slate-950 bg-blue-700 hover:bg-blue-800 dark:bg-sky-400 dark:hover:bg-sky-300 rounded-md whitespace-nowrap"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export CSV Report</span>
            </button>
            <button
              type="button"
              onClick={() => onDownloadPng(visuals.overlayDataUrl, 'overlay')}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 rounded-md whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Overlay PNG</span>
            </button>
            <button
              type="button"
              onClick={() => onDownloadPng(visuals.maskDataUrl, 'mask')}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 hover:bg-slate-50 dark:hover:bg-slate-800 rounded-md whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Mask PNG</span>
            </button>
          </div>
        </div>

        {summary.regions.length === 0 ? (
          <p className="p-6 text-sm text-slate-500 dark:text-slate-400">
            No confirmed cracks detected on the current image.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 dark:bg-slate-900/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Crack</th>
                  <th className="px-4 py-2.5 font-medium">Type</th>
                  <th className="px-4 py-2.5 font-medium">Severity</th>
                  <th className="px-4 py-2.5 font-medium text-right">Arc Length ({unit})</th>
                  <th className="px-4 py-2.5 font-medium text-right">Avg Width ({unit})</th>
                  <th className="px-4 py-2.5 font-medium text-right">Max Width ({unit})</th>
                  <th className="px-4 py-2.5 font-medium text-right">Area ({areaUnit})</th>
                  <th className="px-4 py-2.5 font-medium text-right">Mesh S ({areaUnit})</th>
                  <th className="px-4 py-2.5 font-medium text-right">Junctions</th>
                  <th className="px-4 py-2.5 font-medium text-right">Risk Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 font-mono tabular-nums">
                {summary.regions.map((r) => {
                  const isMajor = r.crackId === majorBrief.majorCrackId;
                  return (
                    <tr
                      key={r.crackId}
                      onClick={() => onSelectCrackRow(r.crackId)}
                      className={`cursor-pointer transition-colors ${
                        isMajor
                          ? 'bg-sky-50/60 dark:bg-sky-950/35 hover:bg-sky-50 dark:hover:bg-sky-950/60'
                          : 'hover:bg-slate-50 dark:hover:bg-slate-900/50'
                      }`}
                    >
                      <td className="px-4 py-2.5 font-semibold text-slate-900 dark:text-white whitespace-nowrap">
                        #{r.crackId}
                        {isMajor && (
                          <span className="ml-2 font-sans text-[11px] font-semibold text-blue-700 dark:text-sky-400">
                            Major
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 font-sans text-slate-700 dark:text-slate-300 capitalize">
                        {r.crackType}
                      </td>
                      <td className="px-4 py-2.5 font-sans font-medium text-slate-800 dark:text-slate-200">
                        {r.severityBand}
                      </td>
                      <td className="px-4 py-2.5 text-right text-slate-800 dark:text-slate-200">
                        {r.euclideanLengthCalibrated.toFixed(2)}
                      </td>
                      <td className="px-4 py-2.5 text-right text-slate-800 dark:text-slate-200">
                        {r.avgWidthCalibrated.toFixed(2)}
                      </td>
                      <td className="px-4 py-2.5 text-right text-slate-900 dark:text-white font-semibold">
                        {r.maxWidthCalibrated.toFixed(2)}
                      </td>
                      <td className="px-4 py-2.5 text-right text-slate-700 dark:text-slate-300">
                        {r.actualAreaCalibrated.toFixed(1)}
                      </td>
                      <td className="px-4 py-2.5 text-right text-slate-700 dark:text-slate-300">
                        {r.meshAreaCalibrated.toFixed(1)}
                      </td>
                      <td className="px-4 py-2.5 text-right text-slate-700 dark:text-slate-300">
                        {r.junctionCount}
                      </td>
                      <td className="px-4 py-2.5 text-right font-semibold text-slate-900 dark:text-sky-300">
                        {r.developmentRiskScore.toFixed(0)} · {r.developmentRiskLevel}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Liu (2022) Live Mathematical Formulas */}
      <section className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Live Mathematical Formulas — Liu (2022), Eqs. (16)–(22)
          </h2>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 divide-y md:divide-y-0 md:gap-px bg-slate-200 dark:bg-slate-800">
          <div className="bg-white dark:bg-[#111622] p-5 space-y-2">
            <h3 className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              1. Morphological Skeletonization — Eqs. (16)–(18)
            </h3>
            <p className="text-xs font-mono text-slate-800 dark:text-sky-300">
              S(A) = ⋃ S_k(A),  S_k(A) = (A ⊖ kB) − ((A ⊖ kB) ∘ B)
            </p>
            <p className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
              Max erosion K = {summary.skeletonIterationsK} · Refined skeleton l ={' '}
              {summary.totalSkeletonPixelsL} px
            </p>
          </div>

          <div className="bg-white dark:bg-[#111622] p-5 space-y-2">
            <h3 className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              2. Linear &amp; Arc Length
            </h3>
            <p className="text-xs font-mono text-slate-800 dark:text-sky-300">L = μ · l</p>
            <p className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
              μ = {mu.toFixed(4)} {unit}/px → L = {summary.totalLengthCalibrated.toFixed(2)}{' '}
              {unit} (Arc: {summary.totalEuclideanLengthCalibrated.toFixed(2)} {unit})
            </p>
          </div>

          <div className="bg-white dark:bg-[#111622] p-5 space-y-2">
            <h3 className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              3. Perpendicular Normal Width — Eqs. (19)–(20)
            </h3>
            <p className="text-xs font-mono text-slate-800 dark:text-sky-300">
              d = √((x₁ − x₂)² + (y₁ − y₂)²)
            </p>
            <p className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
              n = {summary.widthSamples.length} normals · d_min ={' '}
              {summary.minWidthCalibrated.toFixed(2)} {unit} · d_max ={' '}
              {summary.maxWidthCalibrated.toFixed(2)} {unit}
            </p>
          </div>

          <div className="bg-white dark:bg-[#111622] p-5 space-y-2">
            <h3 className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              4. Pixel Footprint &amp; Average Width — Eq. (21)
            </h3>
            <p className="text-xs font-mono text-slate-800 dark:text-sky-300">
              E = ∑ f(x, y),  d_avg = μ · (E / l)
            </p>
            <p className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
              E = {summary.totalPixelCountE.toLocaleString()} px → d_avg ={' '}
              {summary.avgWidthCalibrated.toFixed(2)} {unit}
            </p>
          </div>

          <div className="bg-white dark:bg-[#111622] p-5 space-y-2">
            <h3 className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              5. Circumscribed Mesh Area — Eq. (22)
            </h3>
            <p className="text-xs font-mono text-slate-800 dark:text-sky-300">
              S = μ² · (X₂ − X₁) × (Y₂ − Y₁)
            </p>
            <p className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
              Bounds ({x1},{y1})–({x2},{y2}) → S = {summary.overallMeshAreaCalibrated.toFixed(1)}{' '}
              {areaUnit}
            </p>
          </div>

          <div className="bg-white dark:bg-[#111622] p-5 space-y-2">
            <h3 className="text-xs font-semibold text-slate-500 dark:text-slate-400">
              6. Surface Crack Rate
            </h3>
            <p className="text-xs font-mono text-slate-800 dark:text-sky-300">
              C_K = (E / (M × N)) × 100%
            </p>
            <p className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-400">
              {summary.imageWidth}×{summary.imageHeight} frame → C_K ={' '}
              {summary.crackRatePercent.toFixed(3)}%
            </p>
          </div>
        </div>
      </section>

      {/* Intermediate DIP Pipeline Stages */}
      <section className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Traditional DIP Pipeline Stages
          </h2>
        </div>
        <div className="grid grid-cols-2 lg:grid-cols-3 gap-5 p-5">
          {(
            [
              ['Grayscale Luminance', visuals.grayDataUrl],
              ['Illumination Normalized', visuals.illuminationDataUrl],
              ['CLAHE Enhanced', visuals.enhancedDataUrl],
              ['Multiscale Valley Response', visuals.responseMapDataUrl],
              ['Lantuéjoul Skeleton (Eqs. 16–18)', visuals.lantuejoulSkeletonDataUrl],
              ['Active Refined Skeleton', visuals.activeSkeletonDataUrl],
            ] as Array<[string, string]>
          ).map(([title, src]) => (
            <figure key={title} className="space-y-1.5">
              <div className="bg-slate-950 rounded border border-slate-200 dark:border-slate-800 overflow-hidden">
                <img
                  src={src}
                  alt={title}
                  referrerPolicy="no-referrer"
                  className="w-full h-auto block"
                />
              </div>
              <figcaption className="text-xs font-medium text-slate-700 dark:text-slate-300">
                {title}
              </figcaption>
            </figure>
          ))}
        </div>
      </section>
    </div>
  );
};
