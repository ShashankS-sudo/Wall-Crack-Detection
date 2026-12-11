import React from 'react';
import type { FullInspectionResult } from '../dip/types';

interface PotentialRiskPanelProps {
  result: FullInspectionResult;
}

export const PotentialRiskPanel: React.FC<PotentialRiskPanelProps> = ({ result }) => {
  const { summary, incipient, trajectories, coalescenceAlerts, visuals } = result;
  const unit = summary.calibration.lengthUnit;

  return (
    <div className="space-y-6">
      {/* KPI Row */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Overall Development Risk</div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
              {Math.round(summary.developmentRiskScore)}
            </span>
            <span className="text-xs font-mono text-slate-500 dark:text-slate-400">
              / 100 · {summary.developmentRiskLevel}
            </span>
          </div>
        </div>
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Proto-Crack Pixels</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
              {incipient.protoCrackPixelCount.toLocaleString()}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">px</span>
          </div>
        </div>
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Surface Crazing Zone</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
              {incipient.crazingZonePercent.toFixed(2)}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">%</span>
          </div>
        </div>
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Active Tip Extensions</div>
          <div className="mt-1 flex items-baseline">
            <span className="text-2xl font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
              {trajectories.length}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">paths</span>
          </div>
        </div>
        <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4">
          <div className="text-xs text-slate-500 dark:text-slate-400">Coalescence Alerts</div>
          <div className="mt-1 flex items-baseline">
            <span
              className={`text-2xl font-mono font-semibold tabular-nums ${
                coalescenceAlerts.length > 0
                  ? 'text-rose-700 dark:text-rose-400'
                  : 'text-slate-900 dark:text-white'
              }`}
            >
              {coalescenceAlerts.length}
            </span>
            <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">pairs</span>
          </div>
        </div>
      </div>

      {/* 3-Column Visual Diagnostic Maps */}
      <div className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Precursor, Propagation &amp; Coalescence Maps
          </h2>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500 dark:text-slate-400">
            <span>Crimson: Confirmed</span>
            <span aria-hidden="true">·</span>
            <span>Amber: Proto-Cracks</span>
            <span aria-hidden="true">·</span>
            <span>Magenta: Spalling Halo</span>
            <span aria-hidden="true">·</span>
            <span>Cyan: Forward Cones</span>
            <span aria-hidden="true">·</span>
            <span>Gold: Coalescence</span>
          </div>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5 p-5">
          <figure className="space-y-2">
            <div className="bg-slate-950 rounded border border-slate-200 dark:border-slate-800 overflow-hidden">
              <img
                src={visuals.devOverlayDataUrl}
                alt="Potential crack development composite overlay"
                referrerPolicy="no-referrer"
                className="w-full h-auto block"
              />
            </div>
            <figcaption className="text-xs font-medium text-slate-700 dark:text-slate-300">
              Potential Crack Development Overlay
            </figcaption>
          </figure>
          <figure className="space-y-2">
            <div className="bg-slate-950 rounded border border-slate-200 dark:border-slate-800 overflow-hidden">
              <img
                src={visuals.protoHeatmapDataUrl}
                alt="Incipient proto-crack heatmap"
                referrerPolicy="no-referrer"
                className="w-full h-auto block"
              />
            </div>
            <figcaption className="text-xs font-medium text-slate-700 dark:text-slate-300">
              Incipient Proto-Crack Heatmap (Structure Tensor + Fine Valley)
            </figcaption>
          </figure>
          <figure className="space-y-2">
            <div className="bg-slate-950 rounded border border-slate-200 dark:border-slate-800 overflow-hidden">
              <img
                src={visuals.crazingMapDataUrl}
                alt="Surface crazing density map"
                referrerPolicy="no-referrer"
                className="w-full h-auto block"
              />
            </div>
            <figcaption className="text-xs font-medium text-slate-700 dark:text-slate-300">
              Surface Micro-Fissure Crazing Density
            </figcaption>
          </figure>
        </div>
      </div>

      {/* Coalescence Risk Table & Propagation Trajectories */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <section className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Coalescence Risk Alerts
            </h3>
          </div>
          {coalescenceAlerts.length === 0 ? (
            <p className="p-5 text-sm text-slate-500 dark:text-slate-400">
              No approaching crack tips or inter-crack coalescence hazards detected within the forward horizon.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 dark:bg-slate-900/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Crack Pair</th>
                    <th className="px-4 py-2.5 font-medium">Bridge Gap</th>
                    <th className="px-4 py-2.5 font-medium">Precursor Score</th>
                    <th className="px-4 py-2.5 font-medium text-right">Merge Risk</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 font-mono tabular-nums">
                  {coalescenceAlerts.map((a, idx) => (
                    <tr
                      key={`${a.crackIdA}-${a.crackIdB}-${idx}`}
                      className="hover:bg-slate-50 dark:hover:bg-slate-900/50"
                    >
                      <td className="px-4 py-2.5 font-semibold text-slate-900 dark:text-white">
                        #{a.crackIdA} ↔ #{a.crackIdB}
                      </td>
                      <td className="px-4 py-2.5 text-slate-700 dark:text-slate-300">
                        {a.gapCalibrated.toFixed(1)} {unit}
                      </td>
                      <td className="px-4 py-2.5 text-slate-700 dark:text-slate-300">
                        {a.meanPrecursorScore.toFixed(3)}
                      </td>
                      <td className="px-4 py-2.5 text-right font-semibold text-rose-700 dark:text-rose-400">
                        {Math.round(a.riskScore * 100)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 dark:border-slate-800">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Predicted Crack-Tip Propagation Paths
            </h3>
          </div>
          {trajectories.length === 0 ? (
            <p className="p-5 text-sm text-slate-500 dark:text-slate-400">
              No high-confidence precursor-guided crack-tip propagation paths detected ahead of existing crack endpoints.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 dark:bg-slate-900/70 border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                  <tr>
                    <th className="px-4 py-2.5 font-medium">Crack</th>
                    <th className="px-4 py-2.5 font-medium">Tip (X, Y)</th>
                    <th className="px-4 py-2.5 font-medium">Projected Ext.</th>
                    <th className="px-4 py-2.5 font-medium">Coalesces</th>
                    <th className="px-4 py-2.5 font-medium text-right">Confidence</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80 font-mono tabular-nums">
                  {trajectories.map((t, idx) => (
                    <tr
                      key={`${t.crackId}-${t.tip.x}-${t.tip.y}-${idx}`}
                      className="hover:bg-slate-50 dark:hover:bg-slate-900/50"
                    >
                      <td className="px-4 py-2.5 font-semibold text-slate-900 dark:text-white">
                        #{t.crackId}
                      </td>
                      <td className="px-4 py-2.5 text-slate-700 dark:text-slate-300">
                        ({t.tip.x}, {t.tip.y})
                      </td>
                      <td className="px-4 py-2.5 text-slate-700 dark:text-slate-300">
                        {t.predictedLengthCalibrated.toFixed(1)} {unit}
                      </td>
                      <td className="px-4 py-2.5 text-slate-700 dark:text-slate-300">
                        {t.coalescesWithCrackId ? `→ #${t.coalescesWithCrackId}` : '—'}
                      </td>
                      <td className="px-4 py-2.5 text-right font-semibold text-slate-900 dark:text-sky-300">
                        {Math.round(t.confidence * 100)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
