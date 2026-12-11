import React, { useMemo, useState } from 'react';
import { ArrowRight, Check, Copy } from 'lucide-react';
import type { CrackRegionMetrics, MajorCrackBrief, SeverityBand } from '../dip/types';

interface MajorCrackSummaryCardProps {
  brief: MajorCrackBrief;
  majorRegion: CrackRegionMetrics | null;
  onInspectPotentialRisk: () => void;
  onFocusMajorCrack?: () => void;
}

const TONE_TEXT_CLASS: Record<MajorCrackBrief['developmentTone'], string> = {
  stable: 'text-emerald-700 dark:text-emerald-400',
  watch: 'text-amber-700 dark:text-amber-400',
  high: 'text-orange-700 dark:text-orange-400',
  critical: 'text-rose-700 dark:text-rose-400',
};

const SEVERITY_STEPS: SeverityBand[] = ['Hairline', 'Fine', 'Moderate', 'Severe'];

export const MajorCrackSummaryCard: React.FC<MajorCrackSummaryCardProps> = ({
  brief,
  majorRegion,
  onInspectPotentialRisk,
  onFocusMajorCrack,
}) => {
  const [copied, setCopied] = useState(false);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const widthSeries = useMemo(() => {
    if (!majorRegion || majorRegion.widthSamples.length === 0) return [];
    return majorRegion.widthSamples.map((s) => s.widthCalibrated);
  }, [majorRegion]);

  const sparkline = useMemo(() => {
    if (widthSeries.length < 2) return null;
    const W = 380;
    const H = 68;
    const padX = 6;
    const padY = 8;
    const maxW = Math.max(...widthSeries, brief.majorAvgWidthCalibrated, 0.01) * 1.12;
    const minW = 0;

    const coords = widthSeries.map((val, i) => {
      const x = padX + (i / (widthSeries.length - 1)) * (W - padX * 2);
      const y = H - padY - ((val - minW) / (maxW - minW)) * (H - padY * 2);
      return { x, y, val };
    });

    const linePath = coords
      .map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`)
      .join(' ');
    const areaPath = `${linePath} L ${coords[coords.length - 1].x.toFixed(1)} ${
      H - padY
    } L ${coords[0].x.toFixed(1)} ${H - padY} Z`;

    const avgY =
      H - padY - ((brief.majorAvgWidthCalibrated - minW) / (maxW - minW)) * (H - padY * 2);

    let peakIdx = 0;
    for (let i = 1; i < coords.length; i++) {
      if (coords[i].val > coords[peakIdx].val) peakIdx = i;
    }

    return { W, H, coords, linePath, areaPath, avgY, peakIdx };
  }, [widthSeries, brief.majorAvgWidthCalibrated]);

  const activeSeverityIndex = SEVERITY_STEPS.indexOf(brief.majorSeverityBand);

  const handleCopyBrief = async () => {
    const text = [
      `CRACK VISION — ${brief.statusHeadline}`,
      `Current Status (Major Crack Only): ${brief.currentStatusSummary}`,
      `Potential Crack Development: ${brief.potentialDevelopmentSummary}`,
      `Recommended Action: ${brief.recommendedAction}`,
    ].join('\n');
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard blocked in restricted iframe — silently ignore
    }
  };

  return (
    <section
      aria-labelledby="major-crack-brief-heading"
      className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden"
    >
      {/* Briefing Header */}
      <div className="px-6 py-4 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
            <span>Major Crack Summary</span>
            <span aria-hidden="true">·</span>
            <span>Largest Detected Fracture Only</span>
            {brief.totalOtherCracksCount > 0 && (
              <>
                <span aria-hidden="true">·</span>
                <span>
                  {brief.totalOtherCracksCount} smaller secondary{' '}
                  {brief.totalOtherCracksCount === 1 ? 'crack' : 'cracks'} excluded
                </span>
              </>
            )}
          </div>
          <h1
            id="major-crack-brief-heading"
            className="text-xl font-semibold tracking-tight text-slate-900 dark:text-white text-balance"
          >
            {brief.statusHeadline}
          </h1>
        </div>

        <div className="flex items-center gap-4 shrink-0 pt-0.5">
          <span
            className={`text-sm font-semibold whitespace-nowrap ${
              TONE_TEXT_CLASS[brief.developmentTone]
            }`}
          >
            {brief.developmentStatusLabel}
          </span>
          <button
            type="button"
            onClick={handleCopyBrief}
            className="h-8 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 dark:text-slate-300 bg-slate-50 dark:bg-slate-900 border border-slate-200 dark:border-slate-700 hover:bg-slate-100 dark:hover:bg-slate-800 rounded-md whitespace-nowrap"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-emerald-600 dark:text-emerald-400" aria-hidden="true" />
                <span>Copied</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Copy Brief</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Two-Column Briefing Body */}
      <div className="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-slate-200 dark:divide-slate-800">
        {/* Left: Current Status of the Major Crack Only */}
        <div className="p-6 flex flex-col justify-between gap-5">
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-semibold tracking-wide text-slate-500 dark:text-slate-400">
                Current Major Crack Status
              </h2>
              {brief.hasConfirmedCrack && onFocusMajorCrack && (
                <button
                  type="button"
                  onClick={onFocusMajorCrack}
                  className="text-xs font-medium text-blue-700 dark:text-sky-400 hover:underline whitespace-nowrap"
                >
                  Highlight #{brief.majorCrackId} on Canvas
                </button>
              )}
            </div>
            <p className="text-[15px] leading-relaxed text-slate-800 dark:text-slate-200">
              {brief.currentStatusSummary}
            </p>

            {/* Interactive SVG Cross-Section Width Profile along Major Crack */}
            {sparkline && (
              <div className="pt-2">
                <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 mb-1.5">
                  <span>Major Crack Opening Width Profile (Eq. 19 Cross-Sections)</span>
                  <span className="font-mono tabular-nums text-slate-700 dark:text-sky-300">
                    {hoverIdx !== null && sparkline.coords[hoverIdx]
                      ? `Station ${hoverIdx + 1}/${sparkline.coords.length}: ${sparkline.coords[
                          hoverIdx
                        ].val.toFixed(2)} ${brief.unit}`
                      : `Peak d_max ${brief.majorMaxWidthCalibrated.toFixed(2)} ${brief.unit}`}
                  </span>
                </div>
                <svg
                  viewBox={`0 0 ${sparkline.W} ${sparkline.H}`}
                  className="w-full h-[68px] bg-slate-50 dark:bg-[#0B0F18] border border-slate-200/80 dark:border-slate-800 rounded"
                  onMouseLeave={() => setHoverIdx(null)}
                >
                  <defs>
                    <linearGradient id="widthAreaGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.28" />
                      <stop offset="100%" stopColor="#38bdf8" stopOpacity="0.02" />
                    </linearGradient>
                  </defs>
                  {/* Average width baseline */}
                  <line
                    x1={6}
                    x2={sparkline.W - 6}
                    y1={sparkline.avgY}
                    y2={sparkline.avgY}
                    stroke="#64748b"
                    strokeDasharray="3 3"
                    strokeWidth="1"
                  />
                  <path d={sparkline.areaPath} fill="url(#widthAreaGrad)" />
                  <path
                    d={sparkline.linePath}
                    fill="none"
                    stroke="#0ea5e9"
                    strokeWidth="1.75"
                    strokeLinejoin="round"
                  />
                  {/* Peak d_max dot */}
                  <circle
                    cx={sparkline.coords[sparkline.peakIdx].x}
                    cy={sparkline.coords[sparkline.peakIdx].y}
                    r="3.2"
                    fill="#f43f5e"
                  />
                  {/* Hover scrubber */}
                  {hoverIdx !== null && sparkline.coords[hoverIdx] && (
                    <>
                      <line
                        x1={sparkline.coords[hoverIdx].x}
                        x2={sparkline.coords[hoverIdx].x}
                        y1={4}
                        y2={sparkline.H - 4}
                        stroke="#38bdf8"
                        strokeWidth="1"
                      />
                      <circle
                        cx={sparkline.coords[hoverIdx].x}
                        cy={sparkline.coords[hoverIdx].y}
                        r="3.5"
                        fill="#38bdf8"
                      />
                    </>
                  )}
                  {/* Invisible hover hit zones */}
                  {sparkline.coords.map((pt, i) => (
                    <rect
                      key={i}
                      x={pt.x - sparkline.W / (sparkline.coords.length * 2)}
                      y={0}
                      width={Math.max(6, sparkline.W / sparkline.coords.length)}
                      height={sparkline.H}
                      fill="transparent"
                      onMouseEnter={() => setHoverIdx(i)}
                    />
                  ))}
                </svg>
              </div>
            )}
          </div>

          {brief.hasConfirmedCrack ? (
            <div className="space-y-4 pt-4 border-t border-slate-100 dark:border-slate-800/80">
              <dl className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div>
                  <dt className="text-xs text-slate-500 dark:text-slate-400">Arc Length</dt>
                  <dd className="mt-0.5 flex items-baseline">
                    <span className="text-lg font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                      {brief.majorLengthCalibrated.toFixed(1)}
                    </span>
                    <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">
                      {brief.unit}
                    </span>
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500 dark:text-slate-400">Max Width</dt>
                  <dd className="mt-0.5 flex items-baseline">
                    <span className="text-lg font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                      {brief.majorMaxWidthCalibrated.toFixed(2)}
                    </span>
                    <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">
                      {brief.unit}
                    </span>
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500 dark:text-slate-400">Avg Width</dt>
                  <dd className="mt-0.5 flex items-baseline">
                    <span className="text-lg font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                      {brief.majorAvgWidthCalibrated.toFixed(2)}
                    </span>
                    <span className="ml-1 text-xs font-mono text-slate-500 dark:text-slate-400">
                      {brief.unit}
                    </span>
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500 dark:text-slate-400">Risk Index</dt>
                  <dd className="mt-0.5 text-sm font-semibold text-slate-900 dark:text-white font-mono tabular-nums">
                    {Math.round(brief.majorRiskScore)}/100 · {brief.majorRiskLevel}
                  </dd>
                </div>
              </dl>

              {/* ACI 224R Severity Band Bar */}
              <div>
                <div className="grid grid-cols-4 gap-1.5">
                  {SEVERITY_STEPS.map((band, idx) => {
                    const active = idx === activeSeverityIndex;
                    const barColor =
                      idx === 0
                        ? 'bg-emerald-500'
                        : idx === 1
                          ? 'bg-sky-500'
                          : idx === 2
                            ? 'bg-amber-500'
                            : 'bg-rose-500';
                    return (
                      <div key={band} className="space-y-1">
                        <div
                          className={`h-1.5 rounded-xs transition-opacity ${barColor} ${
                            active ? 'opacity-100' : 'opacity-20'
                          }`}
                        />
                        <div
                          className={`text-[11px] ${
                            active
                              ? 'font-semibold text-slate-900 dark:text-white'
                              : 'text-slate-400 dark:text-slate-500'
                          }`}
                        >
                          {band}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          ) : (
            <div className="pt-4 border-t border-slate-100 dark:border-slate-800 text-xs text-slate-500 dark:text-slate-400 flex flex-wrap items-center gap-3">
              <span>Confirmed Cracks: 0</span>
              <span aria-hidden="true">·</span>
              <span>Severity Band: None</span>
              <span aria-hidden="true">·</span>
              <span>Shadow &amp; Stain Suppression Active</span>
            </div>
          )}
        </div>

        {/* Right: Development of Potential Cracks */}
        <div className="p-6 flex flex-col justify-between gap-5 bg-slate-50/70 dark:bg-[#0D121D]">
          <div className="space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-semibold tracking-wide text-slate-500 dark:text-slate-400">
                Potential Crack Development
              </h2>
              <button
                type="button"
                onClick={onInspectPotentialRisk}
                className="inline-flex items-center gap-1 text-xs font-medium text-blue-700 dark:text-sky-400 hover:underline whitespace-nowrap"
              >
                <span>Open Risk Map</span>
                <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
              </button>
            </div>
            <p className="text-[15px] leading-relaxed text-slate-800 dark:text-slate-200">
              {brief.potentialDevelopmentSummary}
            </p>
          </div>

          <div className="space-y-4 pt-4 border-t border-slate-200/80 dark:border-slate-800">
            <dl className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Proto-Cracks</dt>
                <dd className="mt-0.5 font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                  {brief.protoCrackPixels.toLocaleString()} px
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Crazing Zone</dt>
                <dd className="mt-0.5 font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                  {brief.crazingZonePercent.toFixed(1)}%
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Tip Paths</dt>
                <dd className="mt-0.5 font-mono font-semibold tabular-nums text-slate-900 dark:text-white">
                  {brief.majorTipTrajectories}
                </dd>
              </div>
              <div>
                <dt className="text-slate-500 dark:text-slate-400">Coalescence</dt>
                <dd
                  className={`mt-0.5 font-mono font-semibold tabular-nums ${
                    brief.majorCoalescenceAlerts > 0
                      ? 'text-rose-700 dark:text-rose-400'
                      : 'text-slate-900 dark:text-white'
                  }`}
                >
                  {brief.majorCoalescenceAlerts > 0
                    ? `${brief.majorCoalescenceAlerts} alert${
                        brief.majorCoalescenceAlerts > 1 ? 's' : ''
                      }`
                    : 'None'}
                </dd>
              </div>
            </dl>

            <div className="pt-2 border-t border-slate-200/60 dark:border-slate-800/70">
              <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
                <span className="font-semibold text-slate-900 dark:text-white">
                  Recommended Action:{' '}
                </span>
                {brief.recommendedAction}
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
