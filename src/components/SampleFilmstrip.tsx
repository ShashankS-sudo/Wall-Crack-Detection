import React, { useMemo, useState } from 'react';
import {
  WALL_SAMPLES,
  getSampleThumbnailUrl,
  type SampleId,
  type WallSampleItem,
} from '../dip/samples';

interface SampleFilmstripProps {
  sourceMode: 'sample' | 'upload';
  selectedSampleId: SampleId;
  onSelectSample: (id: SampleId) => void;
}

export const SampleFilmstrip: React.FC<SampleFilmstripProps> = ({
  sourceMode,
  selectedSampleId,
  onSelectSample,
}) => {
  const [filter, setFilter] = useState<'photo' | 'synthetic'>('photo');

  const visibleSamples = useMemo(
    () => WALL_SAMPLES.filter((s) => s.kind === filter),
    [filter]
  );

  return (
    <section
      aria-label="Wall surface gallery"
      className="bg-white dark:bg-[#111622] border border-slate-200 dark:border-slate-800 rounded-lg p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
        <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
          <span className="font-semibold text-slate-900 dark:text-slate-100 text-sm">
            Inspection Surface Gallery
          </span>
          <span aria-hidden="true">·</span>
          <span>Click any wall sample to run live crack detection</span>
        </div>

        <div
          role="group"
          aria-label="Sample category filter"
          className="inline-flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-900 rounded-md"
        >
          <button
            type="button"
            onClick={() => setFilter('photo')}
            className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
              filter === 'photo'
                ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
            }`}
          >
            Real Wall Photos
          </button>
          <button
            type="button"
            onClick={() => setFilter('synthetic')}
            className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
              filter === 'synthetic'
                ? 'bg-white dark:bg-slate-800 text-slate-900 dark:text-white shadow-xs'
                : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
            }`}
          >
            Synthetic Benchmarks
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-4 xl:grid-cols-6 gap-3">
        {visibleSamples.map((sample: WallSampleItem) => {
          const isActive = sourceMode === 'sample' && selectedSampleId === sample.id;
          const thumbUrl = getSampleThumbnailUrl(sample);
          return (
            <button
              key={sample.id}
              type="button"
              onClick={() => onSelectSample(sample.id)}
              className={`group text-left rounded-md overflow-hidden border transition-all focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                isActive
                  ? 'border-blue-700 dark:border-sky-400 ring-1 ring-blue-700/20 dark:ring-sky-400/30 bg-slate-50 dark:bg-slate-900'
                  : 'border-slate-200 dark:border-slate-800 hover:border-slate-300 dark:hover:border-slate-600 bg-white dark:bg-[#0D111A]'
              }`}
            >
              <div className="relative aspect-[4/3] w-full bg-slate-900 overflow-hidden">
                <img
                  src={thumbUrl}
                  alt={sample.title}
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                />
                <div className="absolute inset-x-0 bottom-0 h-10 bg-gradient-to-t from-black/75 via-black/30 to-transparent pointer-events-none" />
                <span className="absolute bottom-1.5 left-2 right-2 text-[11px] font-medium text-white truncate">
                  {sample.shortLabel}
                </span>
              </div>
              <div className="px-2.5 py-2">
                <div className="text-xs font-medium text-slate-800 dark:text-slate-200 truncate">
                  {sample.title}
                </div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400 truncate mt-0.5">
                  {sample.preset}
                </div>
              </div>
            </button>
          );
        })}
      </div>
    </section>
  );
};
