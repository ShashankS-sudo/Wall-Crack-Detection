import React from 'react';
import { Upload } from 'lucide-react';

export type WorkspaceTab = 'inspection' | 'potential' | 'temporal' | 'formulas';

interface TopBarProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onUploadClick: () => void;
}

const NAV_ITEMS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: 'inspection', label: 'Inspection' },
  { id: 'potential', label: 'Potential Risk' },
  { id: 'temporal', label: 'Temporal T1–T2' },
  { id: 'formulas', label: 'Formulas & Data' },
];

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onSelectTab,
  onUploadClick,
}) => {
  return (
    <header className="sticky top-0 z-30 h-14 bg-white/95 dark:bg-[#0D111A]/95 backdrop-blur-xs border-b border-slate-200 dark:border-slate-800 px-6 flex items-center justify-between gap-8">
      <a
        href="#inspection"
        onClick={(e) => {
          e.preventDefault();
          onSelectTab('inspection');
        }}
        className="text-lg font-bold tracking-tight text-slate-900 dark:text-slate-50 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 rounded-sm"
      >
        Crack Vision
      </a>

      <nav
        aria-label="Workspace navigation"
        className="flex items-center gap-6 overflow-x-auto no-scrollbar"
      >
        {NAV_ITEMS.map((item) => {
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`h-14 inline-flex items-center text-sm font-medium whitespace-nowrap shrink-0 border-b-2 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 ${
                isActive
                  ? 'border-blue-700 dark:border-sky-400 text-slate-900 dark:text-white'
                  : 'border-transparent text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100 hover:border-slate-300 dark:hover:border-slate-700'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      <div className="shrink-0">
        <button
          type="button"
          onClick={onUploadClick}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 hover:bg-blue-800 dark:bg-sky-500 dark:hover:bg-sky-400 dark:text-slate-950 rounded-md transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500 focus-visible:ring-offset-2 dark:focus-visible:ring-offset-[#0D111A]"
        >
          <Upload className="w-4 h-4 shrink-0" aria-hidden="true" />
          <span>Upload Image</span>
        </button>
      </div>
    </header>
  );
};
