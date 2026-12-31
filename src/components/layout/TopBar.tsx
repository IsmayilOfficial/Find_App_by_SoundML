import React from 'react';
import { Menu, Moon, Search, Sun } from 'lucide-react';
import type { DatasetCatalogEntry, DatasetId, NavRoute } from '../../types';
import type { ThemeMode } from '../../hooks/useTheme';

interface TopBarProps {
  activeRoute: NavRoute;
  datasetId: DatasetId;
  datasets: DatasetCatalogEntry[];
  onDatasetChange: (id: DatasetId) => void;
  onOpenMobileMenu: () => void;
  onOpenCommandPalette: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
}

const ROUTE_TITLES: Record<NavRoute, { title: string; subtitle: string }> = {
  dashboard: { title: 'Overview Dashboard', subtitle: 'Corpus health, training benchmarks & activity' },
  studio: { title: 'Audio Intelligence Studio', subtitle: 'Interactive DSP inspection & real-time MFCC inference' },
  lab: { title: 'Machine Learning Laboratory', subtitle: 'Hyperparameters, grid search sweeps, confusion matrix & F1 metrics' },
  features: { title: 'Acoustic Feature Map', subtitle: 'Interactive 2D PCA cluster explorer & error analysis' },
  explorer: { title: 'Dataset Explorer', subtitle: 'Sample audit, inline curation, outliers & import wizard' },
  analyst: { title: 'AI Data Analyst', subtitle: 'Statistical diagnostics over confusion pairs & hyperparameters' },
  reports: { title: 'Experiments & Reports', subtitle: 'Run comparisons, prediction logs & PDF/CSV exports' },
};

export function TopBar({
  activeRoute,
  datasetId,
  datasets,
  onDatasetChange,
  onOpenMobileMenu,
  onOpenCommandPalette,
  theme,
  onToggleTheme,
}: TopBarProps) {
  const meta = ROUTE_TITLES[activeRoute];
  const customDatasets = datasets.filter((d) => d.isCustom);

  return (
    <header className="no-print sticky top-0 z-30 h-15 border-b border-slate-200 dark:border-white/[0.08] bg-white/90 dark:bg-[#0B0D12]/90 backdrop-blur-md">
      <div className="flex h-full items-center justify-between gap-3 px-4 sm:px-6">
        {/* Left: Mobile Trigger + Page Title */}
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            aria-label="Open navigation menu"
            className="lg:hidden rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-white/[0.06]"
          >
            <Menu className="h-5 w-5" />
          </button>
          <div className="min-w-0">
            <h1 className="font-display text-base sm:text-lg font-bold text-slate-900 dark:text-slate-100 truncate">
              {meta.title}
            </h1>
            <p className="hidden md:block text-xs text-slate-500 dark:text-slate-400 truncate">
              {meta.subtitle}
            </p>
          </div>
        </div>

        {/* Right: Search + Dataset Switcher + Theme Toggle */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onOpenCommandPalette}
            data-testid="command-palette-trigger"
            className="flex items-center gap-2 rounded-lg border border-slate-200 dark:border-white/[0.09] bg-slate-50 dark:bg-[#131720] px-2.5 py-1.5 text-xs text-slate-500 dark:text-slate-400 hover:border-violet-500/40 hover:text-slate-900 dark:hover:text-slate-200 transition-colors"
          >
            <Search className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Search</span>
            <kbd className="hidden md:inline-block rounded border border-slate-200 dark:border-white/[0.12] px-1 py-0.5 font-mono text-[10px]">
              ⌘K
            </kbd>
          </button>

          <div
            role="group"
            aria-label="Active dataset selector"
            className="flex items-center rounded-lg border border-slate-200 dark:border-white/[0.09] bg-slate-50 dark:bg-[#131720] p-0.5"
          >
            <button
              type="button"
              data-dataset-switch="datasetM2"
              onClick={() => onDatasetChange('datasetM2')}
              className={`rounded-md px-2 sm:px-2.5 py-1 text-[11px] sm:text-xs font-medium transition-colors whitespace-nowrap ${
                datasetId === 'datasetM2'
                  ? 'bg-violet-600 text-white shadow-xs'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              <span className="sm:hidden">Gestures</span>
              <span className="hidden sm:inline">Touch Gestures</span>
            </button>
            <button
              type="button"
              data-dataset-switch="dataset"
              onClick={() => onDatasetChange('dataset')}
              className={`rounded-md px-2 sm:px-2.5 py-1 text-[11px] sm:text-xs font-medium transition-colors whitespace-nowrap ${
                datasetId === 'dataset'
                  ? 'bg-blue-600 text-white shadow-xs'
                  : 'text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200'
              }`}
            >
              <span className="sm:hidden">Apps</span>
              <span className="hidden sm:inline">App Categories</span>
            </button>
          </div>

          {customDatasets.length > 0 && (
            <select
              aria-label="Custom dataset selector"
              data-testid="custom-dataset-select"
              value={customDatasets.some((d) => d.id === datasetId) ? datasetId : ''}
              onChange={(e) => {
                if (e.target.value) onDatasetChange(e.target.value);
              }}
              className={`rounded-lg border px-2 py-1.5 text-[11px] sm:text-xs font-medium max-w-[160px] transition-colors ${
                customDatasets.some((d) => d.id === datasetId)
                  ? 'border-emerald-500/60 bg-emerald-600/15 text-emerald-700 dark:text-emerald-300'
                  : 'border-slate-200 dark:border-white/[0.09] bg-slate-50 dark:bg-[#131720] text-slate-600 dark:text-slate-300'
              }`}
            >
              <option value="">Custom ({customDatasets.length})</option>
              {customDatasets.map((cd) => (
                <option key={cd.id} value={cd.id}>
                  {cd.name}
                </option>
              ))}
            </select>
          )}

          <button
            type="button"
            onClick={onToggleTheme}
            data-testid="theme-toggle"
            aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-200 dark:border-white/[0.09] bg-slate-50 dark:bg-[#131720] text-slate-600 hover:text-slate-900 dark:text-slate-300 dark:hover:text-white transition-colors"
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </header>
  );
}
