import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioLines,
  BrainCircuit,
  Compass,
  Database,
  FileBarChart2,
  LayoutDashboard,
  Search,
  Sparkles,
  Waves,
} from 'lucide-react';
import type { CsvRow, DatasetCatalogEntry, DatasetId, NavRoute, TestFileEntry } from '../../types';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (route: NavRoute) => void;
  onDatasetChange: (id: DatasetId) => void;
  onInspectAndPredict: (relativePath: string) => void;
  datasets?: DatasetCatalogEntry[];
  testFiles: TestFileEntry[];
  rows: CsvRow[];
}

interface PaletteItem {
  id: string;
  label: string;
  category: string;
  hint: string;
  icon: React.ComponentType<{ className?: string }>;
  action: () => void;
}

export function CommandPalette({
  open,
  onClose,
  onNavigate,
  onDatasetChange,
  onInspectAndPredict,
  datasets = [],
  testFiles,
  rows,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setSelectedIndex(0);
      window.setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  const items = useMemo<PaletteItem[]>(() => {
    const base: PaletteItem[] = [
      {
        id: 'nav-dashboard',
        label: 'Go to Overview Dashboard',
        category: 'Navigation',
        hint: 'KPIs & charts',
        icon: LayoutDashboard,
        action: () => {
          onNavigate('dashboard');
          onClose();
        },
      },
      {
        id: 'nav-studio',
        label: 'Go to Audio Intelligence Studio',
        category: 'Navigation',
        hint: 'DSP & inference',
        icon: Waves,
        action: () => {
          onNavigate('studio');
          onClose();
        },
      },
      {
        id: 'nav-lab',
        label: 'Go to ML Laboratory',
        category: 'Navigation',
        hint: 'Train & evaluate',
        icon: BrainCircuit,
        action: () => {
          onNavigate('lab');
          onClose();
        },
      },
      {
        id: 'nav-features',
        label: 'Go to Acoustic Feature Map (2D PCA)',
        category: 'Navigation',
        hint: 'Clusters & errors',
        icon: Compass,
        action: () => {
          onNavigate('features');
          onClose();
        },
      },
      {
        id: 'nav-explorer',
        label: 'Go to Dataset Explorer',
        category: 'Navigation',
        hint: 'Audit & export',
        icon: Database,
        action: () => {
          onNavigate('explorer');
          onClose();
        },
      },
      {
        id: 'nav-analyst',
        label: 'Go to AI Data Analyst',
        category: 'Navigation',
        hint: 'Diagnostics',
        icon: Sparkles,
        action: () => {
          onNavigate('analyst');
          onClose();
        },
      },
      {
        id: 'nav-reports',
        label: 'Go to Reports & Runs',
        category: 'Navigation',
        hint: 'Compare & PDF',
        icon: FileBarChart2,
        action: () => {
          onNavigate('reports');
          onClose();
        },
      },
      {
        id: 'ds-m2',
        label: 'Switch to Touch Gestures (datasetM2)',
        category: 'Dataset',
        hint: '5 gesture classes',
        icon: Database,
        action: () => {
          onDatasetChange('datasetM2');
          onClose();
        },
      },
      {
        id: 'ds-app',
        label: 'Switch to App Categories (dataset)',
        category: 'Dataset',
        hint: '5 app categories',
        icon: Database,
        action: () => {
          onDatasetChange('dataset');
          onClose();
        },
      },
      ...datasets
        .filter((d) => d.isCustom)
        .map((cd) => ({
          id: `ds-custom-${cd.id}`,
          label: `Switch to ${cd.name}`,
          category: 'Custom Dataset',
          hint: `${cd.classCount} classes · ${cd.totalRows} rows`,
          icon: Database,
          action: () => {
            onDatasetChange(cd.id);
            onClose();
          },
        })),
    ];

    const clipItems: PaletteItem[] = testFiles.slice(0, 12).map((tf) => ({
      id: `clip-${tf.relativePath}`,
      label: `Classify ${tf.fileName}`,
      category: 'Test Clips',
      hint: `${(tf.sizeBytes / 1024).toFixed(1)} KB`,
      icon: AudioLines,
      action: () => {
        onNavigate('studio');
        onInspectAndPredict(tf.relativePath);
        onClose();
      },
    }));

    const q = query.trim().toLowerCase();
    const rowMatches: PaletteItem[] = q
      ? rows
          .filter(
            (r) =>
              r.exists &&
              (r.sliceFileName.toLowerCase().includes(q) ||
                r.className.toLowerCase().includes(q))
          )
          .slice(0, 8)
          .map((r) => ({
            id: `row-${r.rowIndex}-${r.relativePath}`,
            label: `Inspect ${r.sliceFileName}`,
            category: `${r.className} · fold ${r.fold}`,
            hint: r.durationSeconds ? `${r.durationSeconds.toFixed(2)}s` : 'WAV',
            icon: AudioLines,
            action: () => {
              onNavigate('studio');
              onInspectAndPredict(r.relativePath);
              onClose();
            },
          }))
      : [];

    const all = [...base, ...clipItems, ...rowMatches];
    if (!q) return all.slice(0, 14);
    return all.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.category.toLowerCase().includes(q) ||
        item.hint.toLowerCase().includes(q)
    );
  }, [datasets, onClose, onDatasetChange, onInspectAndPredict, onNavigate, query, rows, testFiles]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/55 backdrop-blur-xs pt-[12vh] px-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Global search and command palette"
    >
      <div
        className="w-full max-w-xl overflow-hidden rounded-xl border border-slate-200 dark:border-white/[0.12] bg-white dark:bg-[#131720] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 border-b border-slate-200 dark:border-white/[0.08] px-4 py-3">
          <Search className="h-4 w-4 text-slate-400 shrink-0" />
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                onClose();
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSelectedIndex((i) => Math.min(items.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSelectedIndex((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter' && items[selectedIndex]) {
                e.preventDefault();
                items[selectedIndex].action();
              }
            }}
            placeholder="Jump to workspace, switch dataset, or classify WAV sample..."
            className="w-full bg-transparent text-sm text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            className="rounded px-1.5 py-0.5 font-mono text-[10px] text-slate-500 border border-slate-200 dark:border-white/[0.1]"
          >
            ESC
          </button>
        </div>

        <div className="max-h-80 overflow-y-auto divide-y divide-slate-100 dark:divide-white/[0.04]">
          {items.length === 0 ? (
            <div className="px-4 py-8 text-center text-sm text-slate-500 dark:text-slate-400">
              No matching commands or audio files found.
            </div>
          ) : (
            items.map((item, idx) => {
              const Icon = item.icon;
              const selected = idx === selectedIndex;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => setSelectedIndex(idx)}
                  onClick={item.action}
                  className={`flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left text-sm transition-colors ${
                    selected
                      ? 'bg-violet-600/10 text-violet-700 dark:bg-violet-500/15 dark:text-violet-200'
                      : 'text-slate-700 dark:text-slate-300'
                  }`}
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <Icon className="h-4 w-4 shrink-0 text-slate-400" />
                    <div className="min-w-0">
                      <div className="font-medium truncate">{item.label}</div>
                      <div className="text-[11px] text-slate-500 dark:text-slate-400 truncate">
                        {item.category}
                      </div>
                    </div>
                  </div>
                  <span className="font-mono text-[11px] text-slate-400 shrink-0">
                    {item.hint}
                  </span>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
