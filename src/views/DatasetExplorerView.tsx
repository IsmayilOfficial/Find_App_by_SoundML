import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Download,
  ExternalLink,
  FolderPlus,
  Search,
  Trash2,
  Volume2,
} from 'lucide-react';
import type { CsvRow, DatasetCatalogEntry, DatasetId, DatasetOverview } from '../types';
import { ClassDistributionBars } from '../components/charts/TrainingCharts';
import { DatasetImportWizard } from '../components/explorer/DatasetImportWizard';

interface DatasetExplorerViewProps {
  overview: DatasetOverview;
  datasets: DatasetCatalogEntry[];
  onInspectInStudio: (relativePath: string) => void;
  onDatasetImported: (dataset: DatasetCatalogEntry) => void;
  onDeleteCustomDataset: (id: DatasetId) => void;
}

type QualityFilter = 'all' | 'valid' | 'missing' | 'duplicates' | 'outliers';
type SortField = 'rowIndex' | 'sliceFileName' | 'className' | 'fold' | 'durationSeconds';

export function DatasetExplorerView({
  overview,
  datasets,
  onInspectInStudio,
  onDatasetImported,
  onDeleteCustomDataset,
}: DatasetExplorerViewProps) {
  const { quality, rows } = overview;
  const activeDatasetMeta = datasets.find((d) => d.id === overview.datasetId);

  const [search, setSearch] = useState('');
  const [classFilter, setClassFilter] = useState('all');
  const [foldFilter, setFoldFilter] = useState('all');
  const [qualityFilter, setQualityFilter] = useState<QualityFilter>('all');
  const [sortField, setSortField] = useState<SortField>('rowIndex');
  const [sortAsc, setSortAsc] = useState(true);
  const [page, setPage] = useState(1);
  const [previewPath, setPreviewPath] = useState<string | null>(null);
  const [wizardOpen, setWizardOpen] = useState(false);
  const pageSize = 18;

  const uniqueClasses = useMemo(
    () => Array.from(new Set(rows.map((r) => r.className))).sort(),
    [rows]
  );
  const uniqueFolds = useMemo(
    () => Array.from(new Set(rows.map((r) => r.fold))).sort((a, b) => a - b),
    [rows]
  );

  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = rows.filter((r) => {
      if (classFilter !== 'all' && r.className !== classFilter) return false;
      if (foldFilter !== 'all' && String(r.fold) !== foldFilter) return false;
      if (qualityFilter === 'valid' && !r.exists) return false;
      if (qualityFilter === 'missing' && r.exists) return false;
      if (qualityFilter === 'duplicates' && !r.isDuplicate) return false;
      if (qualityFilter === 'outliers' && !r.isOutlier) return false;
      if (
        q &&
        !r.sliceFileName.toLowerCase().includes(q) &&
        !r.className.toLowerCase().includes(q) &&
        !r.fsId.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });

    list.sort((a: CsvRow, b: CsvRow) => {
      let cmp = 0;
      if (sortField === 'rowIndex') cmp = a.rowIndex - b.rowIndex;
      else if (sortField === 'fold') cmp = a.fold - b.fold;
      else if (sortField === 'durationSeconds') cmp = (a.durationSeconds ?? 0) - (b.durationSeconds ?? 0);
      else if (sortField === 'sliceFileName') cmp = a.sliceFileName.localeCompare(b.sliceFileName);
      else if (sortField === 'className') cmp = a.className.localeCompare(b.className);
      return sortAsc ? cmp : -cmp;
    });
    return list;
  }, [classFilter, foldFilter, qualityFilter, rows, search, sortAsc, sortField]);

  const totalPages = Math.max(1, Math.ceil(filteredRows.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const paginatedRows = filteredRows.slice((safePage - 1) * pageSize, safePage * pageSize);

  const buildExportUrl = (format: 'csv' | 'json') => {
    const params = new URLSearchParams({ format });
    if (classFilter !== 'all') params.set('className', classFilter);
    if (foldFilter !== 'all') params.set('fold', foldFilter);
    if (search.trim()) params.set('search', search.trim());
    if (qualityFilter === 'missing') params.set('onlyMissing', 'true');
    if (qualityFilter === 'outliers') params.set('onlyOutliers', 'true');
    if (qualityFilter === 'duplicates') params.set('onlyDuplicates', 'true');
    return `/api/datasets/${overview.datasetId}/export?${params.toString()}`;
  };

  const toggleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc((prev) => !prev);
    } else {
      setSortField(field);
      setSortAsc(true);
    }
    setPage(1);
  };

  return (
    <div className="space-y-6">
      {/* Dataset Quality Audit Overview */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Dataset Health & Integrity Audit
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {overview.csvName} · Avg duration {quality.avgDurationSeconds.toFixed(2)}s
              </p>
            </div>
            <div className="flex items-center gap-2.5">
              {activeDatasetMeta?.isCustom && (
                <button
                  type="button"
                  data-testid="delete-custom-dataset-btn"
                  onClick={() => onDeleteCustomDataset(overview.datasetId)}
                  className="inline-flex items-center gap-1 rounded-lg border border-red-500/30 bg-red-500/10 px-2.5 py-1 text-[11px] font-medium text-red-600 dark:text-red-400 hover:bg-red-500/20"
                >
                  <Trash2 className="h-3 w-3" />
                  <span>Delete</span>
                </button>
              )}
              <div className="font-display text-2xl font-bold tabular-nums text-violet-600 dark:text-violet-400">
                {quality.healthScore}/100
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
            <div className="rounded-lg bg-slate-50 dark:bg-[#0D1017] p-2.5 border border-slate-200 dark:border-white/[0.06]">
              <div className="text-[11px] text-slate-500">Completeness</div>
              <div className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100 mt-0.5">
                {quality.breakdown.completenessScore}%
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 dark:bg-[#0D1017] p-2.5 border border-slate-200 dark:border-white/[0.06]">
              <div className="text-[11px] text-slate-500">Uniqueness</div>
              <div className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100 mt-0.5">
                {quality.breakdown.uniquenessScore}%
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 dark:bg-[#0D1017] p-2.5 border border-slate-200 dark:border-white/[0.06]">
              <div className="text-[11px] text-slate-500">Consistency</div>
              <div className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100 mt-0.5">
                {quality.breakdown.consistencyScore}%
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 dark:bg-[#0D1017] p-2.5 border border-slate-200 dark:border-white/[0.06]">
              <div className="text-[11px] text-slate-500">Balance</div>
              <div className="font-mono font-semibold tabular-nums text-slate-900 dark:text-slate-100 mt-0.5">
                {quality.breakdown.balanceScore}%
              </div>
            </div>
          </div>

          <div className="space-y-1.5 text-xs text-slate-600 dark:text-slate-300 pt-1">
            <div className="flex justify-between">
              <span>Missing Audio Files</span>
              <span className="font-mono font-semibold tabular-nums text-red-500">
                {quality.missingFiles.length}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Duplicate Records (same fold & filename)</span>
              <span className="font-mono font-semibold tabular-nums text-amber-500">
                {quality.duplicateRecordCount} ({quality.duplicateGroups.length} groups)
              </span>
            </div>
            <div className="flex justify-between">
              <span>Statistical Outliers (&gt;2.7σ or silent)</span>
              <span className="font-mono font-semibold tabular-nums text-blue-500">
                {quality.outliers.length}
              </span>
            </div>
          </div>
        </div>

        <div className="lg:col-span-4 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Class Distribution
          </h3>
          <ClassDistributionBars counts={quality.classCounts} />
        </div>

        <div className="lg:col-span-3 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Flagged Anomalies
            </h3>
            <AlertTriangle className="h-4 w-4 text-amber-500" />
          </div>
          <div className="max-h-48 overflow-y-auto space-y-2 text-xs">
            {quality.missingFiles.slice(0, 4).map((m) => (
              <div key={`m-${m.rowIndex}`} className="border-b border-slate-100 dark:border-white/[0.05] pb-1.5">
                <div className="font-mono font-medium text-red-500">Missing: {m.sliceFileName}</div>
                <div className="text-[11px] text-slate-500">
                  Row {m.rowIndex} · {m.className} · fold {m.fold}
                </div>
              </div>
            ))}
            {quality.outliers.slice(0, 4).map((o) => (
              <div key={`o-${o.rowIndex}`} className="border-b border-slate-100 dark:border-white/[0.05] pb-1.5">
                <div className="font-mono font-medium text-amber-500">
                  Outlier: {o.sliceFileName} ({o.zScore}σ)
                </div>
                <div className="text-[11px] text-slate-500">{o.reason}</div>
              </div>
            ))}
            {quality.missingFiles.length === 0 && quality.outliers.length === 0 && (
              <div className="text-slate-500 dark:text-slate-400">
                No missing WAV files or extreme acoustic outliers detected.
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Filter Bar & Table */}
      <section className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5 flex-1">
            <div className="relative min-w-[200px] flex-1 max-w-xs">
              <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
                placeholder="Search filename, fsID, class..."
                className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] pl-8 pr-3 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400"
              />
            </div>

            <select
              aria-label="Filter by class"
              value={classFilter}
              onChange={(e) => {
                setClassFilter(e.target.value);
                setPage(1);
              }}
              className="rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200"
            >
              <option value="all">All Classes</option>
              {uniqueClasses.map((cls) => (
                <option key={cls} value={cls}>
                  {cls}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by fold"
              value={foldFilter}
              onChange={(e) => {
                setFoldFilter(e.target.value);
                setPage(1);
              }}
              className="rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200"
            >
              <option value="all">All Folds</option>
              {uniqueFolds.map((f) => (
                <option key={f} value={String(f)}>
                  Fold {f}
                </option>
              ))}
            </select>

            <select
              aria-label="Filter by quality"
              value={qualityFilter}
              onChange={(e) => {
                setQualityFilter(e.target.value as QualityFilter);
                setPage(1);
              }}
              className="rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200"
            >
              <option value="all">All Quality States</option>
              <option value="valid">Valid WAV Only</option>
              <option value="missing">Missing Files</option>
              <option value="duplicates">Duplicates</option>
              <option value="outliers">Outliers</option>
            </select>
          </div>

          {/* Import & Export Filtered CSV / JSON */}
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              data-testid="open-import-wizard-btn"
              onClick={() => setWizardOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-violet-500"
            >
              <FolderPlus className="h-3.5 w-3.5" />
              <span>Import New Dataset</span>
            </button>
            <a
              href={buildExportUrl('csv')}
              download
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export CSV</span>
            </a>
            <a
              href={buildExportUrl('json')}
              download
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export JSON</span>
            </a>
          </div>
        </div>

        {/* Inline Audio Preview Bar */}
        {previewPath && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-violet-500/30 bg-violet-500/5 px-3.5 py-2 text-xs">
            <span className="font-mono text-slate-800 dark:text-slate-200">
              Previewing: {previewPath}
            </span>
            <audio
              controls
              autoPlay
              src={`/api/audio?path=${encodeURIComponent(previewPath)}`}
              className="h-8 max-w-xs"
            />
          </div>
        )}

        {/* Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500 dark:text-slate-400">
                <th className="py-2 pr-3 font-medium">
                  <button type="button" onClick={() => toggleSort('rowIndex')} className="hover:text-slate-900 dark:hover:text-white">
                    #
                  </button>
                </th>
                <th className="py-2 px-3 font-medium">
                  <button type="button" onClick={() => toggleSort('sliceFileName')} className="hover:text-slate-900 dark:hover:text-white">
                    File
                  </button>
                </th>
                <th className="py-2 px-3 font-medium">
                  <button type="button" onClick={() => toggleSort('className')} className="hover:text-slate-900 dark:hover:text-white">
                    Class
                  </button>
                </th>
                <th className="py-2 px-3 font-medium">
                  <button type="button" onClick={() => toggleSort('fold')} className="hover:text-slate-900 dark:hover:text-white">
                    Fold
                  </button>
                </th>
                <th className="py-2 px-3 font-medium text-right">
                  <button type="button" onClick={() => toggleSort('durationSeconds')} className="hover:text-slate-900 dark:hover:text-white">
                    Duration
                  </button>
                </th>
                <th className="py-2 px-3 font-medium">Quality Flags</th>
                <th className="py-2 pl-3 font-medium text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05]">
              {paginatedRows.map((row) => (
                <tr
                  key={`${row.rowIndex}-${row.sliceFileName}`}
                  className="hover:bg-slate-50 dark:hover:bg-white/[0.02]"
                >
                  <td className="py-2 pr-3 font-mono tabular-nums text-slate-400">{row.rowIndex}</td>
                  <td className="py-2 px-3 font-mono text-slate-800 dark:text-slate-200">
                    {row.sliceFileName}
                  </td>
                  <td className="py-2 px-3 font-medium text-slate-700 dark:text-slate-300">
                    {row.className}
                  </td>
                  <td className="py-2 px-3 font-mono tabular-nums text-slate-500">{row.fold}</td>
                  <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-500">
                    {row.durationSeconds !== null ? `${row.durationSeconds.toFixed(2)}s` : '--'}
                  </td>
                  <td className="py-2 px-3 font-mono text-[11px]">
                    {!row.exists ? (
                      <span className="text-red-500">missing</span>
                    ) : (
                      <span className="text-slate-500 dark:text-slate-400">
                        {[
                          'ok',
                          row.isDuplicate ? 'duplicate' : null,
                          row.isOutlier ? 'outlier' : null,
                        ]
                          .filter(Boolean)
                          .join(' · ')}
                      </span>
                    )}
                  </td>
                  <td className="py-2 pl-3 text-right">
                    <div className="inline-flex items-center gap-2">
                      <button
                        type="button"
                        disabled={!row.exists}
                        onClick={() => setPreviewPath(row.relativePath)}
                        aria-label={`Play ${row.sliceFileName}`}
                        className="rounded p-1 text-slate-500 hover:bg-slate-100 hover:text-slate-900 dark:hover:bg-white/[0.06] dark:hover:text-white disabled:opacity-30"
                      >
                        <Volume2 className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={!row.exists}
                        onClick={() => onInspectInStudio(row.relativePath)}
                        aria-label={`Inspect ${row.sliceFileName} in Audio Studio`}
                        className="inline-flex items-center gap-1 rounded px-2 py-1 text-[11px] font-medium text-violet-600 dark:text-violet-400 hover:bg-violet-500/10 disabled:opacity-30"
                      >
                        <span>Inspect</span>
                        <ExternalLink className="h-3 w-3" />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
              {paginatedRows.length === 0 && (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-500 dark:text-slate-400">
                    No records match the active filter criteria.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 dark:border-white/[0.06] pt-3 text-xs text-slate-500 dark:text-slate-400">
          <span className="font-mono tabular-nums">
            Showing {filteredRows.length === 0 ? 0 : (safePage - 1) * pageSize + 1}–
            {Math.min(safePage * pageSize, filteredRows.length)} of {filteredRows.length} rows
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded-md border border-slate-200 dark:border-white/[0.1] px-2.5 py-1 hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-40"
            >
              Prev
            </button>
            <span className="font-mono tabular-nums">
              Page {safePage} / {totalPages}
            </span>
            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="rounded-md border border-slate-200 dark:border-white/[0.1] px-2.5 py-1 hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-40"
            >
              Next
            </button>
          </div>
        </div>
      </section>

      <DatasetImportWizard
        open={wizardOpen}
        onClose={() => setWizardOpen(false)}
        onImported={(ds) => {
          setWizardOpen(false);
          onDatasetImported(ds);
        }}
      />
    </div>
  );
}
