import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Ban,
  CheckCircle2,
  Compass,
  ExternalLink,
  RefreshCw,
  RotateCcw,
  Star,
} from 'lucide-react';
import type { DatasetId, DatasetPcaReport, PcaPoint } from '../types';
import {
  fetchDatasetPca,
  relabelDatasetRowRequest,
  setRowExcludedRequest,
} from '../services/api';

const CLASS_COLORS = [
  '#8B5CF6', // violet
  '#3B82F6', // blue
  '#10B981', // emerald
  '#F59E0B', // amber
  '#F43F5E', // rose
  '#06B6D4', // cyan
  '#D946EF', // fuchsia
  '#84CC16', // lime
  '#FB923C', // orange
  '#6366F1', // indigo
];

interface FeatureMapViewProps {
  datasetId: DatasetId;
  datasetLabel: string;
  activeClipPath?: string;
  availableClasses: string[];
  modelVersionKey: string;
  onInspectInStudio: (relativePath: string) => void;
  onDatasetCurated: () => void;
}

export function FeatureMapView({
  datasetId,
  datasetLabel,
  activeClipPath,
  availableClasses,
  modelVersionKey,
  onInspectInStudio,
  onDatasetCurated,
}: FeatureMapViewProps) {
  const [report, setReport] = useState<DatasetPcaReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [hiddenClasses, setHiddenClasses] = useState<Set<string>>(new Set());
  const [errorsOnly, setErrorsOnly] = useState(false);
  const [showCentroids, setShowCentroids] = useState(true);
  const [showOutliers, setShowOutliers] = useState(true);
  const [showExcluded, setShowExcluded] = useState(true);
  const [selectedPoint, setSelectedPoint] = useState<PcaPoint | null>(null);
  const [hoveredPath, setHoveredPath] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState(false);

  const loadPca = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchDatasetPca(datasetId, activeClipPath);
      setReport(data);
      setSelectedPoint((prev) => {
        if (!prev) {
          const firstError = data.points.find((p) => !p.isCorrect && !p.isExcluded);
          return firstError ?? data.points[0] ?? null;
        }
        return data.points.find((p) => p.relativePath === prev.relativePath) ?? data.points[0] ?? null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to compute PCA projection');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    setHiddenClasses(new Set());
    void loadPca();
  }, [datasetId, modelVersionKey, activeClipPath]); // eslint-disable-line react-hooks/exhaustive-deps

  const classColorMap = useMemo(() => {
    const map = new Map<string, string>();
    const list = report?.classes ?? [];
    list.forEach((cls, idx) => map.set(cls, CLASS_COLORS[idx % CLASS_COLORS.length]));
    return map;
  }, [report?.classes]);

  const visiblePoints = useMemo(() => {
    if (!report) return [];
    return report.points.filter((p) => {
      if (hiddenClasses.has(p.className)) return false;
      if (errorsOnly && p.isCorrect) return false;
      if (!showExcluded && p.isExcluded) return false;
      if (!showOutliers && p.isOutlier) return false;
      return true;
    });
  }, [errorsOnly, hiddenClasses, report, showExcluded, showOutliers]);

  const errorCount = useMemo(
    () => (report ? report.points.filter((p) => !p.isCorrect && !p.isExcluded).length : 0),
    [report]
  );

  const bounds = useMemo(() => {
    if (!report || report.points.length === 0) {
      return { minX: -3, maxX: 3, minY: -3, maxY: 3 };
    }
    const xs = report.points.map((p) => p.pc1);
    const ys = report.points.map((p) => p.pc2);
    report.centroids.forEach((c) => {
      xs.push(c.pc1);
      ys.push(c.pc2);
    });
    if (report.activeClipPoint) {
      xs.push(report.activeClipPoint.pc1);
      ys.push(report.activeClipPoint.pc2);
    }
    const rawMinX = Math.min(...xs);
    const rawMaxX = Math.max(...xs);
    const rawMinY = Math.min(...ys);
    const rawMaxY = Math.max(...ys);
    const padX = Math.max(0.6, (rawMaxX - rawMinX) * 0.12);
    const padY = Math.max(0.6, (rawMaxY - rawMinY) * 0.12);
    return {
      minX: rawMinX - padX,
      maxX: rawMaxX + padX,
      minY: rawMinY - padY,
      maxY: rawMaxY + padY,
    };
  }, [report]);

  const width = 760;
  const height = 460;
  const pad = { top: 24, right: 24, bottom: 42, left: 50 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const scaleX = (x: number) => pad.left + ((x - bounds.minX) / (bounds.maxX - bounds.minX)) * plotW;
  const scaleY = (y: number) => pad.top + ((bounds.maxY - y) / (bounds.maxY - bounds.minY)) * plotH;

  const toggleClass = (cls: string) => {
    setHiddenClasses((prev) => {
      const next = new Set(prev);
      if (next.has(cls)) next.delete(cls);
      else next.add(cls);
      return next;
    });
  };

  const handleRelabelSelected = async (newClass: string) => {
    if (!selectedPoint || newClass === selectedPoint.className) return;
    setBusyAction(true);
    try {
      await relabelDatasetRowRequest(datasetId, selectedPoint.relativePath, newClass);
      onDatasetCurated();
      await loadPca();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to relabel clip');
    } finally {
      setBusyAction(false);
    }
  };

  const handleToggleExcludeSelected = async () => {
    if (!selectedPoint) return;
    setBusyAction(true);
    try {
      await setRowExcludedRequest(datasetId, selectedPoint.relativePath, !selectedPoint.isExcluded);
      onDatasetCurated();
      await loadPca();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update clip exclusion');
    } finally {
      setBusyAction(false);
    }
  };

  const classOptions = useMemo(() => {
    const set = new Set([...availableClasses, ...(report?.classes ?? [])]);
    return Array.from(set).sort();
  }, [availableClasses, report?.classes]);

  const hoveredPoint = hoveredPath
    ? report?.points.find((p) => p.relativePath === hoveredPath) ?? null
    : null;

  return (
    <div className="space-y-6" data-testid="feature-map-view">
      {/* KPI Summary Row */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-4 space-y-1">
          <div className="text-xs text-slate-500 dark:text-slate-400">Unique Projected Clips</div>
          <div className="font-display text-2xl font-bold tabular-nums text-slate-900 dark:text-slate-100">
            {report ? report.totalPoints : '--'}
          </div>
          <div className="text-[11px] text-slate-500">{datasetLabel} · deduplicated geometry</div>
        </div>
        <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-4 space-y-1">
          <div className="text-xs text-slate-500 dark:text-slate-400">PC1 Explained Variance</div>
          <div className="font-display text-2xl font-bold tabular-nums text-violet-600 dark:text-violet-400">
            {report ? `${(report.explainedVarianceRatio[0] * 100).toFixed(1)}%` : '--'}
          </div>
          <div className="text-[11px] text-slate-500">Primary spectral axis</div>
        </div>
        <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-4 space-y-1">
          <div className="text-xs text-slate-500 dark:text-slate-400">PC2 Explained Variance</div>
          <div className="font-display text-2xl font-bold tabular-nums text-blue-600 dark:text-blue-400">
            {report ? `${(report.explainedVarianceRatio[1] * 100).toFixed(1)}%` : '--'}
          </div>
          <div className="text-[11px] text-slate-500">
            Combined {report ? `${(report.totalExplainedVariance * 100).toFixed(1)}%` : '--'} variance
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-4 space-y-1">
          <div className="text-xs text-slate-500 dark:text-slate-400">Misclassified Clips</div>
          <div
            className={`font-display text-2xl font-bold tabular-nums ${
              errorCount > 0 ? 'text-amber-500' : 'text-emerald-600 dark:text-emerald-400'
            }`}
          >
            {report ? errorCount : '--'}
          </div>
          <div className="text-[11px] text-slate-500">
            {report && report.totalPoints > 0
              ? `${(((report.totalPoints - errorCount) / report.totalPoints) * 100).toFixed(1)}% active fit`
              : 'Click any diamond to inspect'}
          </div>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-700 dark:text-red-300"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Scatter + Inspector */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-8 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                <Compass className="h-4 w-4 text-violet-500" />
                <span>2D PCA Acoustic Feature Space</span>
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                40-band standardized MFCC projection · diamonds mark model errors · click any point to play & curate
              </p>
            </div>
            <button
              type="button"
              onClick={() => void loadPca()}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>Recompute</span>
            </button>
          </div>

          {/* Filter toggles */}
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                data-testid="pca-errors-only-toggle"
                checked={errorsOnly}
                onChange={(e) => setErrorsOnly(e.target.checked)}
                className="rounded accent-amber-500"
              />
              <span>Errors Only ({errorCount})</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={showCentroids}
                onChange={(e) => setShowCentroids(e.target.checked)}
                className="rounded accent-violet-600"
              />
              <span>Class Centroids</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={showOutliers}
                onChange={(e) => setShowOutliers(e.target.checked)}
                className="rounded accent-blue-500"
              />
              <span>Outliers</span>
            </label>
            <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-700 dark:text-slate-300">
              <input
                type="checkbox"
                checked={showExcluded}
                onChange={(e) => setShowExcluded(e.target.checked)}
                className="rounded accent-slate-500"
              />
              <span>Excluded</span>
            </label>
          </div>

          {/* Interactive SVG Scatter Plot */}
          <div className="relative rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50/70 dark:bg-[#0B0E14] overflow-hidden">
            {loading && !report ? (
              <div className="flex h-[380px] items-center justify-center text-xs text-slate-500">
                Computing 40-MFCC covariance eigenvectors...
              </div>
            ) : (
              <svg
                viewBox={`0 0 ${width} ${height}`}
                className="w-full h-auto block select-none"
                data-testid="pca-scatter-svg"
                role="img"
                aria-label="2D PCA cluster scatter plot of audio clips"
              >
                {/* Gridlines */}
                {[-0.5, 0, 0.5].map((frac, idx) => {
                  const gx = pad.left + plotW * (0.25 + idx * 0.25);
                  const gy = pad.top + plotH * (0.25 + idx * 0.25);
                  return (
                    <g key={frac}>
                      <line
                        x1={gx}
                        x2={gx}
                        y1={pad.top}
                        y2={pad.top + plotH}
                        stroke="currentColor"
                        className="text-slate-200 dark:text-white/[0.06]"
                        strokeDasharray="3 3"
                      />
                      <line
                        x1={pad.left}
                        x2={pad.left + plotW}
                        y1={gy}
                        y2={gy}
                        stroke="currentColor"
                        className="text-slate-200 dark:text-white/[0.06]"
                        strokeDasharray="3 3"
                      />
                    </g>
                  );
                })}

                {/* Zero origin axes */}
                {bounds.minX < 0 && bounds.maxX > 0 && (
                  <line
                    x1={scaleX(0)}
                    x2={scaleX(0)}
                    y1={pad.top}
                    y2={pad.top + plotH}
                    stroke="currentColor"
                    className="text-slate-300 dark:text-white/[0.15]"
                    strokeWidth={1}
                  />
                )}
                {bounds.minY < 0 && bounds.maxY > 0 && (
                  <line
                    x1={pad.left}
                    x2={pad.left + plotW}
                    y1={scaleY(0)}
                    y2={scaleY(0)}
                    stroke="currentColor"
                    className="text-slate-300 dark:text-white/[0.15]"
                    strokeWidth={1}
                  />
                )}

                {/* Frame */}
                <rect
                  x={pad.left}
                  y={pad.top}
                  width={plotW}
                  height={plotH}
                  fill="none"
                  stroke="currentColor"
                  className="text-slate-300 dark:text-white/[0.12]"
                />

                {/* Axis labels */}
                <text
                  x={pad.left + plotW / 2}
                  y={height - 12}
                  textAnchor="middle"
                  className="fill-slate-500 dark:fill-slate-400 text-[11px] font-mono"
                >
                  PC1 ({report ? `${(report.explainedVarianceRatio[0] * 100).toFixed(1)}%` : '--'} var)
                </text>
                <text
                  x={15}
                  y={pad.top + plotH / 2}
                  textAnchor="middle"
                  transform={`rotate(-90 15 ${pad.top + plotH / 2})`}
                  className="fill-slate-500 dark:fill-slate-400 text-[11px] font-mono"
                >
                  PC2 ({report ? `${(report.explainedVarianceRatio[1] * 100).toFixed(1)}%` : '--'} var)
                </text>

                {/* Clip points */}
                {visiblePoints.map((pt) => {
                  const cx = scaleX(pt.pc1);
                  const cy = scaleY(pt.pc2);
                  const color = classColorMap.get(pt.className) ?? '#8B5CF6';
                  const isSelected = selectedPoint?.relativePath === pt.relativePath;
                  const isHovered = hoveredPath === pt.relativePath;
                  const r = isSelected ? 7.5 : isHovered ? 6.5 : 5;

                  return (
                    <g
                      key={pt.relativePath}
                      className="cursor-pointer"
                      onMouseEnter={() => setHoveredPath(pt.relativePath)}
                      onMouseLeave={() => setHoveredPath(null)}
                      onClick={() => setSelectedPoint(pt)}
                    >
                      {pt.isOutlier && (
                        <circle
                          cx={cx}
                          cy={cy}
                          r={r + 3.5}
                          fill="none"
                          stroke="#F59E0B"
                          strokeWidth={1.2}
                          strokeDasharray="2 2"
                        />
                      )}
                      {isSelected && (
                        <circle
                          cx={cx}
                          cy={cy}
                          r={r + 4}
                          fill="none"
                          stroke="#ffffff"
                          strokeWidth={2}
                          className="dark:opacity-90 opacity-100"
                        />
                      )}
                      {!pt.isCorrect ? (
                        <polygon
                          points={`${cx},${cy - r - 1.5} ${cx + r + 1.5},${cy} ${cx},${cy + r + 1.5} ${cx - r - 1.5},${cy}`}
                          fill={color}
                          fillOpacity={pt.isExcluded ? 0.25 : 0.95}
                          stroke={isSelected ? '#F43F5E' : '#FFFFFF'}
                          strokeWidth={isSelected ? 2 : 1.2}
                        />
                      ) : (
                        <circle
                          cx={cx}
                          cy={cy}
                          r={r}
                          fill={color}
                          fillOpacity={pt.isExcluded ? 0.2 : 0.85}
                          stroke={isSelected ? '#0F172A' : '#FFFFFF'}
                          strokeOpacity={isSelected ? 1 : 0.7}
                          strokeWidth={isSelected ? 2 : 0.9}
                        />
                      )}
                    </g>
                  );
                })}

                {/* Centroid markers */}
                {showCentroids &&
                  report?.centroids
                    .filter((c) => !hiddenClasses.has(c.className))
                    .map((c) => {
                      const cx = scaleX(c.pc1);
                      const cy = scaleY(c.pc2);
                      const color = classColorMap.get(c.className) ?? '#8B5CF6';
                      return (
                        <g key={`centroid-${c.className}`} className="pointer-events-none">
                          <line x1={cx - 7} x2={cx + 7} y1={cy} y2={cy} stroke={color} strokeWidth={2.5} />
                          <line x1={cx} x2={cx} y1={cy - 7} y2={cy + 7} stroke={color} strokeWidth={2.5} />
                          <circle cx={cx} cy={cy} r={10} fill={color} fillOpacity={0.14} stroke={color} strokeWidth={1.2} />
                          <text
                            x={cx}
                            y={cy - 13}
                            textAnchor="middle"
                            className="fill-slate-800 dark:fill-slate-100 text-[10px] font-semibold font-sans"
                          >
                            {c.className}
                          </text>
                        </g>
                      );
                    })}

                {/* Active Audio Studio Clip Overlay */}
                {report?.activeClipPoint && (
                  <g className="pointer-events-none">
                    <circle
                      cx={scaleX(report.activeClipPoint.pc1)}
                      cy={scaleY(report.activeClipPoint.pc2)}
                      r={10}
                      fill="#FACC15"
                      fillOpacity={0.28}
                      stroke="#EAB308"
                      strokeWidth={2}
                    />
                    <text
                      x={scaleX(report.activeClipPoint.pc1)}
                      y={scaleY(report.activeClipPoint.pc2) + 3.5}
                      textAnchor="middle"
                      className="fill-amber-600 dark:fill-amber-300 text-[11px] font-bold"
                    >
                      ★
                    </text>
                  </g>
                )}
              </svg>
            )}

            {/* Hover Tooltip */}
            {hoveredPoint && (
              <div className="pointer-events-none absolute top-3 right-3 rounded-lg border border-slate-200 dark:border-white/[0.12] bg-white/95 dark:bg-[#131720]/95 px-3 py-2 text-[11px] shadow-md space-y-0.5 max-w-[240px]">
                <div className="font-mono font-semibold text-slate-900 dark:text-slate-100 truncate">
                  {hoveredPoint.fileName}
                </div>
                <div className="text-slate-600 dark:text-slate-300">
                  Actual: <strong>{hoveredPoint.className}</strong>
                </div>
                <div className={hoveredPoint.isCorrect ? 'text-emerald-600 dark:text-emerald-400' : 'text-rose-500'}>
                  Predicted: <strong>{hoveredPoint.predictedClass}</strong> ({(hoveredPoint.confidence * 100).toFixed(1)}%)
                </div>
                <div className="font-mono text-[10px] text-slate-400">
                  PC1 {hoveredPoint.pc1.toFixed(2)} · PC2 {hoveredPoint.pc2.toFixed(2)}
                </div>
              </div>
            )}
          </div>

          {/* Interactive Class Legend */}
          <div className="flex flex-wrap items-center gap-2">
            {(report?.classes ?? []).map((cls) => {
              const color = classColorMap.get(cls) ?? '#8B5CF6';
              const hidden = hiddenClasses.has(cls);
              return (
                <button
                  key={cls}
                  type="button"
                  onClick={() => toggleClass(cls)}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition-opacity ${
                    hidden
                      ? 'opacity-40 border-slate-200 dark:border-white/[0.06]'
                      : 'border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#181C26]'
                  }`}
                >
                  <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: color }} />
                  <span className="text-slate-800 dark:text-slate-200">{cls}</span>
                </button>
              );
            })}
            {report?.activeClipPoint && (
              <span className="inline-flex items-center gap-1 text-[11px] text-amber-600 dark:text-amber-400 ml-auto">
                <Star className="h-3 w-3 fill-current" />
                <span>Studio clip: {report.activeClipPoint.fileName}</span>
              </span>
            )}
          </div>
        </div>

        {/* Selected Point Inspector */}
        <div className="xl:col-span-4 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Selected Clip Inspector
          </h3>

          {selectedPoint ? (
            <div className="space-y-4 text-xs">
              <div className="space-y-1 border-b border-slate-100 dark:border-white/[0.06] pb-3">
                <div className="font-mono text-sm font-semibold text-slate-900 dark:text-slate-100 break-all">
                  {selectedPoint.fileName}
                </div>
                <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                  <span>Fold {selectedPoint.fold}</span>
                  <span>·</span>
                  <span>{selectedPoint.durationSeconds?.toFixed(2) ?? '--'}s</span>
                  <span>·</span>
                  <span>RMS {selectedPoint.rmsEnergy?.toFixed(3) ?? '--'}</span>
                </div>
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {selectedPoint.isCorrect ? (
                    <span className="inline-flex items-center gap-1 rounded bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-600 dark:text-emerald-400">
                      <CheckCircle2 className="h-3 w-3" /> Correct
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1 rounded bg-rose-500/10 px-2 py-0.5 text-[10px] font-medium text-rose-600 dark:text-rose-400">
                      <AlertCircle className="h-3 w-3" /> Misclassified
                    </span>
                  )}
                  {selectedPoint.isOutlier && (
                    <span className="rounded bg-amber-500/15 px-2 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-300">
                      Outlier
                    </span>
                  )}
                  {selectedPoint.isExcluded && (
                    <span className="rounded bg-slate-500/20 px-2 py-0.5 text-[10px] font-medium text-slate-600 dark:text-slate-300">
                      Excluded
                    </span>
                  )}
                  {selectedPoint.isRelabeled && (
                    <span className="rounded bg-blue-500/15 px-2 py-0.5 text-[10px] font-medium text-blue-600 dark:text-blue-400">
                      Relabeled
                    </span>
                  )}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-lg bg-slate-50 dark:bg-[#0D1017] p-2.5 border border-slate-200 dark:border-white/[0.06]">
                  <div className="text-[10px] text-slate-500">Current Label</div>
                  <div className="font-semibold text-slate-900 dark:text-slate-100 mt-0.5">
                    {selectedPoint.className}
                  </div>
                </div>
                <div className="rounded-lg bg-slate-50 dark:bg-[#0D1017] p-2.5 border border-slate-200 dark:border-white/[0.06]">
                  <div className="text-[10px] text-slate-500">Model Prediction</div>
                  <div
                    className={`font-semibold mt-0.5 ${
                      selectedPoint.isCorrect
                        ? 'text-violet-600 dark:text-violet-400'
                        : 'text-rose-500'
                    }`}
                  >
                    {selectedPoint.predictedClass} ({(selectedPoint.confidence * 100).toFixed(1)}%)
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-[11px] font-medium text-slate-600 dark:text-slate-400">
                  Audio Preview
                </div>
                <audio
                  key={selectedPoint.relativePath}
                  controls
                  src={`/api/audio?path=${encodeURIComponent(selectedPoint.relativePath)}`}
                  className="w-full h-9"
                />
              </div>

              {/* Inline Active Learning Curation */}
              <div className="space-y-2.5 rounded-lg border border-slate-200 dark:border-white/[0.07] bg-slate-50/70 dark:bg-[#0D1017] p-3">
                <div className="text-[11px] font-semibold text-slate-700 dark:text-slate-300">
                  Quick Curation
                </div>
                <div className="space-y-1">
                  <label className="block text-[10px] text-slate-500">Relabel Class</label>
                  <select
                    aria-label="Relabel selected clip class"
                    disabled={busyAction}
                    value={selectedPoint.className}
                    onChange={(e) => void handleRelabelSelected(e.target.value)}
                    className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#12151C] px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-200"
                  >
                    {classOptions.map((cls) => (
                      <option key={cls} value={cls}>
                        {cls}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    disabled={busyAction}
                    onClick={() => void handleToggleExcludeSelected()}
                    className={`flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium border transition-colors ${
                      selectedPoint.isExcluded
                        ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 hover:bg-emerald-500/20'
                        : 'border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-300 hover:bg-amber-500/20'
                    }`}
                  >
                    {selectedPoint.isExcluded ? (
                      <>
                        <RotateCcw className="h-3.5 w-3.5" />
                        <span>Restore Clip</span>
                      </>
                    ) : (
                      <>
                        <Ban className="h-3.5 w-3.5" />
                        <span>Exclude Clip</span>
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={() => onInspectInStudio(selectedPoint.relativePath)}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 rounded-lg bg-violet-600 px-2.5 py-1.5 text-xs font-semibold text-white hover:bg-violet-500"
                  >
                    <span>Open in Studio</span>
                    <ExternalLink className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="py-10 text-center text-xs text-slate-500 dark:text-slate-400">
              Click any point in the PCA scatter map to inspect its prediction, play audio, or curate its label.
            </div>
          )}
        </div>
      </section>

      {/* Axis Loadings Breakdown */}
      {report && (
        <section className="grid grid-cols-1 md:grid-cols-2 gap-5">
          {[
            { title: 'Top MFCC Bands Driving PC1', items: report.topPc1Bands, color: 'bg-violet-500' },
            { title: 'Top MFCC Bands Driving PC2', items: report.topPc2Bands, color: 'bg-blue-500' },
          ].map((axis) => (
            <div
              key={axis.title}
              className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3"
            >
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                {axis.title}
              </h3>
              <div className="space-y-2">
                {axis.items.map((item) => (
                  <div key={item.bandIndex} className="space-y-1">
                    <div className="flex justify-between text-xs font-mono">
                      <span className="text-slate-700 dark:text-slate-300">MFCC Band {item.bandIndex}</span>
                      <span className={item.loading >= 0 ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400'}>
                        {item.loading >= 0 ? '+' : ''}
                        {item.loading.toFixed(3)}
                      </span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-slate-100 dark:bg-white/[0.06] overflow-hidden">
                      <div
                        className={`h-full rounded-full ${axis.color}`}
                        style={{ width: `${Math.max(4, Math.min(100, item.absLoading * 260))}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </section>
      )}
    </div>
  );
}
