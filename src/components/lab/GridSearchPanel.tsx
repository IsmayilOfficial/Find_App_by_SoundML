import React, { useEffect, useRef, useState } from 'react';
import { Award, CheckCircle2, Play, Sparkles, Square } from 'lucide-react';
import type {
  ArchitectureSpec,
  DatasetId,
  GridSearchJobStatus,
  ModelArchitectureId,
  ModelSummary,
  SplitStrategy,
} from '../../types';
import {
  fetchGridSearchStatus,
  fetchLatestGridSearch,
  promoteGridSearchWinnerRequest,
  startGridSearchRequest,
  stopGridSearchRequest,
} from '../../services/api';

interface GridSearchPanelProps {
  datasetId: DatasetId;
  architectures: Record<ModelArchitectureId, ArchitectureSpec>;
  splitStrategy: SplitStrategy;
  cvFolds: number;
  classWeighted: boolean;
  augmentJitter: boolean;
  disabled: boolean;
  onPromoted: (model: ModelSummary) => void;
}

const LR_OPTIONS = [0.0005, 0.001, 0.0025, 0.005];
const BATCH_OPTIONS = [8, 16, 32, 64];

export function GridSearchPanel({
  datasetId,
  architectures,
  splitStrategy,
  cvFolds,
  classWeighted,
  augmentJitter,
  disabled,
  onPromoted,
}: GridSearchPanelProps) {
  const [selectedArchs, setSelectedArchs] = useState<ModelArchitectureId[]>(['compact_mlp', 'basic_mlp']);
  const [selectedLrs, setSelectedLrs] = useState<number[]>([0.001, 0.0025]);
  const [selectedBatches, setSelectedBatches] = useState<number[]>([16, 32]);
  const [epochs, setEpochs] = useState<number>(45);
  const [job, setJob] = useState<GridSearchJobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [promotingId, setPromotingId] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);

  const clearPoll = () => {
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  useEffect(() => {
    clearPoll();
    setError(null);
    let cancelled = false;
    void fetchLatestGridSearch(datasetId)
      .then((res) => {
        if (cancelled) return;
        setJob(res.job);
        if (res.job?.status === 'running') {
          startPolling(res.job.jobId);
        }
      })
      .catch(() => {
        // Ignore non-fatal fetch error
      });
    return () => {
      cancelled = true;
      clearPoll();
    };
  }, [datasetId]); // eslint-disable-line react-hooks/exhaustive-deps

  const startPolling = (jobId: string) => {
    clearPoll();
    pollRef.current = window.setInterval(async () => {
      try {
        const status = await fetchGridSearchStatus(jobId);
        setJob(status);
        if (status.status !== 'running') {
          clearPoll();
        }
      } catch {
        clearPoll();
      }
    }, 350);
  };

  const toggleArch = (id: ModelArchitectureId) => {
    setSelectedArchs((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((x) => x !== id)
          : prev
        : [...prev, id]
    );
  };

  const toggleLr = (lr: number) => {
    setSelectedLrs((prev) =>
      prev.includes(lr)
        ? prev.length > 1
          ? prev.filter((x) => x !== lr)
          : prev
        : [...prev, lr]
    );
  };

  const toggleBatch = (b: number) => {
    setSelectedBatches((prev) =>
      prev.includes(b)
        ? prev.length > 1
          ? prev.filter((x) => x !== b)
          : prev
        : [...prev, b]
    );
  };

  const totalCombos = Math.min(12, selectedArchs.length * selectedLrs.length * selectedBatches.length);
  const rawCombos = selectedArchs.length * selectedLrs.length * selectedBatches.length;
  const isRunning = job?.status === 'running';

  const handleStart = async () => {
    setError(null);
    try {
      const started = await startGridSearchRequest({
        datasetId,
        architectures: selectedArchs,
        learningRates: selectedLrs,
        batchSizes: selectedBatches,
        epochs,
        splitStrategy,
        cvFolds: splitStrategy === 'kfold_cv' ? cvFolds : undefined,
        classWeighted,
        augmentJitter,
      });
      setJob(started);
      startPolling(started.jobId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start grid search');
    }
  };

  const handleStop = async () => {
    if (!job) return;
    try {
      const updated = await stopGridSearchRequest(job.jobId);
      setJob(updated);
    } catch {
      // Ignore stop race
    }
  };

  const handlePromote = async (configId: string) => {
    if (!job) return;
    setPromotingId(configId);
    setError(null);
    try {
      const res = await promoteGridSearchWinnerRequest(job.jobId, configId);
      setJob(res.job);
      onPromoted(res.model);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to promote grid candidate');
    } finally {
      setPromotingId(null);
    }
  };

  const pct =
    job && job.totalConfigs > 0 ? Math.round((job.completedConfigs / job.totalConfigs) * 100) : 0;

  return (
    <section
      data-testid="grid-search-panel"
      className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-violet-500" />
            <span>Automated Hyperparameter Grid Search Leaderboard</span>
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Sweep architectures, learning rates & batch sizes using active split ({splitStrategy === 'kfold_cv' ? `${cvFolds}-fold CV` : splitStrategy.replace(/_/g, ' ')}) and promote the winning model
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            data-testid="start-grid-search-btn"
            disabled={disabled || isRunning}
            onClick={() => void handleStart()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            <span>{isRunning ? 'Sweeping...' : `Run Sweep (${totalCombos} configs)`}</span>
          </button>

          {isRunning && (
            <button
              type="button"
              onClick={() => void handleStop()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-1.5 text-xs font-semibold text-red-600 dark:text-red-400 hover:bg-red-500/20"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              <span>Stop</span>
            </button>
          )}
        </div>
      </div>

      {/* Selector Grid */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-3 rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] p-3.5 text-xs">
        <div className="md:col-span-5 space-y-1.5">
          <div className="text-[11px] font-medium text-slate-500">Architectures</div>
          <div className="flex flex-wrap gap-1.5">
            {Object.values(architectures).map((arch) => {
              const active = selectedArchs.includes(arch.id);
              return (
                <button
                  key={arch.id}
                  type="button"
                  disabled={isRunning}
                  onClick={() => toggleArch(arch.id)}
                  className={`rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                    active
                      ? 'border-violet-500 bg-violet-600/15 text-violet-700 dark:text-violet-300'
                      : 'border-slate-200 dark:border-white/[0.08] text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {arch.id === 'basic_mlp'
                    ? 'Standard MLP'
                    : arch.id === 'compact_mlp'
                      ? 'Compact MLP'
                      : 'Deep MLP'}
                </button>
              );
            })}
          </div>
        </div>

        <div className="md:col-span-3 space-y-1.5">
          <div className="text-[11px] font-medium text-slate-500">Learning Rates</div>
          <div className="flex flex-wrap gap-1.5">
            {LR_OPTIONS.map((lr) => {
              const active = selectedLrs.includes(lr);
              return (
                <button
                  key={lr}
                  type="button"
                  disabled={isRunning}
                  onClick={() => toggleLr(lr)}
                  className={`rounded-md border px-2 py-1 font-mono text-[11px] transition-colors ${
                    active
                      ? 'border-blue-500 bg-blue-600/15 text-blue-700 dark:text-blue-300'
                      : 'border-slate-200 dark:border-white/[0.08] text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {lr}
                </button>
              );
            })}
          </div>
        </div>

        <div className="md:col-span-2 space-y-1.5">
          <div className="text-[11px] font-medium text-slate-500">Batch Sizes</div>
          <div className="flex flex-wrap gap-1.5">
            {BATCH_OPTIONS.map((b) => {
              const active = selectedBatches.includes(b);
              return (
                <button
                  key={b}
                  type="button"
                  disabled={isRunning}
                  onClick={() => toggleBatch(b)}
                  className={`rounded-md border px-2 py-1 font-mono text-[11px] transition-colors ${
                    active
                      ? 'border-emerald-500 bg-emerald-600/15 text-emerald-700 dark:text-emerald-300'
                      : 'border-slate-200 dark:border-white/[0.08] text-slate-600 dark:text-slate-400'
                  }`}
                >
                  {b}
                </button>
              );
            })}
          </div>
        </div>

        <div className="md:col-span-2 space-y-1.5">
          <label htmlFor="grid-epochs" className="block text-[11px] font-medium text-slate-500">
            Epochs / Run
          </label>
          <input
            id="grid-epochs"
            type="number"
            min={10}
            max={120}
            disabled={isRunning}
            value={epochs}
            onChange={(e) => setEpochs(Math.max(10, Math.min(120, Number(e.target.value) || 45)))}
            className="w-full rounded-md border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#12151C] px-2.5 py-1 font-mono text-xs tabular-nums"
          />
          {rawCombos > 12 && (
            <div className="text-[10px] text-amber-500">Capped at 12 of {rawCombos}</div>
          )}
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
          {error}
        </div>
      )}

      {/* Progress */}
      {job && (isRunning || job.status === 'failed') && (
        <div className="space-y-1.5">
          <div className="flex justify-between text-xs font-mono">
            <span className="text-slate-700 dark:text-slate-200">
              {isRunning
                ? `Evaluating ${job.completedConfigs + 1}/${job.totalConfigs}: ${job.currentConfigLabel ?? 'starting...'}`
                : `Sweep ${job.status}: ${job.error ?? ''}`}
            </span>
            <span className="text-violet-600 dark:text-violet-400">{pct}%</span>
          </div>
          <div className="h-2 w-full rounded-full bg-slate-200 dark:bg-white/[0.08] overflow-hidden">
            <div
              className="h-full rounded-full bg-gradient-to-r from-violet-600 to-blue-500 transition-all duration-200"
              style={{ width: `${Math.max(5, pct)}%` }}
            />
          </div>
        </div>
      )}

      {/* Leaderboard Table */}
      {job && job.results.length > 0 && (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs" data-testid="grid-search-leaderboard">
            <thead>
              <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500 dark:text-slate-400">
                <th className="py-2 pr-2 font-medium">Rank</th>
                <th className="py-2 px-2 font-medium">Architecture</th>
                <th className="py-2 px-2 font-medium text-right">LR</th>
                <th className="py-2 px-2 font-medium text-right">Batch</th>
                <th className="py-2 px-2 font-medium text-right">Macro F1</th>
                <th className="py-2 px-2 font-medium text-right">Val Acc</th>
                <th className="py-2 px-2 font-medium text-right">Val Loss</th>
                <th className="py-2 px-2 font-medium text-right">Best Ep</th>
                <th className="py-2 px-2 font-medium text-right">Time</th>
                <th className="py-2 pl-2 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05] font-mono tabular-nums">
              {job.results.map((row) => (
                <tr
                  key={row.configId}
                  className={
                    row.rank === 1
                      ? 'bg-violet-500/5'
                      : undefined
                  }
                >
                  <td className="py-2 pr-2 font-semibold">
                    {row.rank === 1 ? (
                      <span className="inline-flex items-center gap-1 text-amber-500">
                        <Award className="h-3.5 w-3.5" /> #{row.rank}
                      </span>
                    ) : (
                      `#${row.rank}`
                    )}
                  </td>
                  <td className="py-2 px-2 font-sans font-medium text-slate-800 dark:text-slate-200">
                    {row.architectureName}
                  </td>
                  <td className="py-2 px-2 text-right">{row.learningRate}</td>
                  <td className="py-2 px-2 text-right">{row.batchSize}</td>
                  <td className="py-2 px-2 text-right font-semibold text-violet-600 dark:text-violet-400">
                    {(row.macroF1 * 100).toFixed(1)}%
                  </td>
                  <td className="py-2 px-2 text-right">{(row.testAccuracy * 100).toFixed(1)}%</td>
                  <td className="py-2 px-2 text-right text-slate-500">{row.finalTestLoss.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right text-slate-500">{row.bestEpoch}</td>
                  <td className="py-2 px-2 text-right text-slate-400">{(row.durationMs / 1000).toFixed(2)}s</td>
                  <td className="py-2 pl-2 text-right font-sans">
                    {row.promoted ? (
                      <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-600 dark:text-emerald-400">
                        <CheckCircle2 className="h-3.5 w-3.5" /> Active
                      </span>
                    ) : (
                      <button
                        type="button"
                        disabled={isRunning || promotingId === row.configId}
                        onClick={() => void handlePromote(row.configId)}
                        className="rounded border border-violet-500/40 bg-violet-500/10 px-2 py-0.5 text-[11px] font-medium text-violet-700 dark:text-violet-300 hover:bg-violet-500/20 disabled:opacity-40"
                      >
                        {promotingId === row.configId ? 'Promoting...' : 'Promote'}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
