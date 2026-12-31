import React, { useState } from 'react';
import {
  AlertTriangle,
  BookmarkPlus,
  Cpu,
  Download,
  Layers,
  Play,
  RotateCcw,
  ShieldCheck,
  Square,
} from 'lucide-react';
import type {
  ArchitectureSpec,
  DatasetOverview,
  ExperimentRecord,
  ModelArchitectureId,
  ModelSummary,
  SplitStrategy,
  TrainingJobStatus,
} from '../types';
import { getModelExportUrl } from '../services/api';
import { ConfusionMatrixGrid, TrainingHistorySvgChart } from '../components/charts/TrainingCharts';
import { GridSearchPanel } from '../components/lab/GridSearchPanel';

interface MlLabViewProps {
  overview: DatasetOverview;
  trainingJob: TrainingJobStatus | null;
  experiments: ExperimentRecord[];
  onStartTraining: (config: {
    epochs: number;
    batchSize: number;
    learningRate: number;
    architectureId: ModelArchitectureId;
    splitStrategy: SplitStrategy;
    cvFolds?: number;
    classWeighted?: boolean;
    augmentJitter?: boolean;
    experimentName?: string;
  }) => void;
  onStopTraining: () => void;
  onResetModel: () => void;
  onSaveSnapshot: (name: string) => void;
  onModelPromoted?: (model: ModelSummary) => void;
}

export function MlLabView({
  overview,
  trainingJob,
  experiments,
  onStartTraining,
  onStopTraining,
  onResetModel,
  onSaveSnapshot,
  onModelPromoted,
}: MlLabViewProps) {
  const { model, architectures } = overview;

  const [epochs, setEpochs] = useState<number>(overview.datasetId === 'datasetM2' ? 60 : 75);
  const [batchSize, setBatchSize] = useState<number>(32);
  const [learningRate, setLearningRate] = useState<number>(0.0025);
  const [architectureId, setArchitectureId] = useState<ModelArchitectureId>('basic_mlp');
  const [splitStrategy, setSplitStrategy] = useState<SplitStrategy>('deduplicated_80_20');
  const [cvFolds, setCvFolds] = useState<number>(5);
  const [classWeighted, setClassWeighted] = useState<boolean>(true);
  const [augmentJitter, setAugmentJitter] = useState<boolean>(true);
  const [experimentName, setExperimentName] = useState<string>('');
  const [snapshotSavedMsg, setSnapshotSavedMsg] = useState<string | null>(null);

  const isRunning = trainingJob?.status === 'running';
  const liveHistory = isRunning && trainingJob.history.length > 0 ? trainingJob.history : model.history;
  const progressPct =
    isRunning && trainingJob.totalSteps > 0
      ? Math.round((trainingJob.currentStep / trainingJob.totalSteps) * 100)
      : isRunning && trainingJob.totalEpochs > 0
        ? Math.round((trainingJob.currentEpoch / trainingJob.totalEpochs) * 100)
        : 0;

  const splitBadgeText =
    model.splitStrategy === 'kfold_cv' && model.cvSummary
      ? `${model.cvSummary.k}-Fold Stratified CV`
      : model.splitStrategy === 'random_80_20'
        ? 'Random 80/20 (Legacy)'
        : 'Deduplicated 80/20';

  const archList: ArchitectureSpec[] = Object.values(architectures);
  const selectedArch = architectures[architectureId] ?? archList[0];

  const handleSaveSnapshot = () => {
    const label =
      experimentName.trim() ||
      `${overview.datasetId} · ${model.architectureName} (${(model.testAccuracy * 100).toFixed(1)}%)`;
    onSaveSnapshot(label);
    setSnapshotSavedMsg('Snapshot saved to Experiments');
    window.setTimeout(() => setSnapshotSavedMsg(null), 2500);
  };

  return (
    <div className="space-y-6">
      {/* Top Config + Live Status */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Training Configuration */}
        <div className="xl:col-span-5 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Training Configuration
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Sequential MLP preserved by default · Real Adam backpropagation
              </p>
            </div>
            <Cpu className="h-4 w-4 text-violet-500" />
          </div>

          <div className="space-y-3">
            <div>
              <label
                htmlFor="arch-select"
                className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
              >
                Model Architecture
              </label>
              <select
                id="arch-select"
                value={architectureId}
                disabled={isRunning}
                onChange={(e) => setArchitectureId(e.target.value as ModelArchitectureId)}
                className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-3 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-500"
              >
                {archList.map((arch) => (
                  <option key={arch.id} value={arch.id}>
                    {arch.name}
                  </option>
                ))}
              </select>
              {selectedArch && (
                <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                  {selectedArch.description}
                </p>
              )}
            </div>

            <div className={splitStrategy === 'kfold_cv' ? 'grid grid-cols-3 gap-3' : ''}>
              <div className={splitStrategy === 'kfold_cv' ? 'col-span-2' : ''}>
                <label
                  htmlFor="split-select"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
                >
                  Validation Split Strategy
                </label>
                <select
                  id="split-select"
                  data-testid="split-strategy-select"
                  value={splitStrategy}
                  disabled={isRunning}
                  onChange={(e) => setSplitStrategy(e.target.value as SplitStrategy)}
                  className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-3 py-2 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:border-violet-500"
                >
                  <option value="deduplicated_80_20">Deduplicated 80/20 (Recommended)</option>
                  <option value="kfold_cv">Stratified K-Fold Cross-Validation</option>
                  <option value="random_80_20">Random 80/20 (Legacy — Leakage Check)</option>
                </select>
              </div>
              {splitStrategy === 'kfold_cv' && (
                <div>
                  <label
                    htmlFor="cv-folds-select"
                    className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
                  >
                    Folds (K)
                  </label>
                  <select
                    id="cv-folds-select"
                    data-testid="cv-folds-select"
                    value={cvFolds}
                    disabled={isRunning}
                    onChange={(e) => setCvFolds(Number(e.target.value))}
                    className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-2 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100"
                  >
                    {[3, 5, 10].map((k) => (
                      <option key={k} value={k}>
                        {k}-Fold
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div>
                <label
                  htmlFor="epochs-input"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
                >
                  Epochs
                </label>
                <input
                  id="epochs-input"
                  type="number"
                  min={10}
                  max={250}
                  value={epochs}
                  disabled={isRunning}
                  onChange={(e) => setEpochs(Math.max(10, Math.min(250, Number(e.target.value) || 60)))}
                  className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100"
                />
              </div>

              <div>
                <label
                  htmlFor="batch-select"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
                >
                  Batch Size
                </label>
                <select
                  id="batch-select"
                  value={batchSize}
                  disabled={isRunning}
                  onChange={(e) => setBatchSize(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100"
                >
                  {[8, 16, 32, 64].map((b) => (
                    <option key={b} value={b}>
                      {b}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label
                  htmlFor="lr-select"
                  className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
                >
                  Learning Rate
                </label>
                <select
                  id="lr-select"
                  value={learningRate}
                  disabled={isRunning}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 font-mono text-xs tabular-nums text-slate-900 dark:text-slate-100"
                >
                  {[0.0005, 0.001, 0.0025, 0.005].map((lr) => (
                    <option key={lr} value={lr}>
                      {lr}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Regularization & Imbalance Controls */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 rounded-lg border border-slate-200 dark:border-white/[0.08] bg-slate-50 dark:bg-[#0D1017] p-3">
              <label className="flex items-start gap-2 text-xs text-slate-700 dark:text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="class-weighted-toggle"
                  checked={classWeighted}
                  disabled={isRunning}
                  onChange={(e) => setClassWeighted(e.target.checked)}
                  className="mt-0.5 rounded accent-violet-600"
                />
                <span>
                  <span className="font-medium block">Class-Weighted Loss</span>
                  <span className="text-[10px] text-slate-500 dark:text-slate-400">
                    Inverse-frequency balancing [0.5–4.0x]
                  </span>
                </span>
              </label>

              <label className="flex items-start gap-2 text-xs text-slate-700 dark:text-slate-200 cursor-pointer">
                <input
                  type="checkbox"
                  data-testid="augment-jitter-toggle"
                  checked={augmentJitter}
                  disabled={isRunning}
                  onChange={(e) => setAugmentJitter(e.target.checked)}
                  className="mt-0.5 rounded accent-violet-600"
                />
                <span>
                  <span className="font-medium block">MFCC Jitter Augmentation</span>
                  <span className="text-[10px] text-slate-500 dark:text-slate-400">
                    Train-only noise + 3% band dropout
                  </span>
                </span>
              </label>
            </div>

            <div>
              <label
                htmlFor="exp-name-input"
                className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
              >
                Experiment Label (Optional)
              </label>
              <input
                id="exp-name-input"
                type="text"
                value={experimentName}
                disabled={isRunning}
                onChange={(e) => setExperimentName(e.target.value)}
                placeholder="e.g. Fine-tuned LR 0.0025 sweep"
                className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-3 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400"
              />
            </div>

            {/* Action Buttons */}
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                data-testid="start-training-btn"
                disabled={isRunning}
                onClick={() =>
                  onStartTraining({
                    epochs,
                    batchSize,
                    learningRate,
                    architectureId,
                    splitStrategy,
                    cvFolds: splitStrategy === 'kfold_cv' ? cvFolds : undefined,
                    classWeighted,
                    augmentJitter,
                    experimentName: experimentName.trim() || undefined,
                  })
                }
                className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5 fill-current" />
                <span>{isRunning ? 'Training...' : 'Start Training'}</span>
              </button>

              <button
                type="button"
                data-testid="stop-training-btn"
                disabled={!isRunning}
                onClick={onStopTraining}
                className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs font-semibold text-red-600 dark:text-red-400 hover:bg-red-500/20 disabled:opacity-40"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                <span>Stop</span>
              </button>

              <button
                type="button"
                data-testid="reset-model-btn"
                disabled={isRunning}
                onClick={onResetModel}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-40"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>Reset Default</span>
              </button>

              <button
                type="button"
                disabled={isRunning}
                onClick={handleSaveSnapshot}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-2 text-xs font-medium text-blue-600 dark:text-blue-400 hover:bg-blue-500/10 disabled:opacity-40"
              >
                <BookmarkPlus className="h-3.5 w-3.5" />
                <span>Save Snapshot</span>
              </button>

              <a
                href={getModelExportUrl(overview.datasetId)}
                download
                data-testid="lab-export-model-btn"
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Export Model JSON</span>
              </a>
            </div>

            {snapshotSavedMsg && (
              <div className="text-xs font-medium text-emerald-600 dark:text-emerald-400">
                {snapshotSavedMsg}
              </div>
            )}
          </div>

          {/* Live Progress Bar */}
          {trainingJob && (
            <div className="rounded-lg border border-slate-200 dark:border-white/[0.07] bg-slate-50 dark:bg-[#0D1017] p-3 space-y-2">
              <div className="flex items-center justify-between text-xs font-mono tabular-nums">
                <span className="font-semibold text-slate-700 dark:text-slate-200">
                  {trainingJob.status === 'running'
                    ? trainingJob.totalFolds > 1
                      ? `Fold ${trainingJob.currentFold}/${trainingJob.totalFolds} · Ep ${trainingJob.currentEpoch}/${trainingJob.totalEpochs}`
                      : `Epoch ${trainingJob.currentEpoch} / ${trainingJob.totalEpochs}`
                    : `Last Job: ${trainingJob.status} (${trainingJob.currentEpoch} ep${trainingJob.totalFolds > 1 ? ` × ${trainingJob.totalFolds} folds` : ''})`}
                </span>
                <span className="text-violet-600 dark:text-violet-400">
                  {trainingJob.latestMetric
                    ? `Val Acc ${(trainingJob.latestMetric.valAccuracy * 100).toFixed(1)}% · Loss ${trainingJob.latestMetric.valLoss.toFixed(3)}`
                    : `${progressPct}%`}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-white/[0.08]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-violet-600 to-blue-500 transition-all duration-150"
                  style={{
                    width: `${
                      trainingJob.status === 'completed'
                        ? 100
                        : Math.max(4, progressPct)
                    }%`,
                  }}
                />
              </div>
            </div>
          )}
        </div>

        {/* Live Loss & Accuracy Curves */}
        <div className="xl:col-span-7 grid grid-cols-1 md:grid-cols-2 gap-5">
          <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Accuracy Curve
              </h3>
              <span className="font-mono text-xs tabular-nums text-violet-600 dark:text-violet-400">
                Val {(model.testAccuracy * 100).toFixed(1)}%
              </span>
            </div>
            <TrainingHistorySvgChart history={liveHistory} mode="accuracy" />
            <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
              <span>Blue: Train Accuracy</span>
              <span>Violet: Validation Accuracy</span>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Loss Curve
              </h3>
              <span className="font-mono text-xs tabular-nums text-blue-600 dark:text-blue-400">
                Best Epoch {model.bestEpoch}
              </span>
            </div>
            <TrainingHistorySvgChart history={liveHistory} mode="loss" />
            <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
              <span>Blue: Train Loss ({model.finalTrainLoss.toFixed(3)})</span>
              <span>Violet: Val Loss ({model.finalTestLoss.toFixed(3)})</span>
            </div>
          </div>

          {/* Summary Strip */}
          <div className="md:col-span-2 grid grid-cols-2 sm:grid-cols-4 gap-3">
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-3.5">
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Macro Precision</div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-slate-900 dark:text-slate-100">
                {(model.macroPrecision * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-3.5">
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Macro Recall</div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-slate-900 dark:text-slate-100">
                {(model.macroRecall * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-3.5">
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Macro F1-Score</div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-violet-600 dark:text-violet-400">
                {(model.macroF1 * 100).toFixed(1)}%
              </div>
            </div>
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-3.5">
              <div className="text-[11px] text-slate-500 dark:text-slate-400">Total Parameters</div>
              <div className="mt-1 font-mono text-lg font-bold tabular-nums text-blue-600 dark:text-blue-400">
                {model.totalParams.toLocaleString()}
              </div>
            </div>
          </div>

          {/* Data Leakage & Split Integrity Callout */}
          <div
            data-testid="leakage-banner"
            className={`md:col-span-2 flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-3 text-xs ${
              model.leakageCount > 0
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-200'
                : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-800 dark:text-emerald-200'
            }`}
          >
            <div className="flex items-center gap-2.5">
              {model.leakageCount > 0 ? (
                <AlertTriangle className="h-4 w-4 shrink-0 text-amber-500" />
              ) : (
                <ShieldCheck className="h-4 w-4 shrink-0 text-emerald-500" />
              )}
              <div>
                <span className="font-semibold">{splitBadgeText}</span>
                <span className="mx-1.5 opacity-50">·</span>
                {model.leakageCount > 0 ? (
                  <span>
                    <strong>{model.leakageCount}</strong> of {model.testSamples} validation sample(s) overlap with training (duplicate leakage detected).
                  </span>
                ) : (
                  <span>
                    0 train/val overlap · {model.uniqueSamples}/{model.totalInputSamples} unique clips
                    {model.duplicatesRemoved > 0 ? ` (${model.duplicatesRemoved} duplicates removed)` : ''}
                  </span>
                )}
                <span className="mx-1.5 opacity-50">·</span>
                <span className="font-mono text-[11px]">
                  {model.classWeighted ? 'Class-Weighted' : 'Uniform'} ·{' '}
                  {model.augmentJitter ? 'MFCC Jitter On' : 'No Jitter'}
                </span>
              </div>
            </div>
            {model.cvSummary && (
              <div className="font-mono font-semibold tabular-nums">
                CV {(model.cvSummary.meanValAccuracy * 100).toFixed(1)}% ± {(model.cvSummary.stdValAccuracy * 100).toFixed(1)}%
              </div>
            )}
          </div>
        </div>
      </section>

      {/* K-Fold Cross-Validation Breakdown Table */}
      {model.cvSummary && (
        <section
          data-testid="cv-summary-panel"
          className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                {model.cvSummary.k}-Fold Stratified Cross-Validation Results
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Standardization fit strictly inside each fold&apos;s training split · Best fold deployed for inference
              </p>
            </div>
            <div className="font-mono text-xs tabular-nums text-violet-600 dark:text-violet-400 font-semibold">
              Mean Acc {(model.cvSummary.meanValAccuracy * 100).toFixed(1)}% ± {(model.cvSummary.stdValAccuracy * 100).toFixed(1)}%
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-3 font-medium">Fold</th>
                  <th className="py-2 px-2 font-medium text-right">Train</th>
                  <th className="py-2 px-2 font-medium text-right">Val</th>
                  <th className="py-2 px-2 font-medium text-right">Best Ep</th>
                  <th className="py-2 px-2 font-medium text-right">Val Acc</th>
                  <th className="py-2 px-2 font-medium text-right">Macro F1</th>
                  <th className="py-2 pl-2 font-medium text-right">Val Loss</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05] font-mono tabular-nums">
                {model.cvSummary.folds.map((f) => (
                  <tr key={f.fold}>
                    <td className="py-2 pr-3 font-medium text-slate-800 dark:text-slate-200">
                      Fold {f.fold}
                    </td>
                    <td className="py-2 px-2 text-right text-slate-500">{f.trainSamples}</td>
                    <td className="py-2 px-2 text-right text-slate-500">{f.valSamples}</td>
                    <td className="py-2 px-2 text-right text-slate-500">{f.bestEpoch}</td>
                    <td className="py-2 px-2 text-right font-semibold text-violet-600 dark:text-violet-400">
                      {(f.valAccuracy * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-2 text-right text-blue-600 dark:text-blue-400">
                      {(f.macroF1 * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 pl-2 text-right text-slate-600 dark:text-slate-300">
                      {f.valLoss.toFixed(4)}
                    </td>
                  </tr>
                ))}
                <tr className="bg-slate-50 dark:bg-white/[0.03] font-semibold">
                  <td className="py-2 pr-3 font-sans text-slate-900 dark:text-slate-100">Mean ± Std</td>
                  <td className="py-2 px-2 text-right text-slate-500">--</td>
                  <td className="py-2 px-2 text-right text-slate-500">{model.testSamples}</td>
                  <td className="py-2 px-2 text-right text-slate-500">--</td>
                  <td className="py-2 px-2 text-right text-violet-600 dark:text-violet-400">
                    {(model.cvSummary.meanValAccuracy * 100).toFixed(1)}% ± {(model.cvSummary.stdValAccuracy * 100).toFixed(1)}%
                  </td>
                  <td className="py-2 px-2 text-right text-blue-600 dark:text-blue-400">
                    {(model.cvSummary.meanMacroF1 * 100).toFixed(1)}% ± {(model.cvSummary.stdMacroF1 * 100).toFixed(1)}%
                  </td>
                  <td className="py-2 pl-2 text-right text-slate-700 dark:text-slate-200">
                    {model.cvSummary.meanValLoss.toFixed(4)} ± {model.cvSummary.stdValLoss.toFixed(4)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Confusion Matrix + Per-Class Precision/Recall/F1 */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Validation Confusion Matrix
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {model.cvSummary
                ? `Pooled out-of-fold predictions across ${model.testSamples} unique samples (${model.cvSummary.k}-fold CV)`
                : `Evaluated on ${model.testSamples} held-out validation samples (${splitBadgeText})`}
            </p>
          </div>
          <ConfusionMatrixGrid classes={model.classes} matrix={model.confusionMatrix} />
        </div>

        <div className="lg:col-span-6 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Per-Class Precision, Recall & F1-Score
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Weighted F1: {(model.weightedF1 * 100).toFixed(1)}% · Training duration {model.durationMs} ms
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-3 font-medium">Class</th>
                  <th className="py-2 px-2 font-medium text-right">Support</th>
                  <th className="py-2 px-2 font-medium text-right">Precision</th>
                  <th className="py-2 px-2 font-medium text-right">Recall</th>
                  <th className="py-2 pl-2 font-medium text-right">F1-Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05]">
                {model.perClassMetrics.map((m) => (
                  <tr key={m.className}>
                    <td className="py-2.5 pr-3 font-medium text-slate-800 dark:text-slate-200">
                      {m.className}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-500">
                      {m.support}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                      {(m.precision * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                      {(m.recall * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 pl-2 text-right font-mono tabular-nums font-semibold text-violet-600 dark:text-violet-400">
                      {(m.f1Score * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Neural Network Architecture + Recent Experiment Runs */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Network Topology · {model.architectureName}
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400 font-mono">
                Input(40) → {model.totalParams.toLocaleString()} trainable parameters
              </p>
            </div>
            <Layers className="h-4 w-4 text-blue-500" />
          </div>

          <div className="space-y-2">
            {model.architecture.map((layer) => (
              <div
                key={layer.name}
                className="flex items-center justify-between rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-3">
                  <span className="font-mono font-semibold text-violet-600 dark:text-violet-400">
                    {layer.name}
                  </span>
                  <span className="text-slate-600 dark:text-slate-300">
                    {layer.type}
                    {layer.activation ? ` (${layer.activation})` : ''}
                    {layer.rate ? ` (p=${layer.rate})` : ''}
                  </span>
                </div>
                <div className="flex items-center gap-4 font-mono tabular-nums text-slate-500 dark:text-slate-400">
                  <span>{layer.outputShape}</span>
                  <span className="w-20 text-right font-semibold text-slate-800 dark:text-slate-200">
                    {layer.params.toLocaleString()}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="lg:col-span-6 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Experiment Comparison History
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Compare parameter sweeps across saved runs
            </p>
          </div>

          <div className="overflow-x-auto max-h-64 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-2 font-medium">Run</th>
                  <th className="py-2 px-2 font-medium">Split</th>
                  <th className="py-2 px-2 font-medium text-right">Leaked</th>
                  <th className="py-2 px-2 font-medium text-right">Val Acc</th>
                  <th className="py-2 pl-2 font-medium text-right">Macro F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05]">
                {experiments.map((exp) => (
                  <tr key={exp.id}>
                    <td className="py-2 pr-2 font-medium text-slate-800 dark:text-slate-200 max-w-[180px] truncate">
                      {exp.name}
                    </td>
                    <td className="py-2 px-2 font-mono text-[11px] text-slate-500">
                      {exp.model.splitStrategy === 'kfold_cv'
                        ? `${exp.model.cvSummary?.k ?? 5}-fold`
                        : exp.model.splitStrategy === 'random_80_20'
                          ? 'random'
                          : 'dedup'}
                    </td>
                    <td
                      className={`py-2 px-2 text-right font-mono tabular-nums ${
                        exp.model.leakageCount > 0 ? 'text-amber-500 font-semibold' : 'text-emerald-600 dark:text-emerald-400'
                      }`}
                    >
                      {exp.model.leakageCount}
                    </td>
                    <td className="py-2 px-2 text-right font-mono tabular-nums font-semibold text-blue-600 dark:text-blue-400">
                      {(exp.model.testAccuracy * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 pl-2 text-right font-mono tabular-nums font-semibold text-violet-600 dark:text-violet-400">
                      {(exp.model.macroF1 * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Automated Hyperparameter Grid Search Leaderboard */}
      <GridSearchPanel
        datasetId={overview.datasetId}
        architectures={architectures}
        splitStrategy={splitStrategy}
        cvFolds={cvFolds}
        classWeighted={classWeighted}
        augmentJitter={augmentJitter}
        disabled={isRunning}
        onPromoted={(model) => onModelPromoted?.(model)}
      />
    </div>
  );
}
