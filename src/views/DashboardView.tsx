import React from 'react';
import {
  Activity,
  ArrowRight,
  AudioLines,
  BrainCircuit,
  CheckCircle2,
  Database,
  Layers,
  ShieldCheck,
} from 'lucide-react';
import type {
  ActivityEvent,
  DatasetOverview,
  ExperimentRecord,
  NavRoute,
  PredictionHistoryEntry,
  TrainingJobStatus,
} from '../types';
import { ClassDistributionBars, TrainingHistorySvgChart } from '../components/charts/TrainingCharts';

interface DashboardViewProps {
  overview: DatasetOverview;
  experiments: ExperimentRecord[];
  predictionHistory: PredictionHistoryEntry[];
  activityEvents: ActivityEvent[];
  trainingJob: TrainingJobStatus | null;
  onNavigate: (route: NavRoute) => void;
}

export function DashboardView({
  overview,
  experiments,
  predictionHistory,
  activityEvents,
  trainingJob,
  onNavigate,
}: DashboardViewProps) {
  const { model, quality } = overview;
  const latestPred = predictionHistory[0] ?? null;
  const isTraining = trainingJob?.status === 'running';
  const displayedHistory = isTraining && trainingJob.history.length > 0 ? trainingJob.history : model.history;

  const kpis = [
    {
      label: 'Total Audio Samples',
      value: `${overview.validFiles}`,
      detail: `${overview.totalRows} CSV rows · ${overview.missingFiles} missing`,
      icon: AudioLines,
      accent: 'text-blue-600 dark:text-blue-400',
    },
    {
      label: 'Target Classes',
      value: `${model.classes.length}`,
      detail: `Balance ratio ${quality.classBalanceRatio.toFixed(2)}`,
      icon: Layers,
      accent: 'text-violet-600 dark:text-violet-400',
    },
    {
      label: 'Dataset Health',
      value: `${quality.healthScore}/100`,
      detail: `${quality.duplicateRecordCount} duplicates · ${quality.outliers.length} outliers`,
      icon: ShieldCheck,
      accent: quality.healthScore >= 80 ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400',
    },
    {
      label: model.cvSummary ? `CV Accuracy (${model.cvSummary.k}-Fold)` : 'Validation Accuracy',
      value: model.cvSummary
        ? `${(model.cvSummary.meanValAccuracy * 100).toFixed(1)}%`
        : `${(model.testAccuracy * 100).toFixed(1)}%`,
      detail:
        model.leakageCount > 0
          ? `${model.leakageCount} leaked · switch split in ML Lab`
          : model.cvSummary
            ? `±${(model.cvSummary.stdValAccuracy * 100).toFixed(1)}% · Macro F1 ${(model.macroF1 * 100).toFixed(1)}%`
            : `Dedup split · Macro F1 ${(model.macroF1 * 100).toFixed(1)}%`,
      icon: CheckCircle2,
      accent: model.leakageCount > 0 ? 'text-amber-500' : 'text-violet-600 dark:text-violet-400',
    },
    {
      label: 'Validation Loss',
      value: model.finalTestLoss.toFixed(4),
      detail: `Best epoch ${model.bestEpoch}/${model.epochsTrained}`,
      icon: BrainCircuit,
      accent: 'text-blue-600 dark:text-blue-400',
    },
    {
      label: 'Training Status',
      value: isTraining ? `${trainingJob.currentEpoch}/${trainingJob.totalEpochs}` : 'Ready',
      detail: isTraining ? 'Live epoch optimization' : `${model.architectureName}`,
      icon: Activity,
      accent: isTraining ? 'text-amber-500' : 'text-emerald-600 dark:text-emerald-400',
    },
  ];

  return (
    <div className="space-y-6">
      {/* KPI Row */}
      <section aria-label="Key metrics" className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-6 gap-4">
        {kpis.map((kpi) => {
          const Icon = kpi.icon;
          return (
            <div
              key={kpi.label}
              className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-4 space-y-2.5"
            >
              <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
                <span>{kpi.label}</span>
                <Icon className={`h-4 w-4 ${kpi.accent}`} />
              </div>
              <div className="font-display text-2xl font-bold tabular-nums text-slate-900 dark:text-slate-100">
                {kpi.value}
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400 truncate">{kpi.detail}</div>
            </div>
          );
        })}
      </section>

      {/* Main Charts Row */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-4 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Validation Accuracy
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Train (blue) vs Validation (violet)
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('lab')}
              className="inline-flex items-center gap-1 text-xs font-medium text-violet-600 dark:text-violet-400 hover:underline"
            >
              ML Lab <ArrowRight className="h-3 w-3" />
            </button>
          </div>
          <TrainingHistorySvgChart history={displayedHistory} mode="accuracy" />
        </div>

        <div className="lg:col-span-4 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Training & Validation Loss
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Cross-entropy convergence over {displayedHistory.length} epochs
              </p>
            </div>
          </div>
          <TrainingHistorySvgChart history={displayedHistory} mode="loss" />
        </div>

        <div className="lg:col-span-4 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Class Distribution
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                {overview.csvName} · {overview.validFiles} active files
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('explorer')}
              className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline"
            >
              Explorer <ArrowRight className="h-3 w-3" />
            </button>
          </div>
          <ClassDistributionBars counts={quality.classCounts} />
        </div>
      </section>

      {/* Bottom Row: Latest Prediction + Recent Experiments + Activity */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Latest Prediction */}
        <div className="lg:col-span-4 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Latest Prediction
            </h2>
            <button
              type="button"
              onClick={() => onNavigate('studio')}
              className="inline-flex items-center gap-1 text-xs font-medium text-violet-600 dark:text-violet-400 hover:underline"
            >
              Open Studio <ArrowRight className="h-3 w-3" />
            </button>
          </div>

          {latestPred ? (
            <div className="space-y-3">
              <div className="flex items-baseline justify-between gap-3">
                <div className="font-display text-2xl font-bold text-slate-900 dark:text-slate-100">
                  {latestPred.predictedClass}
                </div>
                <div className="font-mono text-lg font-semibold tabular-nums text-blue-600 dark:text-blue-400">
                  {(latestPred.confidence * 100).toFixed(1)}%
                </div>
              </div>
              <div className="text-xs text-slate-500 dark:text-slate-400">
                Sample <span className="font-mono text-slate-700 dark:text-slate-200">{latestPred.fileName}</span> ·{' '}
                {latestPred.durationSeconds.toFixed(2)}s · {latestPred.source}
              </div>
              <div className="space-y-1.5 pt-2 border-t border-slate-100 dark:border-white/[0.06]">
                {latestPred.probabilities.slice(0, 3).map((p) => (
                  <div key={p.className} className="flex items-center justify-between text-xs">
                    <span className="text-slate-600 dark:text-slate-300">{p.className}</span>
                    <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                      {(p.probability * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="py-6 text-center space-y-3">
              <p className="text-xs text-slate-500 dark:text-slate-400">
                No audio file classified yet in this session.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('studio')}
                className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-violet-500"
              >
                <AudioLines className="h-3.5 w-3.5" /> Classify a WAV clip
              </button>
            </div>
          )}
        </div>

        {/* Recent Experiments */}
        <div className="lg:col-span-4 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Recent Experiments
            </h2>
            <button
              type="button"
              onClick={() => onNavigate('reports')}
              className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 dark:text-blue-400 hover:underline"
            >
              Compare All <ArrowRight className="h-3 w-3" />
            </button>
          </div>

          <div className="divide-y divide-slate-100 dark:divide-white/[0.06]">
            {experiments.slice(0, 4).map((exp) => (
              <div key={exp.id} className="py-2.5 first:pt-0 last:pb-0 flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-xs font-medium text-slate-800 dark:text-slate-200 truncate">
                    {exp.name}
                  </div>
                  <div className="text-[11px] text-slate-500 dark:text-slate-400 font-mono">
                    {exp.model.epochsTrained} epochs · lr={exp.model.learningRate}
                  </div>
                </div>
                <div className="text-right shrink-0">
                  <div className="font-mono text-xs font-semibold tabular-nums text-violet-600 dark:text-violet-400">
                    {(exp.model.testAccuracy * 100).toFixed(1)}%
                  </div>
                  <div className="font-mono text-[10px] tabular-nums text-slate-400">
                    F1 {(exp.model.macroF1 * 100).toFixed(0)}%
                  </div>
                </div>
              </div>
            ))}
            {experiments.length === 0 && (
              <div className="py-4 text-xs text-slate-500 dark:text-slate-400">
                No experiments logged yet.
              </div>
            )}
          </div>
        </div>

        {/* Activity Feed */}
        <div className="lg:col-span-4 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Recent Activity
            </h2>
            <Database className="h-4 w-4 text-slate-400" />
          </div>

          <div className="divide-y divide-slate-100 dark:divide-white/[0.06] max-h-56 overflow-y-auto">
            {activityEvents.slice(0, 6).map((evt) => (
              <div key={evt.id} className="py-2 first:pt-0 last:pb-0 space-y-0.5">
                <div className="flex items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-slate-800 dark:text-slate-200 truncate">
                    {evt.title}
                  </span>
                  <span className="font-mono text-[10px] text-slate-400 shrink-0 tabular-nums">
                    {new Date(evt.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
                  </span>
                </div>
                <p className="text-[11px] text-slate-500 dark:text-slate-400 truncate">{evt.detail}</p>
              </div>
            ))}
            {activityEvents.length === 0 && (
              <div className="py-4 text-xs text-slate-500 dark:text-slate-400">
                No activity recorded yet.
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
