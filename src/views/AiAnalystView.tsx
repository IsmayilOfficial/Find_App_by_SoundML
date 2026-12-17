import React, { useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Copy,
  Download,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import type { DiagnosticReport, ExperimentRecord } from '../types';
import { downloadTextFile } from '../utils/exportData';

interface AiAnalystViewProps {
  diagnostic: DiagnosticReport | null;
  loading: boolean;
  experiments: ExperimentRecord[];
  selectedExperimentId: string;
  onSelectExperiment: (id: string) => void;
  onRefreshDiagnostics: () => void;
}

export function AiAnalystView({
  diagnostic,
  loading,
  experiments,
  selectedExperimentId,
  onSelectExperiment,
  onRefreshDiagnostics,
}: AiAnalystViewProps) {
  const [copied, setCopied] = useState(false);

  const handleCopyMarkdown = async () => {
    if (!diagnostic) return;
    try {
      await navigator.clipboard.writeText(diagnostic.markdownSummary);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // Ignore clipboard failures
    }
  };

  return (
    <div className="space-y-6">
      {/* Transparent Disclosure + Controls */}
      <section className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1 max-w-2xl">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-violet-500" />
              <h2 className="font-display text-base font-semibold text-slate-900 dark:text-slate-100">
                ML Diagnostic & Statistical Analysis
              </h2>
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              {diagnostic?.disclosure ||
                'Deterministic local diagnostics computed directly from measured confusion matrices, epoch curves, and acoustic quality statistics.'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Select experiment to analyze"
              value={selectedExperimentId}
              onChange={(e) => onSelectExperiment(e.target.value)}
              className="rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-3 py-1.5 text-xs text-slate-800 dark:text-slate-200"
            >
              <option value="">Active Trained Model</option>
              {experiments.map((exp) => (
                <option key={exp.id} value={exp.id}>
                  {exp.name}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={onRefreshDiagnostics}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>Run Diagnostics</span>
            </button>
          </div>
        </div>

        {diagnostic && (
          <div className="rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] p-4 flex items-start gap-3">
            {diagnostic.overallStatus === 'healthy' ? (
              <CheckCircle2 className="h-5 w-5 text-emerald-500 shrink-0 mt-0.5" />
            ) : (
              <AlertCircle className="h-5 w-5 text-amber-500 shrink-0 mt-0.5" />
            )}
            <div className="space-y-1">
              <div className="text-xs font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Measured Diagnosis · {diagnostic.overallStatus}
              </div>
              <div className="text-sm font-medium text-slate-900 dark:text-slate-100">
                {diagnostic.headline}
              </div>
            </div>
          </div>
        )}
      </section>

      {diagnostic && (
        <>
          {/* Measured Highlights */}
          <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {diagnostic.measuredHighlights.map((item) => (
              <div
                key={item.label}
                className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-4 space-y-1.5"
              >
                <div className="text-xs text-slate-500 dark:text-slate-400">{item.label}</div>
                <div className="font-display text-2xl font-bold tabular-nums text-slate-900 dark:text-slate-100">
                  {item.value}
                </div>
                <div className="text-[11px] text-slate-500 dark:text-slate-400">{item.context}</div>
              </div>
            ))}
          </section>

          {/* Interpretation Grid */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* Confusion Matrix Insights */}
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Confusion Matrix Error Analysis
              </h3>
              {diagnostic.confusionInsights.length === 0 ? (
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Zero validation misclassifications observed on the current evaluation split.
                </p>
              ) : (
                <div className="divide-y divide-slate-100 dark:divide-white/[0.06]">
                  {diagnostic.confusionInsights.map((c, idx) => (
                    <div key={idx} className="py-2.5 first:pt-0 last:pb-0 space-y-1">
                      <div className="flex items-center justify-between text-xs font-medium">
                        <span className="text-slate-800 dark:text-slate-200">
                          {c.actualClass} → {c.predictedClass}
                        </span>
                        <span className="font-mono tabular-nums text-red-500">
                          {c.count} errors ({(c.shareOfErrors * 100).toFixed(0)}%)
                        </span>
                      </div>
                      <p className="text-xs text-slate-500 dark:text-slate-400">{c.interpretation}</p>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Hyperparameter & Architecture Guidance */}
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Parameter & Training Recommendations
              </h3>
              <div className="divide-y divide-slate-100 dark:divide-white/[0.06]">
                {diagnostic.hyperparameterRecommendations.map((rec, idx) => (
                  <div key={idx} className="py-2.5 first:pt-0 last:pb-0 space-y-1">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-mono font-semibold text-violet-600 dark:text-violet-400">
                        {rec.parameter}
                      </span>
                      <span className="font-mono text-[11px] text-slate-500">
                        {rec.currentValue} → <strong className="text-blue-500">{rec.suggestedValue}</strong>
                      </span>
                    </div>
                    <p className="text-xs text-slate-500 dark:text-slate-400">{rec.rationale}</p>
                  </div>
                ))}
              </div>
            </div>

            {/* Class Imbalance + Data Quality Findings */}
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Data Quality & Class Balance Audit
              </h3>
              <ul className="space-y-2 text-xs text-slate-600 dark:text-slate-300 list-disc pl-4">
                {diagnostic.classImbalanceFindings.map((item, i) => (
                  <li key={`imb-${i}`}>{item}</li>
                ))}
                {diagnostic.dataQualityAlerts.map((item, i) => (
                  <li key={`qa-${i}`}>{item}</li>
                ))}
              </ul>
            </div>

            {/* Latest Prediction Explanation */}
            <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Latest Sample Classification Interpretation
              </h3>
              {diagnostic.predictionExplanation ? (
                <div className="space-y-2 text-xs">
                  <div className="flex items-center justify-between font-mono">
                    <span className="text-slate-700 dark:text-slate-200">
                      {diagnostic.predictionExplanation.fileName}
                    </span>
                    <span className="font-semibold text-violet-600 dark:text-violet-400">
                      {diagnostic.predictionExplanation.predictedClass} (
                      {(diagnostic.predictionExplanation.confidence * 100).toFixed(1)}%)
                    </span>
                  </div>
                  <p className="text-slate-600 dark:text-slate-300">
                    {diagnostic.predictionExplanation.summary}
                  </p>
                </div>
              ) : (
                <p className="text-xs text-slate-500 dark:text-slate-400">
                  Classify any WAV file in the Audio Studio to inspect its decision margin and runner-up class comparison here.
                </p>
              )}
            </div>
          </section>

          {/* Exportable Markdown Experiment Summary */}
          <section className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Natural-Language Experiment Summary
              </h3>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopyMarkdown}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                >
                  <Copy className="h-3.5 w-3.5" />
                  <span>{copied ? 'Copied' : 'Copy Markdown'}</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      diagnostic.markdownSummary,
                      'text/markdown;charset=utf-8',
                      `${diagnostic.datasetId}_analysis.md`
                    )
                  }
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-2.5 py-1 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download .md</span>
                </button>
              </div>
            </div>
            <pre className="overflow-x-auto rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] p-4 font-mono text-xs text-slate-700 dark:text-slate-300 whitespace-pre-wrap">
              {diagnostic.markdownSummary}
            </pre>
          </section>
        </>
      )}
    </div>
  );
}
