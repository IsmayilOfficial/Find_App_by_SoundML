import React, { useEffect, useState } from 'react';
import {
  Download,
  FileText,
  Printer,
  Trash2,
} from 'lucide-react';
import type {
  DatasetOverview,
  DiagnosticReport,
  ExperimentRecord,
  PredictionHistoryEntry,
} from '../types';
import { getModelExportUrl } from '../services/api';
import { downloadBlobFile, downloadTextFile } from '../utils/exportData';
import { generateExperimentPdfBlob } from '../utils/pdfExport';

interface ReportsViewProps {
  overview: DatasetOverview;
  datasetLabel?: string;
  experiments: ExperimentRecord[];
  predictionHistory: PredictionHistoryEntry[];
  diagnostic: DiagnosticReport | null;
  onDeleteExperiment: (id: string) => void;
}

export function ReportsView({
  overview,
  datasetLabel,
  experiments,
  predictionHistory,
  diagnostic,
  onDeleteExperiment,
}: ReportsViewProps) {
  const [expAId, setExpAId] = useState<string>('');
  const [expBId, setExpBId] = useState<string>('');

  useEffect(() => {
    if (experiments.length >= 1 && !experiments.some((e) => e.id === expAId)) {
      setExpAId(experiments[0].id);
    }
    if (experiments.length >= 2 && !experiments.some((e) => e.id === expBId)) {
      setExpBId(experiments[1].id);
    } else if (experiments.length === 1) {
      setExpBId(experiments[0].id);
    }
  }, [expAId, expBId, experiments]);

  const expA = experiments.find((e) => e.id === expAId) ?? experiments[0] ?? null;
  const expB = experiments.find((e) => e.id === expBId) ?? experiments[1] ?? expA;

  const handleExportPdf = () => {
    const resolvedLabel =
      datasetLabel ??
      (overview.datasetId === 'datasetM2'
        ? 'Touch Gestures (datasetM2)'
        : overview.datasetId === 'dataset'
          ? 'App Categories (dataset)'
          : overview.datasetId);
    const blob = generateExperimentPdfBlob({
      datasetLabel: resolvedLabel,
      model: overview.model,
      quality: overview.quality,
      diagnostic,
      experiments,
      predictionHistory,
    });
    downloadBlobFile(blob, `${overview.datasetId}_executive_report.pdf`);
  };

  const handleExportPredictionsCsv = () => {
    const header = 'id,timestamp,datasetId,fileName,source,predictedClass,confidence,durationSeconds';
    const rows = predictionHistory.map((p) =>
      [
        p.id,
        p.timestamp,
        p.datasetId,
        p.fileName,
        p.source,
        p.predictedClass,
        p.confidence,
        p.durationSeconds,
      ].join(',')
    );
    downloadTextFile([header, ...rows].join('\n'), 'text/csv;charset=utf-8', 'prediction_history.csv');
  };

  return (
    <div className="space-y-6">
      {/* Export Actions Bar */}
      <section className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Experiment Reports & Data Exports
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Download structured PDF technical reports, filtered CSV corpora, and prediction logs
          </p>
        </div>

        <div className="no-print flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid="export-pdf-btn"
            onClick={handleExportPdf}
            className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-violet-500"
          >
            <FileText className="h-3.5 w-3.5" />
            <span>Export PDF Report</span>
          </button>

          <a
            href={getModelExportUrl(overview.datasetId)}
            download
            data-testid="reports-export-model-btn"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-2 text-xs font-medium text-blue-600 dark:text-blue-400 hover:bg-blue-500/10"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export Model JSON</span>
          </a>

          <a
            href={`/api/datasets/${overview.datasetId}/export?format=csv`}
            download
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export Dataset CSV</span>
          </a>

          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-2 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
          >
            <Printer className="h-3.5 w-3.5" />
            <span>Print Report</span>
          </button>
        </div>
      </section>

      {/* Side-by-Side Experiment Comparison */}
      <section className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Side-by-Side Experiment Comparison
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Compare metrics across any two saved training runs
            </p>
          </div>
          {experiments.length > 0 && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                aria-label="Experiment A"
                value={expA?.id ?? ''}
                onChange={(e) => setExpAId(e.target.value)}
                className="rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 text-slate-800 dark:text-slate-200 max-w-[220px]"
              >
                {experiments.map((e) => (
                  <option key={e.id} value={e.id}>
                    A: {e.name}
                  </option>
                ))}
              </select>
              <select
                aria-label="Experiment B"
                value={expB?.id ?? ''}
                onChange={(e) => setExpBId(e.target.value)}
                className="rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 text-slate-800 dark:text-slate-200 max-w-[220px]"
              >
                {experiments.map((e) => (
                  <option key={e.id} value={e.id}>
                    B: {e.name}
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>

        {expA && expB ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-3 font-medium">Metric</th>
                  <th className="py-2 px-3 font-medium">{expA.name}</th>
                  <th className="py-2 px-3 font-medium">{expB.name}</th>
                  <th className="py-2 pl-3 font-medium text-right">Delta (A - B)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05] font-mono tabular-nums">
                <tr>
                  <td className="py-2 pr-3 font-sans text-slate-700 dark:text-slate-300">Architecture</td>
                  <td className="py-2 px-3">{expA.model.architectureId}</td>
                  <td className="py-2 px-3">{expB.model.architectureId}</td>
                  <td className="py-2 pl-3 text-right text-slate-400">--</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans text-slate-700 dark:text-slate-300">Split Strategy</td>
                  <td className="py-2 px-3">
                    {expA.model.splitStrategy === 'kfold_cv'
                      ? `${expA.model.cvSummary?.k ?? 5}-fold CV`
                      : expA.model.splitStrategy === 'random_80_20'
                        ? 'random 80/20'
                        : 'dedup 80/20'}
                  </td>
                  <td className="py-2 px-3">
                    {expB.model.splitStrategy === 'kfold_cv'
                      ? `${expB.model.cvSummary?.k ?? 5}-fold CV`
                      : expB.model.splitStrategy === 'random_80_20'
                        ? 'random 80/20'
                        : 'dedup 80/20'}
                  </td>
                  <td className="py-2 pl-3 text-right text-slate-400">--</td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans text-slate-700 dark:text-slate-300">Leakage / Dedup</td>
                  <td className={`py-2 px-3 ${expA.model.leakageCount > 0 ? 'text-amber-500 font-semibold' : 'text-emerald-600 dark:text-emerald-400'}`}>
                    {expA.model.leakageCount} leaked ({expA.model.duplicatesRemoved} dedup)
                  </td>
                  <td className={`py-2 px-3 ${expB.model.leakageCount > 0 ? 'text-amber-500 font-semibold' : 'text-emerald-600 dark:text-emerald-400'}`}>
                    {expB.model.leakageCount} leaked ({expB.model.duplicatesRemoved} dedup)
                  </td>
                  <td className="py-2 pl-3 text-right text-slate-500">
                    {expA.model.leakageCount - expB.model.leakageCount}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans text-slate-700 dark:text-slate-300">Test Accuracy</td>
                  <td className="py-2 px-3">{(expA.model.testAccuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 px-3">{(expB.model.testAccuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 pl-3 text-right font-semibold text-violet-500">
                    {((expA.model.testAccuracy - expB.model.testAccuracy) * 100).toFixed(2)} pts
                  </td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans text-slate-700 dark:text-slate-300">Macro F1</td>
                  <td className="py-2 px-3">{(expA.model.macroF1 * 100).toFixed(2)}%</td>
                  <td className="py-2 px-3">{(expB.model.macroF1 * 100).toFixed(2)}%</td>
                  <td className="py-2 pl-3 text-right font-semibold text-blue-500">
                    {((expA.model.macroF1 - expB.model.macroF1) * 100).toFixed(2)} pts
                  </td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans text-slate-700 dark:text-slate-300">Validation Loss</td>
                  <td className="py-2 px-3">{expA.model.finalTestLoss.toFixed(4)}</td>
                  <td className="py-2 px-3">{expB.model.finalTestLoss.toFixed(4)}</td>
                  <td className="py-2 pl-3 text-right text-slate-500">
                    {(expA.model.finalTestLoss - expB.model.finalTestLoss).toFixed(4)}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 pr-3 font-sans text-slate-700 dark:text-slate-300">Epochs / Best</td>
                  <td className="py-2 px-3">
                    {expA.model.epochsTrained} ({expA.model.bestEpoch})
                  </td>
                  <td className="py-2 px-3">
                    {expB.model.epochsTrained} ({expB.model.bestEpoch})
                  </td>
                  <td className="py-2 pl-3 text-right text-slate-500">
                    {expA.model.epochsTrained - expB.model.epochsTrained}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Train or save at least one experiment in ML Laboratory to compare results.
          </p>
        )}
      </section>

      {/* Stored Experiments & Prediction Logs */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
            Saved Experiment Log ({experiments.length})
          </h3>
          <div className="divide-y divide-slate-100 dark:divide-white/[0.06] max-h-72 overflow-y-auto">
            {experiments.map((exp) => (
              <div key={exp.id} className="py-2.5 flex items-center justify-between gap-3 text-xs">
                <div className="min-w-0">
                  <div className="font-medium text-slate-800 dark:text-slate-200 truncate">
                    {exp.name}
                  </div>
                  <div className="font-mono text-[11px] text-slate-500">
                    {exp.datasetId} · {(exp.model.testAccuracy * 100).toFixed(1)}% acc ·{' '}
                    {new Date(exp.createdAt).toLocaleTimeString([], {
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onDeleteExperiment(exp.id)}
                  aria-label={`Delete experiment ${exp.name}`}
                  className="no-print rounded p-1.5 text-slate-400 hover:bg-red-500/10 hover:text-red-500"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Inference History ({predictionHistory.length})
            </h3>
            <button
              type="button"
              disabled={predictionHistory.length === 0}
              onClick={handleExportPredictionsCsv}
              className="no-print inline-flex items-center gap-1 rounded-md border border-slate-200 dark:border-white/[0.1] px-2.5 py-1 text-[11px] font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-40"
            >
              <Download className="h-3 w-3" />
              <span>Export Log CSV</span>
            </button>
          </div>
          <div className="divide-y divide-slate-100 dark:divide-white/[0.06] max-h-72 overflow-y-auto">
            {predictionHistory.map((item) => (
              <div key={item.id} className="py-2 flex items-center justify-between gap-2 text-xs">
                <div className="min-w-0">
                  <div className="font-mono text-slate-800 dark:text-slate-200 truncate">
                    {item.fileName}
                  </div>
                  <div className="text-[11px] text-slate-500">
                    {item.source} · {item.datasetId}
                  </div>
                </div>
                <div className="text-right font-mono tabular-nums shrink-0">
                  <div className="font-semibold text-violet-600 dark:text-violet-400">
                    {item.predictedClass}
                  </div>
                  <div className="text-[11px] text-slate-500">
                    {(item.confidence * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
            ))}
            {predictionHistory.length === 0 && (
              <div className="py-6 text-center text-xs text-slate-500 dark:text-slate-400">
                No audio classifications recorded yet.
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
