import type {
  ClassMetric,
  CrossValidationSummary,
  DatasetId,
  EpochMetric,
  ModelArchitectureId,
  ModelArchitectureLayer,
  PredictionResult,
  SplitStrategy,
} from './mlp.ts';
import type { WavProperties } from './audio.ts';

export interface SerializedModelSummary {
  datasetId: DatasetId;
  architectureId: ModelArchitectureId;
  architectureName: string;
  classes: string[];
  inputDim: number;
  hiddenDim: number;
  learningRate: number;
  batchSize: number;
  totalParams: number;
  trainSamples: number;
  testSamples: number;
  epochsTrained: number;
  bestEpoch: number;
  trainAccuracy: number;
  testAccuracy: number;
  finalTrainLoss: number;
  finalTestLoss: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  weightedF1: number;
  durationMs: number;
  splitStrategy: SplitStrategy;
  totalInputSamples: number;
  uniqueSamples: number;
  duplicatesRemoved: number;
  leakageCount: number;
  classWeighted: boolean;
  augmentJitter: boolean;
  classWeights: number[];
  cvSummary: CrossValidationSummary | null;
  history: EpochMetric[];
  perClassMetrics: ClassMetric[];
  confusionMatrix: number[][];
  architecture: ModelArchitectureLayer[];
}

export interface QualityRowInput {
  rowIndex: number;
  sliceFileName: string;
  fsId: string;
  fold: number;
  className: string;
  relativePath: string;
  exists: boolean;
  durationSeconds?: number;
  rmsEnergy?: number;
  mfccNorm?: number;
}

export interface OutlierFinding {
  rowIndex: number;
  sliceFileName: string;
  className: string;
  fold: number;
  metric: 'duration' | 'rms_energy' | 'mfcc_norm';
  value: number;
  zScore: number;
  reason: string;
}

export interface DuplicateGroup {
  key: string;
  sliceFileName: string;
  fold: number;
  classNames: string[];
  rowIndices: number[];
  count: number;
}

export interface DatasetQualityReport {
  datasetId: DatasetId;
  totalRows: number;
  validFiles: number;
  missingFiles: Array<{ rowIndex: number; sliceFileName: string; fold: number; className: string; relativePath: string }>;
  duplicateGroups: DuplicateGroup[];
  duplicateRecordCount: number;
  outliers: OutlierFinding[];
  classCounts: Array<{ className: string; count: number; percentage: number }>;
  classBalanceRatio: number;
  avgDurationSeconds: number;
  avgRmsEnergy: number;
  healthScore: number;
  breakdown: {
    completenessScore: number;
    uniquenessScore: number;
    consistencyScore: number;
    balanceScore: number;
  };
}

export interface DiagnosticReport {
  analysisMode: 'local-statistical-diagnostics';
  disclosure: string;
  generatedAt: string;
  datasetId: DatasetId;
  overallStatus: 'healthy' | 'attention' | 'critical';
  headline: string;
  measuredHighlights: Array<{ label: string; value: string; context: string }>;
  confusionInsights: Array<{
    actualClass: string;
    predictedClass: string;
    count: number;
    shareOfErrors: number;
    interpretation: string;
  }>;
  classImbalanceFindings: string[];
  dataQualityAlerts: string[];
  hyperparameterRecommendations: Array<{
    parameter: string;
    currentValue: string;
    suggestedValue: string;
    rationale: string;
  }>;
  predictionExplanation: {
    fileName: string;
    predictedClass: string;
    confidence: number;
    marginOverRunnerUp: number;
    runnerUpClass: string | null;
    summary: string;
  } | null;
  markdownSummary: string;
}

function meanAndStd(values: number[]): { mean: number; std: number } {
  if (values.length === 0) return { mean: 0, std: 0 };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / values.length;
  return { mean, std: Math.sqrt(variance) };
}

export function analyzeDatasetQuality(
  datasetId: DatasetId,
  rows: QualityRowInput[]
): DatasetQualityReport {
  const totalRows = rows.length;
  const missingFiles = rows
    .filter((r) => !r.exists)
    .map((r) => ({
      rowIndex: r.rowIndex,
      sliceFileName: r.sliceFileName,
      fold: r.fold,
      className: r.className,
      relativePath: r.relativePath,
    }));

  const validRows = rows.filter((r) => r.exists);
  const validFiles = validRows.length;

  // Detect duplicates by exact (fold + sliceFileName) or repeated sliceFileName
  const fileGroups = new Map<string, QualityRowInput[]>();
  for (const r of rows) {
    const key = `${r.fold}:${r.sliceFileName.toLowerCase()}`;
    const list = fileGroups.get(key);
    if (list) list.push(r);
    else fileGroups.set(key, [r]);
  }

  const duplicateGroups: DuplicateGroup[] = [];
  let duplicateRecordCount = 0;
  for (const [key, list] of fileGroups.entries()) {
    if (list.length > 1) {
      duplicateGroups.push({
        key,
        sliceFileName: list[0].sliceFileName,
        fold: list[0].fold,
        classNames: Array.from(new Set(list.map((i) => i.className))),
        rowIndices: list.map((i) => i.rowIndex),
        count: list.length,
      });
      duplicateRecordCount += list.length - 1;
    }
  }
  duplicateGroups.sort((a, b) => b.count - a.count);

  // Compute class counts on valid files
  const classMap = new Map<string, number>();
  for (const r of validRows) {
    classMap.set(r.className, (classMap.get(r.className) ?? 0) + 1);
  }
  const classCounts = Array.from(classMap.entries())
    .map(([className, count]) => ({
      className,
      count,
      percentage: validFiles > 0 ? Number(((count / validFiles) * 100).toFixed(1)) : 0,
    }))
    .sort((a, b) => b.count - a.count);

  const maxClassCount = classCounts[0]?.count ?? 0;
  const minClassCount = classCounts[classCounts.length - 1]?.count ?? 0;
  const classBalanceRatio = maxClassCount > 0 ? Number((minClassCount / maxClassCount).toFixed(3)) : 1;

  // Outlier detection using z-score (> 2.4 sigma) across valid decoded samples
  const durationRows = validRows.filter((r) => typeof r.durationSeconds === 'number');
  const rmsRows = validRows.filter((r) => typeof r.rmsEnergy === 'number');
  const normRows = validRows.filter((r) => typeof r.mfccNorm === 'number');

  const durStats = meanAndStd(durationRows.map((r) => r.durationSeconds!));
  const rmsStats = meanAndStd(rmsRows.map((r) => r.rmsEnergy!));
  const normStats = meanAndStd(normRows.map((r) => r.mfccNorm!));

  const outliers: OutlierFinding[] = [];
  const seenOutlierRows = new Set<number>();

  for (const r of validRows) {
    if (typeof r.rmsEnergy === 'number' && r.rmsEnergy < 0.0001 && !seenOutlierRows.has(r.rowIndex)) {
      seenOutlierRows.add(r.rowIndex);
      outliers.push({
        rowIndex: r.rowIndex,
        sliceFileName: r.sliceFileName,
        className: r.className,
        fold: r.fold,
        metric: 'rms_energy',
        value: Number(r.rmsEnergy.toFixed(5)),
        zScore: rmsStats.std > 0 ? Number(((r.rmsEnergy - rmsStats.mean) / rmsStats.std).toFixed(2)) : 0,
        reason: 'Near-silent audio energy (RMS < 0.0001)',
      });
      continue;
    }

    if (typeof r.durationSeconds === 'number' && durStats.std > 1e-6) {
      const z = (r.durationSeconds - durStats.mean) / durStats.std;
      if (Math.abs(z) > 2.7 && !seenOutlierRows.has(r.rowIndex)) {
        seenOutlierRows.add(r.rowIndex);
        outliers.push({
          rowIndex: r.rowIndex,
          sliceFileName: r.sliceFileName,
          className: r.className,
          fold: r.fold,
          metric: 'duration',
          value: Number(r.durationSeconds.toFixed(3)),
          zScore: Number(z.toFixed(2)),
          reason: `Duration ${z > 0 ? 'longer' : 'shorter'} than dataset mean (${durStats.mean.toFixed(2)}s)`,
        });
        continue;
      }
    }

    if (typeof r.mfccNorm === 'number' && normStats.std > 1e-6) {
      const z = (r.mfccNorm - normStats.mean) / normStats.std;
      if (Math.abs(z) > 2.7 && !seenOutlierRows.has(r.rowIndex)) {
        seenOutlierRows.add(r.rowIndex);
        outliers.push({
          rowIndex: r.rowIndex,
          sliceFileName: r.sliceFileName,
          className: r.className,
          fold: r.fold,
          metric: 'mfcc_norm',
          value: Number(r.mfccNorm.toFixed(2)),
          zScore: Number(z.toFixed(2)),
          reason: 'Atypical spectral MFCC magnitude relative to corpus mean',
        });
      }
    }
  }
  outliers.sort((a, b) => Math.abs(b.zScore) - Math.abs(a.zScore));

  const missingRatio = totalRows > 0 ? missingFiles.length / totalRows : 0;
  const duplicateRatio = totalRows > 0 ? duplicateRecordCount / totalRows : 0;
  const outlierRatio = validFiles > 0 ? outliers.length / validFiles : 0;

  const completenessScore = Math.max(0, Math.round((1 - missingRatio * 2.5) * 100));
  const uniquenessScore = Math.max(0, Math.round((1 - duplicateRatio) * 100));
  const consistencyScore = Math.max(0, Math.round((1 - outlierRatio * 1.5) * 100));
  const balanceScore = Math.max(0, Math.round(classBalanceRatio * 100));

  const healthScore = Math.round(
    completenessScore * 0.35 +
      uniquenessScore * 0.2 +
      consistencyScore * 0.25 +
      balanceScore * 0.2
  );

  return {
    datasetId,
    totalRows,
    validFiles,
    missingFiles,
    duplicateGroups,
    duplicateRecordCount,
    outliers,
    classCounts,
    classBalanceRatio,
    avgDurationSeconds: Number(durStats.mean.toFixed(3)),
    avgRmsEnergy: Number(rmsStats.mean.toFixed(5)),
    healthScore,
    breakdown: {
      completenessScore,
      uniquenessScore,
      consistencyScore,
      balanceScore,
    },
  };
}

export function generateDiagnosticReport(params: {
  datasetId: DatasetId;
  quality: DatasetQualityReport;
  model: SerializedModelSummary;
  latestSample?: { fileName: string; properties: WavProperties } | null;
  latestPrediction?: PredictionResult | null;
}): DiagnosticReport {
  const { datasetId, quality, model, latestSample, latestPrediction } = params;
  const genGap = model.trainAccuracy - model.testAccuracy;
  const testPct = (model.testAccuracy * 100).toFixed(1);
  const trainPct = (model.trainAccuracy * 100).toFixed(1);
  const macroF1Pct = (model.macroF1 * 100).toFixed(1);

  const splitLabel =
    model.splitStrategy === 'kfold_cv' && model.cvSummary
      ? `${model.cvSummary.k}-fold stratified CV`
      : model.splitStrategy === 'random_80_20'
        ? 'random 80/20 (legacy)'
        : 'deduplicated stratified 80/20';
  const hasLeakage = (model.leakageCount ?? 0) > 0;

  let overallStatus: 'healthy' | 'attention' | 'critical' = 'healthy';
  if (model.testAccuracy < 0.6 || quality.healthScore < 60) {
    overallStatus = 'critical';
  } else if (hasLeakage || model.testAccuracy < 0.8 || genGap > 0.15 || quality.healthScore < 80) {
    overallStatus = 'attention';
  }

  const headline = hasLeakage
    ? `Train/validation leakage detected: ${model.leakageCount} validation sample(s) also appear in training under ${splitLabel}, likely inflating ${testPct}% accuracy.`
    : overallStatus === 'healthy'
      ? model.cvSummary
        ? `${model.architectureName} achieves ${(model.cvSummary.meanValAccuracy * 100).toFixed(1)}% ± ${(model.cvSummary.stdValAccuracy * 100).toFixed(1)}% across ${splitLabel} with zero leakage.`
        : `${model.architectureName} achieves ${testPct}% test accuracy on ${splitLabel} with balanced macro F1 (${macroF1Pct}%).`
      : overallStatus === 'attention'
        ? `Model reaches ${testPct}% test accuracy on ${splitLabel}, with measurable generalization gap or class skew to address.`
        : `Performance (${testPct}% test accuracy) or data health (${quality.healthScore}/100) indicates structural bottlenecks.`;

  // Confusion insights from off-diagonal counts
  const confusionPairs: Array<{ actual: string; predicted: string; count: number }> = [];
  let totalErrors = 0;
  for (let r = 0; r < model.classes.length; r++) {
    for (let c = 0; c < model.classes.length; c++) {
      const count = model.confusionMatrix[r]?.[c] ?? 0;
      if (r !== c && count > 0) {
        totalErrors += count;
        confusionPairs.push({
          actual: model.classes[r],
          predicted: model.classes[c],
          count,
        });
      }
    }
  }
  confusionPairs.sort((a, b) => b.count - a.count);

  const confusionInsights = confusionPairs.slice(0, 4).map((p) => {
    const share = totalErrors > 0 ? Number((p.count / totalErrors).toFixed(3)) : 0;
    return {
      actualClass: p.actual,
      predictedClass: p.predicted,
      count: p.count,
      shareOfErrors: share,
      interpretation: `${p.count} evaluation sample(s) of "${p.actual}" were classified as "${p.predicted}" (${(share * 100).toFixed(0)}% of validation errors), suggesting overlapping MFCC spectral envelopes.`,
    };
  });

  // Class imbalance findings
  const classImbalanceFindings: string[] = [];
  if (quality.classBalanceRatio < 0.65) {
    const largest = quality.classCounts[0];
    const smallest = quality.classCounts[quality.classCounts.length - 1];
    classImbalanceFindings.push(
      `Class imbalance detected: "${largest.className}" has ${largest.count} samples (${largest.percentage}%) while "${smallest.className}" has ${smallest.count} samples (${smallest.percentage}%), giving a min/max ratio of ${quality.classBalanceRatio}.`
    );
  } else {
    classImbalanceFindings.push(
      `Class distribution is well balanced across ${quality.classCounts.length} classes (min/max balance ratio ${quality.classBalanceRatio}).`
    );
  }

  const weakClasses = [...model.perClassMetrics]
    .filter((m) => m.support > 0 && m.f1Score < 0.7)
    .sort((a, b) => a.f1Score - b.f1Score);
  if (weakClasses.length > 0) {
    const lowest = weakClasses[0];
    classImbalanceFindings.push(
      `Lowest per-class F1 score is "${lowest.className}" at ${(lowest.f1Score * 100).toFixed(1)}% (Precision ${(lowest.precision * 100).toFixed(1)}%, Recall ${(lowest.recall * 100).toFixed(1)}%, Support ${lowest.support}).`
    );
  }

  // Data quality alerts
  const dataQualityAlerts: string[] = [];
  if (hasLeakage) {
    dataQualityAlerts.push(
      `Active leakage warning: ${model.leakageCount} of ${model.testSamples} validation sample(s) overlap with the training set under ${splitLabel}. Switch to deduplicated 80/20 or K-fold CV for an honest benchmark.`
    );
  } else if (model.duplicatesRemoved > 0) {
    dataQualityAlerts.push(
      `Deduplication active: ${model.duplicatesRemoved} duplicate row(s) were removed before splitting (${model.uniqueSamples}/${model.totalInputSamples} unique clips retained, 0 train/val overlap).`
    );
  }
  if (quality.missingFiles.length > 0) {
    dataQualityAlerts.push(
      `${quality.missingFiles.length} CSV row(s) point to missing .wav files on disk and were excluded from feature extraction.`
    );
  }
  if (quality.duplicateRecordCount > 0) {
    dataQualityAlerts.push(
      `${quality.duplicateRecordCount} repeated fold/filename entries exist across ${quality.duplicateGroups.length} group(s) in the raw CSV, which leak across random 80/20 splits.`
    );
  }
  if (quality.outliers.length > 0) {
    dataQualityAlerts.push(
      `${quality.outliers.length} acoustic outlier(s) flagged beyond ±2.7σ (e.g., ${quality.outliers[0].sliceFileName}: ${quality.outliers[0].reason}).`
    );
  }
  if (dataQualityAlerts.length === 0) {
    dataQualityAlerts.push('All referenced WAV files resolved cleanly with zero missing files or duplicates.');
  }

  // Hyperparameter recommendations based strictly on measured curves
  const hyperparameterRecommendations: DiagnosticReport['hyperparameterRecommendations'] = [];
  if (hasLeakage) {
    hyperparameterRecommendations.push({
      parameter: 'splitStrategy',
      currentValue: 'random_80_20',
      suggestedValue: 'deduplicated_80_20 or kfold_cv (k=5)',
      rationale: `${model.leakageCount} duplicate sample(s) overlapped between train and validation folds. Remove duplicates or run stratified K-fold CV before tuning hyperparameters.`,
    });
  }
  if (genGap > 0.14) {
    hyperparameterRecommendations.push({
      parameter: 'architectureId / epochs',
      currentValue: `${model.architectureId} (${model.epochsTrained} epochs)`,
      suggestedValue: `compact_mlp or early-stop near epoch ${model.bestEpoch}`,
      rationale: `Train accuracy (${trainPct}%) exceeds test accuracy (${testPct}%) by ${(genGap * 100).toFixed(1)} pts, indicating overfitting after epoch ${model.bestEpoch}.`,
    });
  } else if (model.trainAccuracy < 0.78 && model.finalTrainLoss > 0.65) {
    hyperparameterRecommendations.push({
      parameter: 'epochs / learningRate',
      currentValue: `${model.epochsTrained} epochs @ lr=${model.learningRate}`,
      suggestedValue: `${Math.min(200, model.epochsTrained + 40)} epochs @ lr=0.003`,
      rationale: `Both train (${trainPct}%) and test (${testPct}%) accuracy remain below 78% with elevated training loss (${model.finalTrainLoss.toFixed(3)}), indicating underfitting.`,
    });
  }

  if (model.bestEpoch >= model.epochsTrained - 3 && model.epochsTrained < 180) {
    hyperparameterRecommendations.push({
      parameter: 'epochs',
      currentValue: `${model.epochsTrained}`,
      suggestedValue: `${Math.min(220, model.epochsTrained + 40)}`,
      rationale: `Best validation checkpoint occurred at epoch ${model.bestEpoch}, near the end of training—additional epochs may further reduce validation loss.`,
    });
  }

  if (!model.classWeighted && quality.classBalanceRatio < 0.65) {
    hyperparameterRecommendations.push({
      parameter: 'classWeighted',
      currentValue: 'disabled (uniform)',
      suggestedValue: 'enabled (balanced inverse-frequency)',
      rationale: `Dataset class balance ratio is ${quality.classBalanceRatio}; enabling class-weighted cross-entropy prevents majority classes from dominating gradients.`,
    });
  }

  if (hyperparameterRecommendations.length === 0) {
    hyperparameterRecommendations.push({
      parameter: 'batchSize / learningRate',
      currentValue: `batch=${model.batchSize}, lr=${model.learningRate}`,
      suggestedValue: 'Keep current schedule',
      rationale: `Best validation checkpoint stabilized cleanly at epoch ${model.bestEpoch} with small train/test gap (${(genGap * 100).toFixed(1)} pts).`,
    });
  }

  let predictionExplanation: DiagnosticReport['predictionExplanation'] = null;
  if (latestPrediction && latestPrediction.probabilities.length > 0) {
    const top1 = latestPrediction.probabilities[0];
    const top2 = latestPrediction.probabilities[1] ?? null;
    const margin = top2 ? top1.probability - top2.probability : top1.probability;
    const fileName = latestSample?.fileName ?? 'Current sample';
    const durStr = latestSample ? `${latestSample.properties.durationSeconds.toFixed(2)}s` : 'audio clip';

    predictionExplanation = {
      fileName,
      predictedClass: top1.className,
      confidence: top1.probability,
      marginOverRunnerUp: Number(margin.toFixed(4)),
      runnerUpClass: top2?.className ?? null,
      summary:
        margin > 0.35
          ? `${fileName} (${durStr}) scored ${(top1.probability * 100).toFixed(1)}% for "${top1.className}", holding a decisive +${(margin * 100).toFixed(1)} pt lead over "${top2?.className ?? 'next class'}".`
          : `${fileName} (${durStr}) scored ${(top1.probability * 100).toFixed(1)}% for "${top1.className}", narrowly ahead of "${top2?.className ?? 'runner-up'}" by ${(margin * 100).toFixed(1)} pts—inspect MFCC heatmap for borderline acoustic cues.`,
    };
  }

  const measuredHighlights = [
    {
      label: model.cvSummary ? `CV Accuracy (${model.cvSummary.k}-Fold)` : 'Test Accuracy',
      value: model.cvSummary
        ? `${(model.cvSummary.meanValAccuracy * 100).toFixed(1)}% ± ${(model.cvSummary.stdValAccuracy * 100).toFixed(1)}%`
        : `${testPct}%`,
      context: hasLeakage
        ? `${model.leakageCount} overlapping val sample(s) · leak-inflated`
        : `Best checkpoint epoch ${model.bestEpoch}/${model.epochsTrained} · ${splitLabel}`,
    },
    {
      label: 'Macro F1 Score',
      value: model.cvSummary
        ? `${(model.cvSummary.meanMacroF1 * 100).toFixed(1)}% ± ${(model.cvSummary.stdMacroF1 * 100).toFixed(1)}%`
        : `${macroF1Pct}%`,
      context: `Pooled weighted F1 ${(model.weightedF1 * 100).toFixed(1)}% across ${model.classes.length} classes`,
    },
    {
      label: 'Dataset Health',
      value: `${quality.healthScore}/100`,
      context: `${quality.validFiles}/${quality.totalRows} valid WAVs · ${quality.duplicateRecordCount} duplicates`,
    },
    {
      label: 'Duplicate Leakage',
      value: hasLeakage ? `${model.leakageCount} leaked` : '0 leaked',
      context: `${model.uniqueSamples}/${model.totalInputSamples} unique · ${model.duplicatesRemoved} deduplicated`,
    },
  ];

  const markdownSummary = [
    `# Experiment Diagnostic Report (${datasetId})`,
    `> Mode: Local Statistical Diagnostics on Measured Metrics`,
    ``,
    `## Measured Model Performance`,
    `- Architecture: ${model.architectureName} (${model.totalParams.toLocaleString()} params)`,
    `- Evaluation Protocol: ${splitLabel} (${model.uniqueSamples}/${model.totalInputSamples} unique samples, ${model.leakageCount} leaked)`,
    ...(model.cvSummary
      ? [
          `- Cross-Validation Accuracy: ${(model.cvSummary.meanValAccuracy * 100).toFixed(1)}% ± ${(model.cvSummary.stdValAccuracy * 100).toFixed(1)}%`,
          `- Cross-Validation Macro F1: ${(model.cvSummary.meanMacroF1 * 100).toFixed(1)}% ± ${(model.cvSummary.stdMacroF1 * 100).toFixed(1)}%`,
          `- Cross-Validation Val Loss: ${model.cvSummary.meanValLoss.toFixed(4)} ± ${model.cvSummary.stdValLoss.toFixed(4)}`,
        ]
      : []),
    `- Train Accuracy: ${trainPct}% | Test Accuracy: ${testPct}%`,
    `- Macro Precision: ${(model.macroPrecision * 100).toFixed(1)}% | Macro Recall: ${(model.macroRecall * 100).toFixed(1)}% | Macro F1: ${macroF1Pct}%`,
    `- Training Regularization: ${model.classWeighted ? 'Balanced Class Weights' : 'Uniform Weights'} | ${model.augmentJitter ? 'MFCC Jitter Augmentation' : 'No Augmentation'}`,
    `- Validation Loss: ${model.finalTestLoss.toFixed(4)} (Best Epoch ${model.bestEpoch}/${model.epochsTrained})`,
    ``,
    `## Dataset Quality (${quality.healthScore}/100)`,
    `- Valid Samples: ${quality.validFiles}/${quality.totalRows} | Missing: ${quality.missingFiles.length} | Duplicates: ${quality.duplicateRecordCount} | Outliers: ${quality.outliers.length}`,
    ...dataQualityAlerts.map((a) => `- ${a}`),
    ``,
    `## Confusion & Recommendations`,
    ...(confusionInsights.length > 0
      ? confusionInsights.map((c) => `- ${c.interpretation}`)
      : ['- Zero validation misclassifications observed on current test split.']),
    ...hyperparameterRecommendations.map(
      (r) => `- **${r.parameter}**: ${r.suggestedValue} — ${r.rationale}`
    ),
  ].join('\n');

  return {
    analysisMode: 'local-statistical-diagnostics',
    disclosure:
      'Generated locally via deterministic statistical rules over measured model weights, confusion matrices, and WAV/MFCC diagnostics (no external generative AI call required).',
    generatedAt: new Date().toISOString(),
    datasetId,
    overallStatus,
    headline,
    measuredHighlights,
    confusionInsights,
    classImbalanceFindings,
    dataQualityAlerts,
    hyperparameterRecommendations,
    predictionExplanation,
    markdownSummary,
  };
}
