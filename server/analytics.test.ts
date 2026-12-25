import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  analyzeDatasetQuality,
  generateDiagnosticReport,
  type SerializedModelSummary,
} from './analytics.ts';

describe('dataset quality & deterministic diagnostics', () => {
  it('detects missing files, duplicate fold+filename records, and z-score outliers', () => {
    const rows = [
      { rowIndex: 1, sliceFileName: 'a1.wav', fsId: '1', fold: 1, className: 'tap', relativePath: 'fold1/a1.wav', exists: true, durationSeconds: 1.0, rmsEnergy: 0.2, mfccNorm: 40 },
      { rowIndex: 2, sliceFileName: 'a1.wav', fsId: '2', fold: 1, className: 'tap', relativePath: 'fold1/a1.wav', exists: true, durationSeconds: 1.0, rmsEnergy: 0.2, mfccNorm: 40 },
      { rowIndex: 3, sliceFileName: 'b1.wav', fsId: '3', fold: 2, className: 'swipe', relativePath: 'fold2/b1.wav', exists: false },
      { rowIndex: 4, sliceFileName: 'b2.wav', fsId: '4', fold: 2, className: 'swipe', relativePath: 'fold2/b2.wav', exists: true, durationSeconds: 1.05, rmsEnergy: 0.22, mfccNorm: 41 },
      { rowIndex: 5, sliceFileName: 'b3.wav', fsId: '5', fold: 2, className: 'swipe', relativePath: 'fold2/b3.wav', exists: true, durationSeconds: 0.98, rmsEnergy: 0.19, mfccNorm: 39 },
      { rowIndex: 6, sliceFileName: 'b4.wav', fsId: '6', fold: 2, className: 'swipe', relativePath: 'fold2/b4.wav', exists: true, durationSeconds: 1.02, rmsEnergy: 0.21, mfccNorm: 40 },
      { rowIndex: 7, sliceFileName: 'b5.wav', fsId: '7', fold: 2, className: 'swipe', relativePath: 'fold2/b5.wav', exists: true, durationSeconds: 1.01, rmsEnergy: 0.2, mfccNorm: 40 },
      { rowIndex: 8, sliceFileName: 'b6.wav', fsId: '8', fold: 2, className: 'swipe', relativePath: 'fold2/b6.wav', exists: true, durationSeconds: 1.0, rmsEnergy: 0.2, mfccNorm: 40 },
      { rowIndex: 9, sliceFileName: 'b7.wav', fsId: '9', fold: 2, className: 'swipe', relativePath: 'fold2/b7.wav', exists: true, durationSeconds: 0.99, rmsEnergy: 0.2, mfccNorm: 40 },
      { rowIndex: 10, sliceFileName: 'silent.wav', fsId: '10', fold: 3, className: 'zoom', relativePath: 'fold3/silent.wav', exists: true, durationSeconds: 1.0, rmsEnergy: 0.0005, mfccNorm: 5 },
    ];

    const quality = analyzeDatasetQuality('datasetM2', rows);
    assert.equal(quality.totalRows, 10);
    assert.equal(quality.missingFiles.length, 1);
    assert.equal(quality.duplicateRecordCount, 1);
    assert.ok(quality.outliers.some((o) => o.sliceFileName === 'silent.wav'));
    assert.ok(quality.healthScore > 0 && quality.healthScore < 100);
  });

  it('produces transparent local diagnostic report from confusion matrix and quality stats', () => {
    const quality = analyzeDatasetQuality('dataset', [
      { rowIndex: 1, sliceFileName: 'a.wav', fsId: '1', fold: 1, className: 'game', relativePath: 'fold1/a.wav', exists: true, durationSeconds: 1.2, rmsEnergy: 0.15, mfccNorm: 42 },
      { rowIndex: 2, sliceFileName: 'b.wav', fsId: '2', fold: 2, className: 'travel', relativePath: 'fold2/b.wav', exists: true, durationSeconds: 1.1, rmsEnergy: 0.14, mfccNorm: 44 },
    ]);

    const model: SerializedModelSummary = {
      datasetId: 'dataset',
      architectureId: 'basic_mlp',
      architectureName: 'Sequential MLP (Default)',
      classes: ['game', 'travel'],
      inputDim: 40,
      hiddenDim: 256,
      learningRate: 0.0025,
      batchSize: 32,
      totalParams: 76802,
      trainSamples: 80,
      testSamples: 20,
      epochsTrained: 60,
      bestEpoch: 45,
      trainAccuracy: 0.95,
      testAccuracy: 0.7,
      finalTrainLoss: 0.18,
      finalTestLoss: 0.72,
      macroPrecision: 0.72,
      macroRecall: 0.7,
      macroF1: 0.7,
      weightedF1: 0.7,
      durationMs: 420,
      splitStrategy: 'deduplicated_80_20',
      totalInputSamples: 100,
      uniqueSamples: 100,
      duplicatesRemoved: 0,
      leakageCount: 0,
      classWeighted: false,
      augmentJitter: false,
      classWeights: [1, 1],
      cvSummary: null,
      history: [],
      perClassMetrics: [
        { className: 'game', total: 10, support: 10, correct: 8, accuracy: 0.8, precision: 0.67, recall: 0.8, f1Score: 0.73 },
        { className: 'travel', total: 10, support: 10, correct: 6, accuracy: 0.6, precision: 0.75, recall: 0.6, f1Score: 0.67 },
      ],
      confusionMatrix: [
        [8, 2],
        [4, 6],
      ],
      architecture: [],
    };

    const report = generateDiagnosticReport({ datasetId: 'dataset', quality, model });
    assert.equal(report.analysisMode, 'local-statistical-diagnostics');
    assert.equal(report.overallStatus, 'attention');
    assert.equal(report.confusionInsights[0].actualClass, 'travel');
    assert.equal(report.confusionInsights[0].predictedClass, 'game');
    assert.ok(report.hyperparameterRecommendations.length >= 1);
    assert.ok(report.markdownSummary.includes('Experiment Diagnostic Report'));
    assert.ok(report.markdownSummary.includes('Training Regularization'));

    const leakedReport = generateDiagnosticReport({
      datasetId: 'dataset',
      quality,
      model: {
        ...model,
        splitStrategy: 'random_80_20',
        trainAccuracy: 0.99,
        testAccuracy: 0.99,
        leakageCount: 12,
      },
    });
    assert.equal(leakedReport.overallStatus, 'attention');
    assert.ok(leakedReport.headline.toLowerCase().includes('leakage'));
    assert.ok(leakedReport.hyperparameterRecommendations.some((r) => r.parameter === 'splitStrategy'));
  });
});
