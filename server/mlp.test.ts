import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  computeClassificationMetrics,
  countOverlapLeakage,
  deduplicateSamples,
  hydrateTrainedModelArtifact,
  predictWithMlp,
  serializeTrainedModelArtifact,
  trainMlpClassifier,
  trainMlpClassifierAsync,
  type MlpSample,
} from './mlp.ts';

function generateSeparableSamples(countPerClass: number): MlpSample[] {
  const classes = ['alpha', 'beta', 'gamma'];
  const samples: MlpSample[] = [];
  for (let c = 0; c < classes.length; c++) {
    for (let i = 0; i < countPerClass; i++) {
      const features = new Array<number>(40).fill(0).map((_, d) => {
        const base = d === c * 4 ? 12 : d === c * 4 + 1 ? -8 : 0;
        const jitter = ((i * 17 + d * 13) % 11) * 0.08 - 0.4;
        return base + jitter;
      });
      samples.push({
        id: `${classes[c]}-${i}`,
        fileName: `${classes[c]}_${i}.wav`,
        fold: (i % 3) + 1,
        className: classes[c],
        features,
      });
    }
  }
  return samples;
}

describe('MLP classifier & metrics', () => {
  it('computes precision, recall, F1, and macro/weighted averages accurately', () => {
    const cm = [
      [8, 2, 0],
      [1, 7, 2],
      [0, 1, 9],
    ];
    const metrics = computeClassificationMetrics(['a', 'b', 'c'], cm);
    assert.equal(metrics.perClassMetrics[0].precision, Number((8 / 9).toFixed(4)));
    assert.equal(metrics.perClassMetrics[0].recall, Number((8 / 10).toFixed(4)));
    assert.ok(metrics.macroF1 > 0.78 && metrics.macroF1 < 0.85);
    assert.equal(metrics.weightedF1, metrics.macroF1);
  });

  it('trains default Sequential MLP and predicts separable classes with valid softmax distribution', () => {
    const samples = generateSeparableSamples(14);
    const model = trainMlpClassifier('datasetM2', samples, {
      epochs: 40,
      batchSize: 16,
      learningRate: 0.005,
    });

    assert.equal(model.architectureId, 'basic_mlp');
    assert.equal(model.totalParams, 40 * 256 + 256 + 256 * 256 + 256 + 256 * 3 + 3);
    assert.ok(model.testAccuracy >= 0.85, `Expected high accuracy, got ${model.testAccuracy}`);

    const probe = samples[0].features;
    const pred = predictWithMlp(model, probe);
    assert.equal(pred.predictedClass, 'alpha');
    const probSum = pred.probabilities.reduce((a, b) => a + b.probability, 0);
    assert.ok(Math.abs(probSum - 1) < 1e-3);
  });

  it('supports optional compact_mlp architecture and early cancellation in async mode', async () => {
    const samples = generateSeparableSamples(12);
    let seenEpochs = 0;
    const { model, stoppedEarly } = await trainMlpClassifierAsync(
      'dataset',
      samples,
      { epochs: 30, batchSize: 12, architectureId: 'compact_mlp' },
      {
        onEpoch: (m) => {
          seenEpochs = m.epoch;
        },
        shouldStop: () => seenEpochs >= 8,
      }
    );

    assert.equal(stoppedEarly, true);
    assert.equal(model.architectureId, 'compact_mlp');
    assert.equal(model.epochsTrained, 8);
  });

  it('deduplicates repeated fold+filename entries and eliminates train/val leakage', () => {
    const base = generateSeparableSamples(6);
    const duplicated = [...base, ...base.map((s, idx) => ({ ...s, id: `dup-${idx}` })), ...base.map((s, idx) => ({ ...s, id: `dup2-${idx}` }))];

    const dedup = deduplicateSamples(duplicated);
    assert.equal(dedup.unique.length, base.length);
    assert.equal(dedup.duplicatesRemoved, base.length * 2);

    const leakedCount = countOverlapLeakage(duplicated.slice(0, 18), duplicated.slice(18));
    assert.ok(leakedCount > 0);

    const legacyModel = trainMlpClassifier('datasetM2', duplicated, {
      epochs: 15,
      batchSize: 16,
      splitStrategy: 'random_80_20',
    });
    assert.equal(legacyModel.splitStrategy, 'random_80_20');
    assert.ok(legacyModel.leakageCount > 0, 'Expected random_80_20 to detect duplicate leakage');

    const cleanModel = trainMlpClassifier('datasetM2', duplicated, {
      epochs: 15,
      batchSize: 16,
      splitStrategy: 'deduplicated_80_20',
    });
    assert.equal(cleanModel.splitStrategy, 'deduplicated_80_20');
    assert.equal(cleanModel.leakageCount, 0);
    assert.equal(cleanModel.duplicatesRemoved, base.length * 2);
    assert.equal(cleanModel.uniqueSamples, base.length);
  });

  it('runs stratified K-fold cross-validation with pooled out-of-fold confusion matrix', () => {
    const base = generateSeparableSamples(10);
    const duplicated = [...base, ...base.slice(0, 8).map((s, idx) => ({ ...s, id: `dup-${idx}` }))];
    const model = trainMlpClassifier('datasetM2', duplicated, {
      epochs: 20,
      batchSize: 16,
      architectureId: 'compact_mlp',
      splitStrategy: 'kfold_cv',
      cvFolds: 5,
    });

    assert.equal(model.splitStrategy, 'kfold_cv');
    assert.equal(model.leakageCount, 0);
    assert.equal(model.duplicatesRemoved, 8);
    assert.ok(model.cvSummary !== null);
    assert.equal(model.cvSummary.k, 5);
    assert.equal(model.cvSummary.folds.length, 5);

    const cmSum = model.confusionMatrix.reduce(
      (sum, row) => sum + row.reduce((rowSum, val) => rowSum + val, 0),
      0
    );
    assert.equal(cmSum, base.length);
    assert.equal(model.testSamples, base.length);
    assert.ok(model.cvSummary.meanValAccuracy >= 0.8);
  });

  it('computes class weights, centroid explainability, and lossless artifact serialization round-trip', () => {
    const base = generateSeparableSamples(8);
    // Add imbalance: 6 more alpha samples
    const extraAlpha = generateSeparableSamples(6).filter((s) => s.className === 'alpha').map((s, idx) => ({
      ...s,
      id: `extra-alpha-${idx}`,
      fileName: `extra_alpha_${idx}.wav`,
    }));
    const imbalanced = [...base, ...extraAlpha];

    const model = trainMlpClassifier('datasetM2', imbalanced, {
      epochs: 25,
      batchSize: 12,
      architectureId: 'compact_mlp',
      classWeighted: true,
      augmentJitter: true,
    });

    assert.equal(model.classWeighted, true);
    assert.equal(model.augmentJitter, true);
    assert.equal(model.classWeights.length, 3);
    assert.ok(model.classWeights[0] < model.classWeights[1], 'Majority alpha class should get smaller weight than minority beta');
    assert.equal(model.classCentroids.length, 3);

    const pred = predictWithMlp(model, base[0].features);
    assert.ok(pred.explainability !== undefined);
    assert.equal(pred.explainability.predictedClass, pred.predictedClass);
    assert.equal(pred.explainability.centroidDistances.length, 3);
    assert.equal(pred.explainability.topMatchingBands.length, 6);
    assert.equal(pred.explainability.topDivergingBands.length, 6);

    const artifact = serializeTrainedModelArtifact(model);
    const hydrated = hydrateTrainedModelArtifact(JSON.parse(JSON.stringify(artifact)));
    assert.ok(hydrated !== null);
    const hydratedPred = predictWithMlp(hydrated, base[0].features);
    assert.equal(hydratedPred.predictedClass, pred.predictedClass);
    assert.equal(hydratedPred.confidence, pred.confidence);
    assert.deepEqual(hydratedPred.explainability, pred.explainability);
  });
});
