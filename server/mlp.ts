export type DatasetId = 'datasetM2' | 'dataset';
export type ModelArchitectureId = 'basic_mlp' | 'compact_mlp' | 'deep_mlp';
export type SplitStrategy = 'deduplicated_80_20' | 'kfold_cv' | 'random_80_20';

export interface CrossValidationFoldResult {
  fold: number;
  trainSamples: number;
  valSamples: number;
  bestEpoch: number;
  trainAccuracy: number;
  valAccuracy: number;
  valLoss: number;
  macroF1: number;
}

export interface CrossValidationSummary {
  k: number;
  folds: CrossValidationFoldResult[];
  meanValAccuracy: number;
  stdValAccuracy: number;
  meanMacroF1: number;
  stdMacroF1: number;
  meanValLoss: number;
  stdValLoss: number;
}

export interface MlpSample {
  id: string;
  fileName: string;
  fold: number;
  className: string;
  features: number[];
}

export interface EpochMetric {
  epoch: number;
  loss: number;
  accuracy: number;
  valLoss: number;
  valAccuracy: number;
}

export interface ClassMetric {
  className: string;
  total: number;
  correct: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  support: number;
}

export interface ModelArchitectureLayer {
  name: string;
  type: string;
  outputShape: string;
  params: number;
  activation?: string;
  rate?: number;
}

export interface DenseLayerWeights {
  inDim: number;
  outDim: number;
  dropout: number;
  w: Float64Array;
  b: Float64Array;
}

export interface ClassCentroidProfile {
  className: string;
  sampleCount: number;
  meanMfcc: number[];
}

export interface MfccDivergenceBand {
  bandIndex: number;
  clipValue: number;
  predictedCentroid: number;
  runnerUpCentroid: number | null;
  zDiffFromPredicted: number;
}

export interface PredictionExplainability {
  predictedClass: string;
  runnerUpClass: string | null;
  predictedCentroidMfcc: number[];
  runnerUpCentroidMfcc: number[] | null;
  centroidDistances: Array<{
    className: string;
    cosineSimilarity: number;
    standardizedDistance: number;
  }>;
  topMatchingBands: MfccDivergenceBand[];
  topDivergingBands: MfccDivergenceBand[];
}

export interface SerializedModelArtifact {
  formatVersion: number;
  exportedAt: string;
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
  classCentroids: ClassCentroidProfile[];
  cvSummary: CrossValidationSummary | null;
  history: EpochMetric[];
  perClassMetrics: ClassMetric[];
  confusionMatrix: number[][];
  architecture: ModelArchitectureLayer[];
  featureMean: number[];
  featureStd: number[];
  layers: Array<{
    inDim: number;
    outDim: number;
    dropout: number;
    w: number[];
    b: number[];
  }>;
}

export interface TrainedMlpModel {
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
  history: EpochMetric[];
  perClassMetrics: ClassMetric[];
  confusionMatrix: number[][];
  splitStrategy: SplitStrategy;
  totalInputSamples: number;
  uniqueSamples: number;
  duplicatesRemoved: number;
  leakageCount: number;
  classWeighted: boolean;
  augmentJitter: boolean;
  classWeights: number[];
  classCentroids: ClassCentroidProfile[];
  cvSummary: CrossValidationSummary | null;
  architecture: ModelArchitectureLayer[];
  featureMean: Float64Array;
  featureStd: Float64Array;
  layers: DenseLayerWeights[];
}

export interface PredictionResult {
  predictedClass: string;
  confidence: number;
  probabilities: Array<{ className: string; probability: number }>;
  mfcc: number[];
  explainability?: PredictionExplainability;
}

export interface TrainingOptions {
  epochs?: number;
  batchSize?: number;
  learningRate?: number;
  architectureId?: ModelArchitectureId;
  splitStrategy?: SplitStrategy;
  cvFolds?: number;
  classWeighted?: boolean;
  augmentJitter?: boolean;
}

export interface ArchitectureSpec {
  id: ModelArchitectureId;
  name: string;
  description: string;
  hiddenDims: number[];
  dropouts: number[];
}

export const MODEL_ARCHITECTURES: Record<ModelArchitectureId, ArchitectureSpec> = {
  basic_mlp: {
    id: 'basic_mlp',
    name: 'Sequential MLP (Default)',
    description: 'Original 40 -> 256 -> 256 -> Classes neural network with 50% dropout and ReLU activations.',
    hiddenDims: [256, 256],
    dropouts: [0.5, 0.5],
  },
  compact_mlp: {
    id: 'compact_mlp',
    name: 'Compact MLP (Fast)',
    description: 'Optional lightweight 40 -> 128 -> 64 -> Classes architecture for low-variance smaller folds.',
    hiddenDims: [128, 64],
    dropouts: [0.35, 0.35],
  },
  deep_mlp: {
    id: 'deep_mlp',
    name: 'Deep MLP (3-Layer)',
    description: 'Optional higher-capacity 40 -> 512 -> 256 -> 128 -> Classes architecture.',
    hiddenDims: [512, 256, 128],
    dropouts: [0.5, 0.4, 0.3],
  },
};

// Deterministic PRNG matching random_state = 42 reproducibility
function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function glorotUniform(rows: number, cols: number, rng: () => number): Float64Array {
  const limit = Math.sqrt(6 / (rows + cols));
  const arr = new Float64Array(rows * cols);
  for (let i = 0; i < arr.length; i++) {
    arr[i] = (rng() * 2 - 1) * limit;
  }
  return arr;
}

function softmax(logits: Float64Array, count: number): Float64Array {
  let maxVal = -Infinity;
  for (let i = 0; i < count; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const out = new Float64Array(count);
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const e = Math.exp(logits[i] - maxVal);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < count; i++) {
    out[i] /= sum || 1;
  }
  return out;
}

export function computeClassificationMetrics(
  classes: string[],
  confusionMatrix: number[][]
): {
  perClassMetrics: ClassMetric[];
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  weightedF1: number;
} {
  const numClasses = classes.length;
  const totalSamples = confusionMatrix.reduce(
    (sum, row) => sum + row.reduce((rowSum, val) => rowSum + val, 0),
    0
  );

  let precisionSum = 0;
  let recallSum = 0;
  let f1Sum = 0;
  let weightedF1Sum = 0;

  const perClassMetrics: ClassMetric[] = classes.map((className, idx) => {
    const tp = confusionMatrix[idx]?.[idx] ?? 0;
    const support = (confusionMatrix[idx] ?? []).reduce((a, b) => a + b, 0);
    let predictedPositives = 0;
    for (let r = 0; r < numClasses; r++) {
      predictedPositives += confusionMatrix[r]?.[idx] ?? 0;
    }
    const recall = support > 0 ? tp / support : 0;
    const precision = predictedPositives > 0 ? tp / predictedPositives : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    precisionSum += precision;
    recallSum += recall;
    f1Sum += f1;
    weightedF1Sum += f1 * support;

    return {
      className,
      total: support,
      support,
      correct: tp,
      accuracy: Number(recall.toFixed(4)),
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1Score: Number(f1.toFixed(4)),
    };
  });

  return {
    perClassMetrics,
    macroPrecision: numClasses > 0 ? Number((precisionSum / numClasses).toFixed(4)) : 0,
    macroRecall: numClasses > 0 ? Number((recallSum / numClasses).toFixed(4)) : 0,
    macroF1: numClasses > 0 ? Number((f1Sum / numClasses).toFixed(4)) : 0,
    weightedF1: totalSamples > 0 ? Number((weightedF1Sum / totalSamples).toFixed(4)) : 0,
  };
}

interface TrainingContext {
  datasetId: DatasetId;
  spec: ArchitectureSpec;
  epochs: number;
  batchSize: number;
  learningRate: number;
  splitStrategy: SplitStrategy;
  totalInputSamples: number;
  uniqueSamples: number;
  duplicatesRemoved: number;
  leakageCount: number;
  classWeighted: boolean;
  augmentJitter: boolean;
  classWeights: number[];
  classCentroids: ClassCentroidProfile[];
  augBuffer: Float64Array;
  startTime: number;
  rng: () => number;
  classes: string[];
  inputDim: number;
  featureMean: Float64Array;
  featureStd: Float64Array;
  xTrain: Float64Array[];
  yTrain: number[];
  xTest: Float64Array[];
  yTest: number[];
  layers: DenseLayerWeights[];
  bestLayers: DenseLayerWeights[];
  bestValLoss: number;
  bestEpoch: number;
  adamStates: Array<{ mw: Float64Array; vw: Float64Array; mb: Float64Array; vb: Float64Array }>;
  grads: Array<{ gw: Float64Array; gb: Float64Array }>;
  activations: Float64Array[];
  masks: Float64Array[];
  deltas: Float64Array[];
  trainOrder: number[];
  adamStep: number;
  history: EpochMetric[];
}

export function sampleKey(sample: MlpSample): string {
  return `${sample.fold}:${sample.fileName.toLowerCase()}`;
}

export function deduplicateSamples(samples: MlpSample[]): {
  unique: MlpSample[];
  duplicatesRemoved: number;
} {
  const seen = new Set<string>();
  const unique: MlpSample[] = [];
  let duplicatesRemoved = 0;
  for (const s of samples) {
    const key = sampleKey(s);
    if (seen.has(key)) {
      duplicatesRemoved++;
      continue;
    }
    seen.add(key);
    unique.push(s);
  }
  return { unique, duplicatesRemoved };
}

export function countOverlapLeakage(trainSamples: MlpSample[], valSamples: MlpSample[]): number {
  const trainKeys = new Set(trainSamples.map(sampleKey));
  let overlap = 0;
  for (const s of valSamples) {
    if (trainKeys.has(sampleKey(s))) overlap++;
  }
  return overlap;
}

function shuffleInPlace<T>(arr: T[], rng: () => number): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

function meanAndStdSimple(values: number[]): { mean: number; std: number } {
  if (values.length === 0) return { mean: 0, std: 0 };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / values.length;
  return { mean, std: Math.sqrt(variance) };
}

export function buildStratifiedFolds(
  samples: MlpSample[],
  requestedK: number,
  rng: () => number
): MlpSample[][] {
  const k = Math.max(2, Math.min(10, Math.floor(requestedK || 5), Math.floor(samples.length / 2)));
  const byClass = new Map<string, MlpSample[]>();
  for (const s of samples) {
    const list = byClass.get(s.className);
    if (list) list.push(s);
    else byClass.set(s.className, [s]);
  }
  const folds: MlpSample[][] = Array.from({ length: k }, () => []);
  const sortedClasses = Array.from(byClass.keys()).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  let cursor = 0;
  for (const cls of sortedClasses) {
    const bucket = [...(byClass.get(cls) ?? [])];
    shuffleInPlace(bucket, rng);
    for (const s of bucket) {
      folds[cursor % k].push(s);
      cursor++;
    }
  }
  return folds.filter((f) => f.length > 0);
}

function splitStratifiedHoldout(
  samples: MlpSample[],
  testRatio: number,
  rng: () => number
): { trainSamples: MlpSample[]; valSamples: MlpSample[] } {
  const byClass = new Map<string, MlpSample[]>();
  for (const s of samples) {
    const list = byClass.get(s.className);
    if (list) list.push(s);
    else byClass.set(s.className, [s]);
  }
  const trainSamples: MlpSample[] = [];
  const valSamples: MlpSample[] = [];
  const sortedClasses = Array.from(byClass.keys()).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  for (const cls of sortedClasses) {
    const bucket = [...(byClass.get(cls) ?? [])];
    shuffleInPlace(bucket, rng);
    if (bucket.length < 2) {
      trainSamples.push(...bucket);
      continue;
    }
    const valCount = Math.max(1, Math.min(bucket.length - 1, Math.round(bucket.length * testRatio)));
    valSamples.push(...bucket.slice(0, valCount));
    trainSamples.push(...bucket.slice(valCount));
  }
  if (valSamples.length === 0 && trainSamples.length >= 2) {
    valSamples.push(trainSamples.pop()!);
  }
  return { trainSamples, valSamples };
}

function normalizeTrainingOptions(options: TrainingOptions = {}) {
  const epochs = Math.max(5, Math.min(350, options.epochs ?? 120));
  const batchSize = Math.max(4, Math.min(64, options.batchSize ?? 32));
  const learningRate = Math.max(0.0001, Math.min(0.05, options.learningRate ?? 0.0025));
  const archId: ModelArchitectureId =
    options.architectureId && options.architectureId in MODEL_ARCHITECTURES
      ? options.architectureId
      : 'basic_mlp';
  const splitStrategy: SplitStrategy =
    options.splitStrategy === 'random_80_20' ||
    options.splitStrategy === 'kfold_cv' ||
    options.splitStrategy === 'deduplicated_80_20'
      ? options.splitStrategy
      : 'deduplicated_80_20';
  const cvFolds = Math.max(2, Math.min(10, Math.round(options.cvFolds ?? 5)));
  const classWeighted = options.classWeighted ?? true;
  const augmentJitter = options.augmentJitter ?? true;
  return {
    epochs,
    batchSize,
    learningRate,
    spec: MODEL_ARCHITECTURES[archId],
    splitStrategy,
    cvFolds,
    classWeighted,
    augmentJitter,
  };
}

export function computeClassCentroids(
  classes: string[],
  samples: MlpSample[],
  inputDim = 40
): ClassCentroidProfile[] {
  const sums = new Map<string, { counts: number; vec: Float64Array }>();
  for (const cls of classes) {
    sums.set(cls, { counts: 0, vec: new Float64Array(inputDim) });
  }
  for (const s of samples) {
    const entry = sums.get(s.className);
    if (!entry) continue;
    entry.counts++;
    for (let d = 0; d < inputDim; d++) {
      entry.vec[d] += s.features[d] ?? 0;
    }
  }
  return classes.map((cls) => {
    const entry = sums.get(cls)!;
    const meanMfcc: number[] = [];
    for (let d = 0; d < inputDim; d++) {
      meanMfcc.push(
        entry.counts > 0 ? Number((entry.vec[d] / entry.counts).toFixed(4)) || 0 : 0
      );
    }
    return {
      className: cls,
      sampleCount: entry.counts,
      meanMfcc,
    };
  });
}

function computeBalancedClassWeights(
  numClasses: number,
  yTrain: number[],
  enabled: boolean
): number[] {
  if (!enabled) {
    return Array.from({ length: numClasses }, () => 1);
  }
  const counts = new Array<number>(numClasses).fill(0);
  for (const y of yTrain) {
    if (y >= 0 && y < numClasses) counts[y]++;
  }
  const total = Math.max(1, yTrain.length);
  return counts.map((count) => {
    if (count === 0) return 1;
    const raw = total / (numClasses * count);
    return Number(Math.max(0.5, Math.min(4.0, raw)).toFixed(4));
  });
}

function initTrainingContextFromSplit(params: {
  datasetId: DatasetId;
  classes: string[];
  trainSamples: MlpSample[];
  valSamples: MlpSample[];
  spec: ArchitectureSpec;
  epochs: number;
  batchSize: number;
  learningRate: number;
  splitStrategy: SplitStrategy;
  totalInputSamples: number;
  uniqueSamples: number;
  duplicatesRemoved: number;
  leakageCount: number;
  classWeighted: boolean;
  augmentJitter: boolean;
  centroidSourceSamples?: MlpSample[];
  seed: number;
  startTime: number;
}): TrainingContext {
  const {
    datasetId,
    classes,
    trainSamples,
    valSamples,
    spec,
    epochs,
    batchSize,
    learningRate,
    splitStrategy,
    totalInputSamples,
    uniqueSamples,
    duplicatesRemoved,
    leakageCount,
    classWeighted,
    augmentJitter,
    centroidSourceSamples,
    seed,
    startTime,
  } = params;
  const inputDim = 40;
  const rng = createSeededRng(seed);
  const numClasses = classes.length;
  const classToIdx = new Map<string, number>();
  classes.forEach((c, idx) => classToIdx.set(c, idx));

  const featureMean = new Float64Array(inputDim);
  const featureStd = new Float64Array(inputDim);

  for (const s of trainSamples) {
    const f = s.features;
    for (let d = 0; d < inputDim; d++) {
      featureMean[d] += f[d] ?? 0;
    }
  }
  for (let d = 0; d < inputDim; d++) {
    featureMean[d] /= Math.max(1, trainSamples.length);
  }
  for (const s of trainSamples) {
    const f = s.features;
    for (let d = 0; d < inputDim; d++) {
      const diff = (f[d] ?? 0) - featureMean[d];
      featureStd[d] += diff * diff;
    }
  }
  for (let d = 0; d < inputDim; d++) {
    featureStd[d] = Math.sqrt(featureStd[d] / Math.max(1, trainSamples.length)) || 1;
  }

  const encodeFeatures = (raw: number[]): Float64Array => {
    const vec = new Float64Array(inputDim);
    for (let d = 0; d < inputDim; d++) {
      vec[d] = ((raw[d] ?? 0) - featureMean[d]) / featureStd[d];
    }
    return vec;
  };

  const xTrain = trainSamples.map((s) => encodeFeatures(s.features));
  const yTrain = trainSamples.map((s) => classToIdx.get(s.className)!);
  const xTest = valSamples.map((s) => encodeFeatures(s.features));
  const yTest = valSamples.map((s) => classToIdx.get(s.className)!);

  const classWeights = computeBalancedClassWeights(numClasses, yTrain, classWeighted);
  const classCentroids = computeClassCentroids(
    classes,
    centroidSourceSamples ?? trainSamples,
    inputDim
  );

  const layerDims = [inputDim, ...spec.hiddenDims, numClasses];
  const layers: DenseLayerWeights[] = [];
  for (let l = 0; l < layerDims.length - 1; l++) {
    const inDim = layerDims[l];
    const outDim = layerDims[l + 1];
    const dropout = l < spec.dropouts.length ? spec.dropouts[l] : 0;
    layers.push({
      inDim,
      outDim,
      dropout,
      w: glorotUniform(inDim, outDim, rng),
      b: new Float64Array(outDim),
    });
  }

  const bestLayers = layers.map((l) => ({
    ...l,
    w: new Float64Array(l.w),
    b: new Float64Array(l.b),
  }));

  const adamStates = layers.map((l) => ({
    mw: new Float64Array(l.w.length),
    vw: new Float64Array(l.w.length),
    mb: new Float64Array(l.b.length),
    vb: new Float64Array(l.b.length),
  }));

  const grads = layers.map((l) => ({
    gw: new Float64Array(l.w.length),
    gb: new Float64Array(l.b.length),
  }));

  const activations = layers.map((l) => new Float64Array(l.outDim));
  const masks = layers.map((l) => new Float64Array(l.outDim));
  const deltas = layers.map((l) => new Float64Array(l.outDim));

  return {
    datasetId,
    spec,
    epochs,
    batchSize,
    learningRate,
    splitStrategy,
    totalInputSamples,
    uniqueSamples,
    duplicatesRemoved,
    leakageCount,
    classWeighted,
    augmentJitter,
    classWeights,
    classCentroids,
    augBuffer: new Float64Array(inputDim),
    startTime,
    rng,
    classes,
    inputDim,
    featureMean,
    featureStd,
    xTrain,
    yTrain,
    xTest,
    yTest,
    layers,
    bestLayers,
    bestValLoss: Infinity,
    bestEpoch: 1,
    adamStates,
    grads,
    activations,
    masks,
    deltas,
    trainOrder: xTrain.map((_, i) => i),
    adamStep: 0,
    history: [],
  };
}

function initTrainingContext(
  datasetId: DatasetId,
  samples: MlpSample[],
  options: TrainingOptions = {}
): TrainingContext {
  if (samples.length < 4) {
    throw new Error('At least 4 valid audio samples are required to train the classifier');
  }
  const startTime = Date.now();
  const { epochs, batchSize, learningRate, spec, splitStrategy, classWeighted, augmentJitter } =
    normalizeTrainingOptions(options);
  const splitRng = createSeededRng(42);
  const { unique, duplicatesRemoved } = deduplicateSamples(samples);
  const classes = Array.from(new Set(samples.map((s) => s.className))).sort((a, b) =>
    a < b ? -1 : a > b ? 1 : 0
  );
  const numClasses = classes.length;

  let trainSamples: MlpSample[];
  let valSamples: MlpSample[];
  let effectiveDuplicatesRemoved = 0;

  if (splitStrategy === 'random_80_20') {
    const indices = samples.map((_, idx) => idx);
    shuffleInPlace(indices, splitRng);
    const testCount = Math.max(
      numClasses,
      Math.min(indices.length - numClasses, Math.round(indices.length * 0.2))
    );
    valSamples = indices.slice(0, testCount).map((idx) => samples[idx]);
    trainSamples = indices.slice(testCount).map((idx) => samples[idx]);
    effectiveDuplicatesRemoved = 0;
  } else {
    if (unique.length < 4) {
      throw new Error('At least 4 unique audio samples are required for a deduplicated split');
    }
    const split = splitStratifiedHoldout(unique, 0.2, splitRng);
    trainSamples = split.trainSamples;
    valSamples = split.valSamples;
    effectiveDuplicatesRemoved = duplicatesRemoved;
  }

  const leakageCount = countOverlapLeakage(trainSamples, valSamples);

  return initTrainingContextFromSplit({
    datasetId,
    classes,
    trainSamples,
    valSamples,
    spec,
    epochs,
    batchSize,
    learningRate,
    splitStrategy,
    totalInputSamples: samples.length,
    uniqueSamples: unique.length,
    duplicatesRemoved: effectiveDuplicatesRemoved,
    leakageCount,
    classWeighted,
    augmentJitter,
    centroidSourceSamples: trainSamples,
    seed: 42,
    startTime,
  });
}

function forwardInference(
  layers: DenseLayerWeights[],
  x: Float64Array,
  activations: Float64Array[]
): Float64Array {
  let prev = x;
  for (let l = 0; l < layers.length; l++) {
    const layer = layers[l];
    const out = activations[l];
    const isLast = l === layers.length - 1;
    for (let j = 0; j < layer.outDim; j++) {
      let sum = layer.b[j];
      for (let i = 0; i < layer.inDim; i++) {
        sum += prev[i] * layer.w[i * layer.outDim + j];
      }
      out[j] = isLast ? sum : sum > 0 ? sum : 0;
    }
    prev = out;
  }
  const lastIdx = layers.length - 1;
  return softmax(activations[lastIdx], layers[lastIdx].outDim);
}

function evaluateSet(
  layers: DenseLayerWeights[],
  xs: Float64Array[],
  ys: number[],
  activations: Float64Array[]
): { loss: number; accuracy: number } {
  const numClasses = layers[layers.length - 1].outDim;
  let totalLoss = 0;
  let correct = 0;
  for (let s = 0; s < xs.length; s++) {
    const probs = forwardInference(layers, xs[s], activations);
    const target = ys[s];
    totalLoss += -Math.log(Math.max(1e-12, probs[target]));
    let pred = 0;
    for (let k = 1; k < numClasses; k++) {
      if (probs[k] > probs[pred]) pred = k;
    }
    if (pred === target) correct++;
  }
  return {
    loss: totalLoss / Math.max(1, xs.length),
    accuracy: correct / Math.max(1, xs.length),
  };
}

function runSingleEpoch(ctx: TrainingContext, epoch: number): EpochMetric {
  const {
    rng,
    xTrain,
    yTrain,
    xTest,
    yTest,
    layers,
    bestLayers,
    adamStates,
    grads,
    activations,
    masks,
    deltas,
    trainOrder,
    batchSize,
    learningRate,
  } = ctx;

  const numLayers = layers.length;
  const numClasses = layers[numLayers - 1].outDim;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-7;

  for (let i = trainOrder.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = trainOrder[i];
    trainOrder[i] = trainOrder[j];
    trainOrder[j] = tmp;
  }

  let epochLoss = 0;
  let epochCorrect = 0;

  for (let bStart = 0; bStart < trainOrder.length; bStart += batchSize) {
    const bEnd = Math.min(trainOrder.length, bStart + batchSize);
    const curBatch = bEnd - bStart;

    for (let l = 0; l < numLayers; l++) {
      grads[l].gw.fill(0);
      grads[l].gb.fill(0);
    }

    for (let bi = bStart; bi < bEnd; bi++) {
      const sIdx = trainOrder[bi];
      const baseX = xTrain[sIdx];
      let x = baseX;
      if (ctx.augmentJitter) {
        const buf = ctx.augBuffer;
        for (let d = 0; d < buf.length; d++) {
          const jitter = (rng() + rng() + rng() - 1.5) * 0.08;
          buf[d] = rng() < 0.03 ? 0 : baseX[d] + jitter;
        }
        x = buf;
      }
      const target = yTrain[sIdx];
      const sampleWeight = ctx.classWeights[target] ?? 1;

      // Forward pass with ReLU + Inverted Dropout on hidden layers
      let prevInput = x;
      for (let l = 0; l < numLayers; l++) {
        const layer = layers[l];
        const act = activations[l];
        const mask = masks[l];
        const isLast = l === numLayers - 1;
        const keepScale = layer.dropout > 0 ? 1 / (1 - layer.dropout) : 1;

        for (let j = 0; j < layer.outDim; j++) {
          let sum = layer.b[j];
          for (let i = 0; i < layer.inDim; i++) {
            sum += prevInput[i] * layer.w[i * layer.outDim + j];
          }
          if (isLast) {
            act[j] = sum;
            mask[j] = 1;
          } else if (sum > 0) {
            const keep = layer.dropout > 0 ? (rng() >= layer.dropout ? keepScale : 0) : 1;
            mask[j] = keep;
            act[j] = sum * keep;
          } else {
            mask[j] = 0;
            act[j] = 0;
          }
        }
        prevInput = act;
      }

      const probs = softmax(activations[numLayers - 1], numClasses);
      epochLoss += -Math.log(Math.max(1e-12, probs[target])) * sampleWeight;

      let pred = 0;
      for (let k = 1; k < numClasses; k++) {
        if (probs[k] > probs[pred]) pred = k;
      }
      if (pred === target) epochCorrect++;

      // Class-weighted cross-entropy output gradient
      const outDelta = deltas[numLayers - 1];
      for (let k = 0; k < numClasses; k++) {
        outDelta[k] = (probs[k] - (k === target ? 1 : 0)) * sampleWeight;
      }

      // Backprop through all layers
      for (let l = numLayers - 1; l >= 0; l--) {
        const layer = layers[l];
        const delta = deltas[l];
        const layerInput = l === 0 ? x : activations[l - 1];
        const gb = grads[l].gb;
        const gw = grads[l].gw;

        for (let j = 0; j < layer.outDim; j++) {
          gb[j] += delta[j];
        }

        if (l > 0) {
          const prevDelta = deltas[l - 1];
          const prevMask = masks[l - 1];
          for (let i = 0; i < layer.inDim; i++) {
            const inVal = layerInput[i];
            const base = i * layer.outDim;
            let gSum = 0;
            for (let j = 0; j < layer.outDim; j++) {
              const dj = delta[j];
              gw[base + j] += inVal * dj;
              gSum += dj * layer.w[base + j];
            }
            prevDelta[i] = gSum * prevMask[i];
          }
        } else {
          for (let i = 0; i < layer.inDim; i++) {
            const inVal = layerInput[i];
            const base = i * layer.outDim;
            for (let j = 0; j < layer.outDim; j++) {
              gw[base + j] += inVal * delta[j];
            }
          }
        }
      }
    }

    // Adam optimizer step
    const invBatch = 1 / curBatch;
    ctx.adamStep++;
    const b1Pow = 1 - Math.pow(beta1, ctx.adamStep);
    const b2Pow = 1 - Math.pow(beta2, ctx.adamStep);

    for (let l = 0; l < numLayers; l++) {
      const layer = layers[l];
      const st = adamStates[l];
      const g = grads[l];

      for (let i = 0; i < layer.w.length; i++) {
        const grad = g.gw[i] * invBatch;
        st.mw[i] = beta1 * st.mw[i] + (1 - beta1) * grad;
        st.vw[i] = beta2 * st.vw[i] + (1 - beta2) * grad * grad;
        const mHat = st.mw[i] / b1Pow;
        const vHat = st.vw[i] / b2Pow;
        layer.w[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }
      for (let i = 0; i < layer.b.length; i++) {
        const grad = g.gb[i] * invBatch;
        st.mb[i] = beta1 * st.mb[i] + (1 - beta1) * grad;
        st.vb[i] = beta2 * st.vb[i] + (1 - beta2) * grad * grad;
        const mHat = st.mb[i] / b1Pow;
        const vHat = st.vb[i] / b2Pow;
        layer.b[i] -= (learningRate * mHat) / (Math.sqrt(vHat) + eps);
      }
    }
  }

  const valEval = evaluateSet(layers, xTest, yTest, activations);
  const trainLoss = epochLoss / Math.max(1, xTrain.length);
  const trainAcc = epochCorrect / Math.max(1, xTrain.length);

  if (valEval.loss < ctx.bestValLoss) {
    ctx.bestValLoss = valEval.loss;
    ctx.bestEpoch = epoch;
    for (let l = 0; l < numLayers; l++) {
      bestLayers[l].w.set(layers[l].w);
      bestLayers[l].b.set(layers[l].b);
    }
  }

  const metric: EpochMetric = {
    epoch,
    loss: Number(trainLoss.toFixed(4)),
    accuracy: Number(trainAcc.toFixed(4)),
    valLoss: Number(valEval.loss.toFixed(4)),
    valAccuracy: Number(valEval.accuracy.toFixed(4)),
  };
  ctx.history.push(metric);
  return metric;
}

function finalizeModel(
  ctx: TrainingContext,
  cvOverride?: {
    confusionMatrix: number[][];
    cvSummary: CrossValidationSummary;
    totalOutOfFoldSamples: number;
  }
): TrainedMlpModel {
  const {
    datasetId,
    spec,
    classes,
    inputDim,
    learningRate,
    batchSize,
    splitStrategy,
    totalInputSamples,
    uniqueSamples,
    duplicatesRemoved,
    leakageCount,
    classWeighted,
    augmentJitter,
    classWeights,
    classCentroids,
    featureMean,
    featureStd,
    xTrain,
    yTrain,
    xTest,
    yTest,
    bestLayers,
    bestEpoch,
    activations,
    history,
    startTime,
  } = ctx;

  const numClasses = classes.length;
  const finalTrain = evaluateSet(bestLayers, xTrain, yTrain, activations);
  const finalTest = evaluateSet(bestLayers, xTest, yTest, activations);

  let confusionMatrix: number[][];
  if (cvOverride) {
    confusionMatrix = cvOverride.confusionMatrix;
  } else {
    confusionMatrix = Array.from({ length: numClasses }, () =>
      Array.from({ length: numClasses }, () => 0)
    );
    for (let s = 0; s < xTest.length; s++) {
      const probs = forwardInference(bestLayers, xTest[s], activations);
      let pred = 0;
      for (let k = 1; k < numClasses; k++) {
        if (probs[k] > probs[pred]) pred = k;
      }
      confusionMatrix[yTest[s]][pred]++;
    }
  }

  const { perClassMetrics, macroPrecision, macroRecall, macroF1, weightedF1 } =
    computeClassificationMetrics(classes, confusionMatrix);

  const architecture: ModelArchitectureLayer[] = [];
  let totalParams = 0;
  bestLayers.forEach((layer, idx) => {
    const params = layer.inDim * layer.outDim + layer.outDim;
    totalParams += params;
    const isLast = idx === bestLayers.length - 1;
    architecture.push({
      name: `dense_${idx + 1}`,
      type: 'Dense',
      outputShape: `(None, ${layer.outDim})`,
      params,
      activation: isLast ? 'softmax' : 'relu',
    });
    if (!isLast && layer.dropout > 0) {
      architecture.push({
        name: `dropout_${idx + 1}`,
        type: 'Dropout',
        outputShape: `(None, ${layer.outDim})`,
        params: 0,
        rate: layer.dropout,
      });
    }
  });

  const reportedTestAccuracy = cvOverride
    ? cvOverride.cvSummary.meanValAccuracy
    : finalTest.accuracy;
  const reportedTestLoss = cvOverride
    ? cvOverride.cvSummary.meanValLoss
    : finalTest.loss;

  return {
    datasetId,
    architectureId: spec.id,
    architectureName: spec.name,
    classes,
    inputDim,
    hiddenDim: spec.hiddenDims[0],
    learningRate,
    batchSize,
    totalParams,
    trainSamples: xTrain.length,
    testSamples: cvOverride ? cvOverride.totalOutOfFoldSamples : xTest.length,
    epochsTrained: history.length,
    bestEpoch,
    trainAccuracy: Number(finalTrain.accuracy.toFixed(4)),
    testAccuracy: Number(reportedTestAccuracy.toFixed(4)),
    finalTrainLoss: Number(finalTrain.loss.toFixed(4)),
    finalTestLoss: Number(reportedTestLoss.toFixed(4)),
    macroPrecision,
    macroRecall,
    macroF1,
    weightedF1,
    durationMs: Date.now() - startTime,
    splitStrategy,
    totalInputSamples,
    uniqueSamples,
    duplicatesRemoved,
    leakageCount,
    classWeighted,
    augmentJitter,
    classWeights,
    classCentroids,
    cvSummary: cvOverride ? cvOverride.cvSummary : null,
    history,
    perClassMetrics,
    confusionMatrix,
    architecture,
    featureMean,
    featureStd,
    layers: bestLayers,
  };
}

function evaluateFoldMetrics(ctx: TrainingContext): {
  foldResult: Omit<CrossValidationFoldResult, 'fold'>;
  predictions: Array<{ actual: number; predicted: number }>;
} {
  const numClasses = ctx.classes.length;
  const finalTrain = evaluateSet(ctx.bestLayers, ctx.xTrain, ctx.yTrain, ctx.activations);
  const finalVal = evaluateSet(ctx.bestLayers, ctx.xTest, ctx.yTest, ctx.activations);
  const foldMatrix: number[][] = Array.from({ length: numClasses }, () =>
    Array.from({ length: numClasses }, () => 0)
  );
  const predictions: Array<{ actual: number; predicted: number }> = [];
  for (let s = 0; s < ctx.xTest.length; s++) {
    const probs = forwardInference(ctx.bestLayers, ctx.xTest[s], ctx.activations);
    let pred = 0;
    for (let k = 1; k < numClasses; k++) {
      if (probs[k] > probs[pred]) pred = k;
    }
    foldMatrix[ctx.yTest[s]][pred]++;
    predictions.push({ actual: ctx.yTest[s], predicted: pred });
  }
  const { macroF1 } = computeClassificationMetrics(ctx.classes, foldMatrix);
  return {
    foldResult: {
      trainSamples: ctx.xTrain.length,
      valSamples: ctx.xTest.length,
      bestEpoch: ctx.bestEpoch,
      trainAccuracy: Number(finalTrain.accuracy.toFixed(4)),
      valAccuracy: Number(finalVal.accuracy.toFixed(4)),
      valLoss: Number(finalVal.loss.toFixed(4)),
      macroF1,
    },
    predictions,
  };
}

function buildCvSummary(foldResults: CrossValidationFoldResult[]): CrossValidationSummary {
  const accStats = meanAndStdSimple(foldResults.map((f) => f.valAccuracy));
  const f1Stats = meanAndStdSimple(foldResults.map((f) => f.macroF1));
  const lossStats = meanAndStdSimple(foldResults.map((f) => f.valLoss));
  return {
    k: foldResults.length,
    folds: foldResults,
    meanValAccuracy: Number(accStats.mean.toFixed(4)),
    stdValAccuracy: Number(accStats.std.toFixed(4)),
    meanMacroF1: Number(f1Stats.mean.toFixed(4)),
    stdMacroF1: Number(f1Stats.std.toFixed(4)),
    meanValLoss: Number(lossStats.mean.toFixed(4)),
    stdValLoss: Number(lossStats.std.toFixed(4)),
  };
}

export function trainMlpClassifier(
  datasetId: DatasetId,
  samples: MlpSample[],
  options: TrainingOptions = {}
): TrainedMlpModel {
  const opts = normalizeTrainingOptions(options);
  if (opts.splitStrategy === 'kfold_cv') {
    const startTime = Date.now();
    const { unique, duplicatesRemoved } = deduplicateSamples(samples);
    if (unique.length < 4) {
      throw new Error('At least 4 unique audio samples are required for K-fold cross-validation');
    }
    const classes = Array.from(new Set(unique.map((s) => s.className))).sort((a, b) =>
      a < b ? -1 : a > b ? 1 : 0
    );
    const numClasses = classes.length;
    const folds = buildStratifiedFolds(unique, opts.cvFolds, createSeededRng(42));
    const pooledMatrix: number[][] = Array.from({ length: numClasses }, () =>
      Array.from({ length: numClasses }, () => 0)
    );
    const foldResults: CrossValidationFoldResult[] = [];
    let bestCtx: TrainingContext | null = null;
    let totalOutOfFold = 0;

    for (let fIdx = 0; fIdx < folds.length; fIdx++) {
      const valSamples = folds[fIdx];
      const trainSamples: MlpSample[] = [];
      for (let j = 0; j < folds.length; j++) {
        if (j !== fIdx) trainSamples.push(...folds[j]);
      }
      const ctx = initTrainingContextFromSplit({
        datasetId,
        classes,
        trainSamples,
        valSamples,
        spec: opts.spec,
        epochs: opts.epochs,
        batchSize: opts.batchSize,
        learningRate: opts.learningRate,
        splitStrategy: 'kfold_cv',
        totalInputSamples: samples.length,
        uniqueSamples: unique.length,
        duplicatesRemoved,
        leakageCount: countOverlapLeakage(trainSamples, valSamples),
        classWeighted: opts.classWeighted,
        augmentJitter: opts.augmentJitter,
        centroidSourceSamples: unique,
        seed: 42 + fIdx * 101,
        startTime,
      });
      for (let epoch = 1; epoch <= ctx.epochs; epoch++) {
        runSingleEpoch(ctx, epoch);
      }
      const { foldResult, predictions } = evaluateFoldMetrics(ctx);
      foldResults.push({ fold: fIdx + 1, ...foldResult });
      for (const p of predictions) {
        pooledMatrix[p.actual][p.predicted]++;
        totalOutOfFold++;
      }
      if (!bestCtx || foldResult.valLoss < evaluateSet(bestCtx.bestLayers, bestCtx.xTest, bestCtx.yTest, bestCtx.activations).loss) {
        bestCtx = ctx;
      }
    }

    const cvSummary = buildCvSummary(foldResults);
    const selectedCtx = bestCtx!;
    selectedCtx.leakageCount = foldResults.length > 0 ? 0 : selectedCtx.leakageCount;
    return finalizeModel(selectedCtx, {
      confusionMatrix: pooledMatrix,
      cvSummary,
      totalOutOfFoldSamples: totalOutOfFold,
    });
  }

  const ctx = initTrainingContext(datasetId, samples, options);
  for (let epoch = 1; epoch <= ctx.epochs; epoch++) {
    runSingleEpoch(ctx, epoch);
  }
  return finalizeModel(ctx);
}

export async function trainMlpClassifierAsync(
  datasetId: DatasetId,
  samples: MlpSample[],
  options: TrainingOptions,
  callbacks: {
    onEpoch?: (
      metric: EpochMetric,
      totalEpochs: number,
      meta?: { fold: number; totalFolds: number; currentStep: number; totalSteps: number }
    ) => void;
    shouldStop?: () => boolean;
  } = {}
): Promise<{ model: TrainedMlpModel; stoppedEarly: boolean }> {
  const opts = normalizeTrainingOptions(options);
  if (opts.splitStrategy === 'kfold_cv') {
    const startTime = Date.now();
    const { unique, duplicatesRemoved } = deduplicateSamples(samples);
    if (unique.length < 4) {
      throw new Error('At least 4 unique audio samples are required for K-fold cross-validation');
    }
    const classes = Array.from(new Set(unique.map((s) => s.className))).sort((a, b) =>
      a < b ? -1 : a > b ? 1 : 0
    );
    const numClasses = classes.length;
    const folds = buildStratifiedFolds(unique, opts.cvFolds, createSeededRng(42));
    const totalFolds = folds.length;
    const totalSteps = totalFolds * opts.epochs;
    const pooledMatrix: number[][] = Array.from({ length: numClasses }, () =>
      Array.from({ length: numClasses }, () => 0)
    );
    const foldResults: CrossValidationFoldResult[] = [];
    let bestCtx: TrainingContext | null = null;
    let bestFoldLoss = Infinity;
    let lastCtx: TrainingContext | null = null;
    let totalOutOfFold = 0;
    let currentStep = 0;
    let stoppedEarly = false;

    for (let fIdx = 0; fIdx < totalFolds; fIdx++) {
      if (callbacks.shouldStop?.()) {
        stoppedEarly = true;
        break;
      }
      const valSamples = folds[fIdx];
      const trainSamples: MlpSample[] = [];
      for (let j = 0; j < totalFolds; j++) {
        if (j !== fIdx) trainSamples.push(...folds[j]);
      }
      const ctx = initTrainingContextFromSplit({
        datasetId,
        classes,
        trainSamples,
        valSamples,
        spec: opts.spec,
        epochs: opts.epochs,
        batchSize: opts.batchSize,
        learningRate: opts.learningRate,
        splitStrategy: 'kfold_cv',
        totalInputSamples: samples.length,
        uniqueSamples: unique.length,
        duplicatesRemoved,
        leakageCount: countOverlapLeakage(trainSamples, valSamples),
        classWeighted: opts.classWeighted,
        augmentJitter: opts.augmentJitter,
        centroidSourceSamples: unique,
        seed: 42 + fIdx * 101,
        startTime,
      });
      lastCtx = ctx;

      for (let epoch = 1; epoch <= ctx.epochs; epoch++) {
        if (callbacks.shouldStop?.()) {
          stoppedEarly = true;
          break;
        }
        const metric = runSingleEpoch(ctx, epoch);
        currentStep++;
        callbacks.onEpoch?.(metric, opts.epochs, {
          fold: fIdx + 1,
          totalFolds,
          currentStep,
          totalSteps,
        });
        await new Promise<void>((resolve) => setImmediate(resolve));
      }

      if (ctx.history.length > 0) {
        const { foldResult, predictions } = evaluateFoldMetrics(ctx);
        foldResults.push({ fold: fIdx + 1, ...foldResult });
        for (const p of predictions) {
          pooledMatrix[p.actual][p.predicted]++;
          totalOutOfFold++;
        }
        if (!bestCtx || foldResult.valLoss < bestFoldLoss) {
          bestCtx = ctx;
          bestFoldLoss = foldResult.valLoss;
        }
      }

      if (stoppedEarly) break;
    }

    const selectedCtx = bestCtx ?? lastCtx!;
    if (foldResults.length > 0) {
      const cvSummary = buildCvSummary(foldResults);
      return {
        model: finalizeModel(selectedCtx, {
          confusionMatrix: pooledMatrix,
          cvSummary,
          totalOutOfFoldSamples: totalOutOfFold,
        }),
        stoppedEarly,
      };
    }
    return { model: finalizeModel(selectedCtx), stoppedEarly };
  }

  const ctx = initTrainingContext(datasetId, samples, options);
  let stoppedEarly = false;

  for (let epoch = 1; epoch <= ctx.epochs; epoch++) {
    if (callbacks.shouldStop?.()) {
      stoppedEarly = true;
      break;
    }
    const metric = runSingleEpoch(ctx, epoch);
    callbacks.onEpoch?.(metric, ctx.epochs, {
      fold: 1,
      totalFolds: 1,
      currentStep: epoch,
      totalSteps: ctx.epochs,
    });
    await new Promise<void>((resolve) => setImmediate(resolve));
  }

  return { model: finalizeModel(ctx), stoppedEarly };
}

export function serializeTrainedModelArtifact(model: TrainedMlpModel): SerializedModelArtifact {
  return {
    formatVersion: 1,
    exportedAt: new Date().toISOString(),
    datasetId: model.datasetId,
    architectureId: model.architectureId,
    architectureName: model.architectureName,
    classes: [...model.classes],
    inputDim: model.inputDim,
    hiddenDim: model.hiddenDim,
    learningRate: model.learningRate,
    batchSize: model.batchSize,
    totalParams: model.totalParams,
    trainSamples: model.trainSamples,
    testSamples: model.testSamples,
    epochsTrained: model.epochsTrained,
    bestEpoch: model.bestEpoch,
    trainAccuracy: model.trainAccuracy,
    testAccuracy: model.testAccuracy,
    finalTrainLoss: model.finalTrainLoss,
    finalTestLoss: model.finalTestLoss,
    macroPrecision: model.macroPrecision,
    macroRecall: model.macroRecall,
    macroF1: model.macroF1,
    weightedF1: model.weightedF1,
    durationMs: model.durationMs,
    splitStrategy: model.splitStrategy,
    totalInputSamples: model.totalInputSamples,
    uniqueSamples: model.uniqueSamples,
    duplicatesRemoved: model.duplicatesRemoved,
    leakageCount: model.leakageCount,
    classWeighted: model.classWeighted,
    augmentJitter: model.augmentJitter,
    classWeights: [...model.classWeights],
    classCentroids: model.classCentroids.map((c) => ({
      className: c.className,
      sampleCount: c.sampleCount,
      meanMfcc: [...c.meanMfcc],
    })),
    cvSummary: model.cvSummary,
    history: model.history,
    perClassMetrics: model.perClassMetrics,
    confusionMatrix: model.confusionMatrix,
    architecture: model.architecture,
    featureMean: Array.from(model.featureMean),
    featureStd: Array.from(model.featureStd),
    layers: model.layers.map((l) => ({
      inDim: l.inDim,
      outDim: l.outDim,
      dropout: l.dropout,
      w: Array.from(l.w),
      b: Array.from(l.b),
    })),
  };
}

export function hydrateTrainedModelArtifact(raw: unknown): TrainedMlpModel | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Partial<SerializedModelArtifact>;
  if (
    !obj.datasetId ||
    !Array.isArray(obj.classes) ||
    !Array.isArray(obj.featureMean) ||
    !Array.isArray(obj.featureStd) ||
    !Array.isArray(obj.layers) ||
    obj.layers.length === 0
  ) {
    return null;
  }
  const inputDim = typeof obj.inputDim === 'number' ? obj.inputDim : 40;
  if (obj.featureMean.length !== inputDim || obj.featureStd.length !== inputDim) {
    return null;
  }
  const layers: DenseLayerWeights[] = [];
  for (const l of obj.layers) {
    if (
      !l ||
      typeof l.inDim !== 'number' ||
      typeof l.outDim !== 'number' ||
      !Array.isArray(l.w) ||
      !Array.isArray(l.b) ||
      l.w.length !== l.inDim * l.outDim ||
      l.b.length !== l.outDim
    ) {
      return null;
    }
    layers.push({
      inDim: l.inDim,
      outDim: l.outDim,
      dropout: typeof l.dropout === 'number' ? l.dropout : 0,
      w: Float64Array.from(l.w),
      b: Float64Array.from(l.b),
    });
  }

  return {
    datasetId: obj.datasetId,
    architectureId: obj.architectureId ?? 'basic_mlp',
    architectureName: obj.architectureName ?? 'Sequential MLP (Default)',
    classes: obj.classes,
    inputDim,
    hiddenDim: obj.hiddenDim ?? 256,
    learningRate: obj.learningRate ?? 0.0025,
    batchSize: obj.batchSize ?? 32,
    totalParams: obj.totalParams ?? 0,
    trainSamples: obj.trainSamples ?? 0,
    testSamples: obj.testSamples ?? 0,
    epochsTrained: obj.epochsTrained ?? 0,
    bestEpoch: obj.bestEpoch ?? 1,
    trainAccuracy: obj.trainAccuracy ?? 0,
    testAccuracy: obj.testAccuracy ?? 0,
    finalTrainLoss: obj.finalTrainLoss ?? 0,
    finalTestLoss: obj.finalTestLoss ?? 0,
    macroPrecision: obj.macroPrecision ?? 0,
    macroRecall: obj.macroRecall ?? 0,
    macroF1: obj.macroF1 ?? 0,
    weightedF1: obj.weightedF1 ?? 0,
    durationMs: obj.durationMs ?? 0,
    splitStrategy: obj.splitStrategy ?? 'deduplicated_80_20',
    totalInputSamples: obj.totalInputSamples ?? 0,
    uniqueSamples: obj.uniqueSamples ?? 0,
    duplicatesRemoved: obj.duplicatesRemoved ?? 0,
    leakageCount: obj.leakageCount ?? 0,
    classWeighted: obj.classWeighted ?? true,
    augmentJitter: obj.augmentJitter ?? true,
    classWeights: Array.isArray(obj.classWeights) ? obj.classWeights : [],
    classCentroids: Array.isArray(obj.classCentroids) ? obj.classCentroids : [],
    cvSummary: obj.cvSummary ?? null,
    history: Array.isArray(obj.history) ? obj.history : [],
    perClassMetrics: Array.isArray(obj.perClassMetrics) ? obj.perClassMetrics : [],
    confusionMatrix: Array.isArray(obj.confusionMatrix) ? obj.confusionMatrix : [],
    architecture: Array.isArray(obj.architecture) ? obj.architecture : [],
    featureMean: Float64Array.from(obj.featureMean),
    featureStd: Float64Array.from(obj.featureStd),
    layers,
  };
}

function buildPredictionExplainability(
  model: TrainedMlpModel,
  mfcc: number[],
  sortedProbs: Array<{ className: string; probability: number }>
): PredictionExplainability | undefined {
  if (!model.classCentroids || model.classCentroids.length === 0) return undefined;
  const predictedClass = sortedProbs[0]?.className ?? model.classes[0];
  const runnerUpClass = sortedProbs[1]?.className ?? null;
  const { inputDim, featureMean, featureStd } = model;

  const clipZ = new Float64Array(inputDim);
  let clipNormSq = 0;
  for (let d = 0; d < inputDim; d++) {
    const z = ((mfcc[d] ?? 0) - featureMean[d]) / (featureStd[d] || 1);
    clipZ[d] = z;
    clipNormSq += z * z;
  }
  const clipNorm = Math.sqrt(clipNormSq) || 1;

  const centroidDistances = model.classCentroids
    .map((centroid) => {
      let dot = 0;
      let centNormSq = 0;
      let l2Sq = 0;
      for (let d = 0; d < inputDim; d++) {
        const cz = ((centroid.meanMfcc[d] ?? 0) - featureMean[d]) / (featureStd[d] || 1);
        dot += clipZ[d] * cz;
        centNormSq += cz * cz;
        const diff = clipZ[d] - cz;
        l2Sq += diff * diff;
      }
      const denom = clipNorm * (Math.sqrt(centNormSq) || 1);
      return {
        className: centroid.className,
        cosineSimilarity: Number((dot / denom).toFixed(4)),
        standardizedDistance: Number(Math.sqrt(l2Sq).toFixed(3)),
      };
    })
    .sort((a, b) => a.standardizedDistance - b.standardizedDistance);

  const predictedCentroid =
    model.classCentroids.find((c) => c.className === predictedClass) ?? model.classCentroids[0];
  const runnerUpCentroid = runnerUpClass
    ? model.classCentroids.find((c) => c.className === runnerUpClass) ?? null
    : null;

  const bands: MfccDivergenceBand[] = [];
  for (let d = 0; d < inputDim; d++) {
    const zClip = clipZ[d];
    const zPred = ((predictedCentroid.meanMfcc[d] ?? 0) - featureMean[d]) / (featureStd[d] || 1);
    bands.push({
      bandIndex: d,
      clipValue: Number((mfcc[d] ?? 0).toFixed(3)) || 0,
      predictedCentroid: Number((predictedCentroid.meanMfcc[d] ?? 0).toFixed(3)) || 0,
      runnerUpCentroid: runnerUpCentroid
        ? Number((runnerUpCentroid.meanMfcc[d] ?? 0).toFixed(3)) || 0
        : null,
      zDiffFromPredicted: Number(Math.abs(zClip - zPred).toFixed(3)) || 0,
    });
  }

  const byClosest = [...bands].sort((a, b) => a.zDiffFromPredicted - b.zDiffFromPredicted);
  const byDiverging = [...bands].sort((a, b) => b.zDiffFromPredicted - a.zDiffFromPredicted);

  return {
    predictedClass,
    runnerUpClass,
    predictedCentroidMfcc: predictedCentroid.meanMfcc,
    runnerUpCentroidMfcc: runnerUpCentroid ? runnerUpCentroid.meanMfcc : null,
    centroidDistances,
    topMatchingBands: byClosest.slice(0, 6),
    topDivergingBands: byDiverging.slice(0, 6),
  };
}

export function predictWithMlp(model: TrainedMlpModel, mfcc: number[]): PredictionResult {
  const { inputDim, classes, featureMean, featureStd, layers } = model;
  const x = new Float64Array(inputDim);
  for (let d = 0; d < inputDim; d++) {
    x[d] = ((mfcc[d] ?? 0) - featureMean[d]) / featureStd[d];
  }

  const activations = layers.map((l) => new Float64Array(l.outDim));
  const probs = forwardInference(layers, x, activations);
  let bestIdx = 0;
  for (let k = 1; k < classes.length; k++) {
    if (probs[k] > probs[bestIdx]) bestIdx = k;
  }

  const probabilities = classes.map((className, idx) => ({
    className,
    probability: Number(probs[idx].toFixed(6)),
  }));
  const sortedProbs = [...probabilities].sort((a, b) => b.probability - a.probability);

  return {
    predictedClass: classes[bestIdx],
    confidence: Number(probs[bestIdx].toFixed(6)),
    probabilities: sortedProbs,
    mfcc,
    explainability: buildPredictionExplainability(model, mfcc, sortedProbs),
  };
}
