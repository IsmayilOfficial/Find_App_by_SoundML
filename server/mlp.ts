export type DatasetId = 'datasetM2' | 'dataset';
export type ModelArchitectureId = 'basic_mlp' | 'compact_mlp' | 'deep_mlp';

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
}

export interface TrainingOptions {
  epochs?: number;
  batchSize?: number;
  learningRate?: number;
  architectureId?: ModelArchitectureId;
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

function initTrainingContext(
  datasetId: DatasetId,
  samples: MlpSample[],
  options: TrainingOptions = {}
): TrainingContext {
  if (samples.length < 4) {
    throw new Error('At least 4 valid audio samples are required to train the classifier');
  }
  const startTime = Date.now();
  const epochs = Math.max(5, Math.min(350, options.epochs ?? 120));
  const batchSize = Math.max(4, Math.min(64, options.batchSize ?? 32));
  const learningRate = Math.max(0.0001, Math.min(0.05, options.learningRate ?? 0.0025));
  const archId: ModelArchitectureId =
    options.architectureId && options.architectureId in MODEL_ARCHITECTURES
      ? options.architectureId
      : 'basic_mlp';
  const spec = MODEL_ARCHITECTURES[archId];
  const inputDim = 40;
  const rng = createSeededRng(42);

  const classes = Array.from(new Set(samples.map((s) => s.className))).sort((a, b) =>
    a < b ? -1 : a > b ? 1 : 0
  );
  const numClasses = classes.length;
  const classToIdx = new Map<string, number>();
  classes.forEach((c, idx) => classToIdx.set(c, idx));

  const indices = samples.map((_, idx) => idx);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }

  const testCount = Math.max(numClasses, Math.min(indices.length - numClasses, Math.round(indices.length * 0.2)));
  const testIndices = indices.slice(0, testCount);
  const trainIndices = indices.slice(testCount);

  const featureMean = new Float64Array(inputDim);
  const featureStd = new Float64Array(inputDim);

  for (const idx of trainIndices) {
    const f = samples[idx].features;
    for (let d = 0; d < inputDim; d++) {
      featureMean[d] += f[d] ?? 0;
    }
  }
  for (let d = 0; d < inputDim; d++) {
    featureMean[d] /= Math.max(1, trainIndices.length);
  }
  for (const idx of trainIndices) {
    const f = samples[idx].features;
    for (let d = 0; d < inputDim; d++) {
      const diff = (f[d] ?? 0) - featureMean[d];
      featureStd[d] += diff * diff;
    }
  }
  for (let d = 0; d < inputDim; d++) {
    featureStd[d] = Math.sqrt(featureStd[d] / Math.max(1, trainIndices.length)) || 1;
  }

  const encodeFeatures = (raw: number[]): Float64Array => {
    const vec = new Float64Array(inputDim);
    for (let d = 0; d < inputDim; d++) {
      vec[d] = ((raw[d] ?? 0) - featureMean[d]) / featureStd[d];
    }
    return vec;
  };

  const xTrain = trainIndices.map((idx) => encodeFeatures(samples[idx].features));
  const yTrain = trainIndices.map((idx) => classToIdx.get(samples[idx].className)!);
  const xTest = testIndices.map((idx) => encodeFeatures(samples[idx].features));
  const yTest = testIndices.map((idx) => classToIdx.get(samples[idx].className)!);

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
      const x = xTrain[sIdx];
      const target = yTrain[sIdx];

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
      epochLoss += -Math.log(Math.max(1e-12, probs[target]));

      let pred = 0;
      for (let k = 1; k < numClasses; k++) {
        if (probs[k] > probs[pred]) pred = k;
      }
      if (pred === target) epochCorrect++;

      // Output gradient
      const outDelta = deltas[numLayers - 1];
      for (let k = 0; k < numClasses; k++) {
        outDelta[k] = probs[k] - (k === target ? 1 : 0);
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

function finalizeModel(ctx: TrainingContext): TrainedMlpModel {
  const {
    datasetId,
    spec,
    classes,
    inputDim,
    learningRate,
    batchSize,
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

  const confusionMatrix: number[][] = Array.from({ length: numClasses }, () =>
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
    testSamples: xTest.length,
    epochsTrained: history.length,
    bestEpoch,
    trainAccuracy: Number(finalTrain.accuracy.toFixed(4)),
    testAccuracy: Number(finalTest.accuracy.toFixed(4)),
    finalTrainLoss: Number(finalTrain.loss.toFixed(4)),
    finalTestLoss: Number(finalTest.loss.toFixed(4)),
    macroPrecision,
    macroRecall,
    macroF1,
    weightedF1,
    durationMs: Date.now() - startTime,
    history,
    perClassMetrics,
    confusionMatrix,
    architecture,
    featureMean,
    featureStd,
    layers: bestLayers,
  };
}

export function trainMlpClassifier(
  datasetId: DatasetId,
  samples: MlpSample[],
  options: TrainingOptions = {}
): TrainedMlpModel {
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
    onEpoch?: (metric: EpochMetric, totalEpochs: number) => void;
    shouldStop?: () => boolean;
  } = {}
): Promise<{ model: TrainedMlpModel; stoppedEarly: boolean }> {
  const ctx = initTrainingContext(datasetId, samples, options);
  let stoppedEarly = false;

  for (let epoch = 1; epoch <= ctx.epochs; epoch++) {
    if (callbacks.shouldStop?.()) {
      stoppedEarly = true;
      break;
    }
    const metric = runSingleEpoch(ctx, epoch);
    callbacks.onEpoch?.(metric, ctx.epochs);
    await new Promise<void>((resolve) => setImmediate(resolve));
  }

  return { model: finalizeModel(ctx), stoppedEarly };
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

  return {
    predictedClass: classes[bestIdx],
    confidence: Number(probs[bestIdx].toFixed(6)),
    probabilities: [...probabilities].sort((a, b) => b.probability - a.probability),
    mfcc,
  };
}
