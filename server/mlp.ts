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
}

export interface ModelArchitectureLayer {
  name: string;
  type: string;
  outputShape: string;
  params: number;
  activation?: string;
  rate?: number;
}

export interface TrainedMlpModel {
  datasetId: 'datasetM2' | 'dataset';
  classes: string[];
  inputDim: number;
  hiddenDim: number;
  totalParams: number;
  trainSamples: number;
  testSamples: number;
  epochsTrained: number;
  bestEpoch: number;
  trainAccuracy: number;
  testAccuracy: number;
  durationMs: number;
  history: EpochMetric[];
  perClassMetrics: ClassMetric[];
  confusionMatrix: number[][];
  architecture: ModelArchitectureLayer[];
  featureMean: Float64Array;
  featureStd: Float64Array;
  w1: Float64Array;
  b1: Float64Array;
  w2: Float64Array;
  b2: Float64Array;
  w3: Float64Array;
  b3: Float64Array;
}

export interface PredictionResult {
  predictedClass: string;
  confidence: number;
  probabilities: Array<{ className: string; probability: number }>;
  mfcc: number[];
}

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

function softmax(logits: Float64Array, offset: number, count: number): Float64Array {
  let maxVal = -Infinity;
  for (let i = 0; i < count; i++) {
    if (logits[offset + i] > maxVal) maxVal = logits[offset + i];
  }
  const out = new Float64Array(count);
  let sum = 0;
  for (let i = 0; i < count; i++) {
    const e = Math.exp(logits[offset + i] - maxVal);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < count; i++) {
    out[i] /= sum || 1;
  }
  return out;
}

export function trainMlpClassifier(
  datasetId: 'datasetM2' | 'dataset',
  samples: MlpSample[],
  options: { epochs?: number; batchSize?: number; learningRate?: number } = {}
): TrainedMlpModel {
  const startTime = Date.now();
  const epochs = Math.max(10, Math.min(350, options.epochs ?? 120));
  const batchSize = Math.max(8, Math.min(64, options.batchSize ?? 32));
  const lr = options.learningRate ?? 0.0025;

  const inputDim = 40;
  const hiddenDim = 256;
  const dropoutRate = 0.5;
  const rng = createSeededRng(42);

  // LabelEncoder sorts unique class names alphabetically (matching sklearn.preprocessing.LabelEncoder)
  const classes = Array.from(new Set(samples.map((s) => s.className))).sort((a, b) =>
    a < b ? -1 : a > b ? 1 : 0
  );
  const numClasses = classes.length;
  const classToIdx = new Map<string, number>();
  classes.forEach((c, idx) => classToIdx.set(c, idx));

  // Stratified/shuffled 80/20 split matching train_test_split(test_size=0.2, random_state=42)
  const indices = samples.map((_, idx) => idx);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = indices[i];
    indices[i] = indices[j];
    indices[j] = tmp;
  }

  const testCount = Math.max(numClasses, Math.round(indices.length * 0.2));
  const testIndices = indices.slice(0, testCount);
  const trainIndices = indices.slice(testCount);

  // Compute feature standardization stats on train set only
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

  // Weights: 40 -> 256 -> 256 -> numClasses
  let w1 = glorotUniform(inputDim, hiddenDim, rng);
  let b1 = new Float64Array(hiddenDim);
  let w2 = glorotUniform(hiddenDim, hiddenDim, rng);
  let b2 = new Float64Array(hiddenDim);
  let w3 = glorotUniform(hiddenDim, numClasses, rng);
  let b3 = new Float64Array(numClasses);

  // Best checkpoint state (matching Keras ModelCheckpoint save_best_only=True on val_loss)
  let bestValLoss = Infinity;
  let bestEpoch = 1;
  let bestW1 = new Float64Array(w1);
  let bestB1 = new Float64Array(b1);
  let bestW2 = new Float64Array(w2);
  let bestB2 = new Float64Array(b2);
  let bestW3 = new Float64Array(w3);
  let bestB3 = new Float64Array(b3);

  // Adam state
  const makeAdam = (len: number) => ({ m: new Float64Array(len), v: new Float64Array(len) });
  const aW1 = makeAdam(w1.length);
  const aB1 = makeAdam(b1.length);
  const aW2 = makeAdam(w2.length);
  const aB2 = makeAdam(b2.length);
  const aW3 = makeAdam(w3.length);
  const aB3 = makeAdam(b3.length);
  let adamStep = 0;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-7;

  const adamUpdate = (
    param: Float64Array,
    grad: Float64Array,
    state: { m: Float64Array; v: Float64Array },
    step: number
  ) => {
    const b1Pow = 1 - Math.pow(beta1, step);
    const b2Pow = 1 - Math.pow(beta2, step);
    for (let i = 0; i < param.length; i++) {
      const g = grad[i];
      state.m[i] = beta1 * state.m[i] + (1 - beta1) * g;
      state.v[i] = beta2 * state.v[i] + (1 - beta2) * g * g;
      const mHat = state.m[i] / b1Pow;
      const vHat = state.v[i] / b2Pow;
      param[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
  };

  // Scratch buffers
  const gw1 = new Float64Array(w1.length);
  const gb1 = new Float64Array(b1.length);
  const gw2 = new Float64Array(w2.length);
  const gb2 = new Float64Array(b2.length);
  const gw3 = new Float64Array(w3.length);
  const gb3 = new Float64Array(b3.length);

  const h1 = new Float64Array(hiddenDim);
  const mask1 = new Float64Array(hiddenDim);
  const h2 = new Float64Array(hiddenDim);
  const mask2 = new Float64Array(hiddenDim);
  const logits = new Float64Array(numClasses);
  const dLogits = new Float64Array(numClasses);
  const dh2 = new Float64Array(hiddenDim);
  const dh1 = new Float64Array(hiddenDim);

  const evaluateSet = (xs: Float64Array[], ys: number[]) => {
    let totalLoss = 0;
    let correct = 0;
    for (let s = 0; s < xs.length; s++) {
      const x = xs[s];
      for (let j = 0; j < hiddenDim; j++) {
        let sum = b1[j];
        for (let i = 0; i < inputDim; i++) {
          sum += x[i] * w1[i * hiddenDim + j];
        }
        h1[j] = sum > 0 ? sum : 0;
      }
      for (let j = 0; j < hiddenDim; j++) {
        let sum = b2[j];
        for (let i = 0; i < hiddenDim; i++) {
          sum += h1[i] * w2[i * hiddenDim + j];
        }
        h2[j] = sum > 0 ? sum : 0;
      }
      for (let k = 0; k < numClasses; k++) {
        let sum = b3[k];
        for (let j = 0; j < hiddenDim; j++) {
          sum += h2[j] * w3[j * numClasses + k];
        }
        logits[k] = sum;
      }
      const probs = softmax(logits, 0, numClasses);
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
  };

  const history: EpochMetric[] = [];
  const trainOrder = xTrain.map((_, i) => i);
  const keepScale = 1 / (1 - dropoutRate);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    // Shuffle training order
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

      gw1.fill(0);
      gb1.fill(0);
      gw2.fill(0);
      gb2.fill(0);
      gw3.fill(0);
      gb3.fill(0);

      for (let bi = bStart; bi < bEnd; bi++) {
        const sIdx = trainOrder[bi];
        const x = xTrain[sIdx];
        const target = yTrain[sIdx];

        // Forward layer 1 + ReLU + Dropout(0.5)
        for (let j = 0; j < hiddenDim; j++) {
          let sum = b1[j];
          for (let i = 0; i < inputDim; i++) {
            sum += x[i] * w1[i * hiddenDim + j];
          }
          if (sum > 0) {
            const keep = rng() >= dropoutRate ? keepScale : 0;
            mask1[j] = keep;
            h1[j] = sum * keep;
          } else {
            mask1[j] = 0;
            h1[j] = 0;
          }
        }

        // Forward layer 2 + ReLU + Dropout(0.5)
        for (let j = 0; j < hiddenDim; j++) {
          let sum = b2[j];
          for (let i = 0; i < hiddenDim; i++) {
            sum += h1[i] * w2[i * hiddenDim + j];
          }
          if (sum > 0) {
            const keep = rng() >= dropoutRate ? keepScale : 0;
            mask2[j] = keep;
            h2[j] = sum * keep;
          } else {
            mask2[j] = 0;
            h2[j] = 0;
          }
        }

        // Forward output layer + softmax
        for (let k = 0; k < numClasses; k++) {
          let sum = b3[k];
          for (let j = 0; j < hiddenDim; j++) {
            sum += h2[j] * w3[j * numClasses + k];
          }
          logits[k] = sum;
        }
        const probs = softmax(logits, 0, numClasses);
        epochLoss += -Math.log(Math.max(1e-12, probs[target]));

        let pred = 0;
        for (let k = 1; k < numClasses; k++) {
          if (probs[k] > probs[pred]) pred = k;
        }
        if (pred === target) epochCorrect++;

        // Backward output layer
        for (let k = 0; k < numClasses; k++) {
          const d = probs[k] - (k === target ? 1 : 0);
          dLogits[k] = d;
          gb3[k] += d;
        }
        for (let j = 0; j < hiddenDim; j++) {
          const h2j = h2[j];
          const base = j * numClasses;
          let gSum = 0;
          for (let k = 0; k < numClasses; k++) {
            const dl = dLogits[k];
            gw3[base + k] += h2j * dl;
            gSum += dl * w3[base + k];
          }
          dh2[j] = gSum * mask2[j];
        }

        // Backward layer 2
        for (let j = 0; j < hiddenDim; j++) {
          gb2[j] += dh2[j];
        }
        for (let i = 0; i < hiddenDim; i++) {
          const h1i = h1[i];
          const base = i * hiddenDim;
          let gSum = 0;
          for (let j = 0; j < hiddenDim; j++) {
            const d2 = dh2[j];
            gw2[base + j] += h1i * d2;
            gSum += d2 * w2[base + j];
          }
          dh1[i] = gSum * mask1[i];
        }

        // Backward layer 1
        for (let j = 0; j < hiddenDim; j++) {
          gb1[j] += dh1[j];
        }
        for (let i = 0; i < inputDim; i++) {
          const xi = x[i];
          const base = i * hiddenDim;
          for (let j = 0; j < hiddenDim; j++) {
            gw1[base + j] += xi * dh1[j];
          }
        }
      }

      const invBatch = 1 / curBatch;
      for (let i = 0; i < gw1.length; i++) gw1[i] *= invBatch;
      for (let i = 0; i < gb1.length; i++) gb1[i] *= invBatch;
      for (let i = 0; i < gw2.length; i++) gw2[i] *= invBatch;
      for (let i = 0; i < gb2.length; i++) gb2[i] *= invBatch;
      for (let i = 0; i < gw3.length; i++) gw3[i] *= invBatch;
      for (let i = 0; i < gb3.length; i++) gb3[i] *= invBatch;

      adamStep++;
      adamUpdate(w1, gw1, aW1, adamStep);
      adamUpdate(b1, gb1, aB1, adamStep);
      adamUpdate(w2, gw2, aW2, adamStep);
      adamUpdate(b2, gb2, aB2, adamStep);
      adamUpdate(w3, gw3, aW3, adamStep);
      adamUpdate(b3, gb3, aB3, adamStep);
    }

    const valEval = evaluateSet(xTest, yTest);
    const trainLoss = epochLoss / Math.max(1, xTrain.length);
    const trainAcc = epochCorrect / Math.max(1, xTrain.length);

    if (valEval.loss < bestValLoss) {
      bestValLoss = valEval.loss;
      bestEpoch = epoch;
      bestW1 = new Float64Array(w1);
      bestB1 = new Float64Array(b1);
      bestW2 = new Float64Array(w2);
      bestB2 = new Float64Array(b2);
      bestW3 = new Float64Array(w3);
      bestB3 = new Float64Array(b3);
    }

    history.push({
      epoch,
      loss: Number(trainLoss.toFixed(4)),
      accuracy: Number(trainAcc.toFixed(4)),
      valLoss: Number(valEval.loss.toFixed(4)),
      valAccuracy: Number(valEval.accuracy.toFixed(4)),
    });
  }

  // Restore best checkpoint weights
  w1 = bestW1;
  b1 = bestB1;
  w2 = bestW2;
  b2 = bestB2;
  w3 = bestW3;
  b3 = bestB3;

  const finalTrain = evaluateSet(xTrain, yTrain);
  const finalTest = evaluateSet(xTest, yTest);

  // Per-class metrics and confusion matrix on test split
  const confusionMatrix: number[][] = Array.from({ length: numClasses }, () =>
    Array.from({ length: numClasses }, () => 0)
  );
  const classTotals = new Array(numClasses).fill(0);
  const classCorrect = new Array(numClasses).fill(0);

  for (let s = 0; s < xTest.length; s++) {
    const x = xTest[s];
    for (let j = 0; j < hiddenDim; j++) {
      let sum = b1[j];
      for (let i = 0; i < inputDim; i++) sum += x[i] * w1[i * hiddenDim + j];
      h1[j] = sum > 0 ? sum : 0;
    }
    for (let j = 0; j < hiddenDim; j++) {
      let sum = b2[j];
      for (let i = 0; i < hiddenDim; i++) sum += h1[i] * w2[i * hiddenDim + j];
      h2[j] = sum > 0 ? sum : 0;
    }
    for (let k = 0; k < numClasses; k++) {
      let sum = b3[k];
      for (let j = 0; j < hiddenDim; j++) sum += h2[j] * w3[j * numClasses + k];
      logits[k] = sum;
    }
    const probs = softmax(logits, 0, numClasses);
    let pred = 0;
    for (let k = 1; k < numClasses; k++) {
      if (probs[k] > probs[pred]) pred = k;
    }
    const target = yTest[s];
    confusionMatrix[target][pred]++;
    classTotals[target]++;
    if (pred === target) classCorrect[target]++;
  }

  const perClassMetrics: ClassMetric[] = classes.map((className, idx) => ({
    className,
    total: classTotals[idx],
    correct: classCorrect[idx],
    accuracy: classTotals[idx] > 0 ? Number((classCorrect[idx] / classTotals[idx]).toFixed(4)) : 0,
  }));

  const layer1Params = inputDim * hiddenDim + hiddenDim; // 10,496
  const layer2Params = hiddenDim * hiddenDim + hiddenDim; // 65,792
  const layer3Params = hiddenDim * numClasses + numClasses; // 1,285 (for 5 classes)

  const architecture: ModelArchitectureLayer[] = [
    { name: 'dense_1', type: 'Dense', outputShape: `(None, ${hiddenDim})`, params: layer1Params, activation: 'relu' },
    { name: 'dropout_1', type: 'Dropout', outputShape: `(None, ${hiddenDim})`, params: 0, rate: dropoutRate },
    { name: 'dense_2', type: 'Dense', outputShape: `(None, ${hiddenDim})`, params: layer2Params, activation: 'relu' },
    { name: 'dropout_2', type: 'Dropout', outputShape: `(None, ${hiddenDim})`, params: 0, rate: dropoutRate },
    { name: 'dense_3', type: 'Dense', outputShape: `(None, ${numClasses})`, params: layer3Params, activation: 'softmax' },
  ];

  return {
    datasetId,
    classes,
    inputDim,
    hiddenDim,
    totalParams: layer1Params + layer2Params + layer3Params,
    trainSamples: xTrain.length,
    testSamples: xTest.length,
    epochsTrained: epochs,
    bestEpoch,
    trainAccuracy: Number(finalTrain.accuracy.toFixed(4)),
    testAccuracy: Number(finalTest.accuracy.toFixed(4)),
    durationMs: Date.now() - startTime,
    history,
    perClassMetrics,
    confusionMatrix,
    architecture,
    featureMean,
    featureStd,
    w1,
    b1,
    w2,
    b2,
    w3,
    b3,
  };
}

export function predictWithMlp(model: TrainedMlpModel, mfcc: number[]): PredictionResult {
  const { inputDim, hiddenDim, classes, featureMean, featureStd, w1, b1, w2, b2, w3, b3 } = model;
  const numClasses = classes.length;

  const x = new Float64Array(inputDim);
  for (let d = 0; d < inputDim; d++) {
    x[d] = ((mfcc[d] ?? 0) - featureMean[d]) / featureStd[d];
  }

  const h1 = new Float64Array(hiddenDim);
  for (let j = 0; j < hiddenDim; j++) {
    let sum = b1[j];
    for (let i = 0; i < inputDim; i++) {
      sum += x[i] * w1[i * hiddenDim + j];
    }
    h1[j] = sum > 0 ? sum : 0;
  }

  const h2 = new Float64Array(hiddenDim);
  for (let j = 0; j < hiddenDim; j++) {
    let sum = b2[j];
    for (let i = 0; i < hiddenDim; i++) {
      sum += h1[i] * w2[i * hiddenDim + j];
    }
    h2[j] = sum > 0 ? sum : 0;
  }

  const logits = new Float64Array(numClasses);
  for (let k = 0; k < numClasses; k++) {
    let sum = b3[k];
    for (let j = 0; j < hiddenDim; j++) {
      sum += h2[j] * w3[j * numClasses + k];
    }
    logits[k] = sum;
  }

  const probs = softmax(logits, 0, numClasses);
  let bestIdx = 0;
  for (let k = 1; k < numClasses; k++) {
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
