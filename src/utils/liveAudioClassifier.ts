import type { SerializedModelArtifact } from '../types';

const TARGET_SAMPLE_RATE = 22050;
const N_FFT = 2048;
const HOP_LENGTH = 512;
const N_MELS = 128;
const N_MFCC = 40;
const NUM_FREQ_BINS = N_FFT / 2 + 1;

// Precompute Hann window matching server/audio.ts
const HANN_WINDOW = new Float64Array(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  HANN_WINDOW[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / N_FFT));
}

// Precompute Mel filterbank [N_MELS][N_FFT/2 + 1] matching server/audio.ts
const MEL_FILTERBANK: Float64Array[] = (() => {
  const hzToMel = (hz: number) => 2595 * Math.log10(1 + hz / 700);
  const melToHz = (mel: number) => 700 * (Math.pow(10, mel / 2595) - 1);

  const melMin = hzToMel(0);
  const melMax = hzToMel(TARGET_SAMPLE_RATE / 2);
  const melPoints = new Float64Array(N_MELS + 2);
  for (let i = 0; i < N_MELS + 2; i++) {
    melPoints[i] = melMin + ((melMax - melMin) * i) / (N_MELS + 1);
  }
  const hzPoints = Array.from(melPoints, melToHz);
  const fftFreqs = new Float64Array(NUM_FREQ_BINS);
  for (let k = 0; k < NUM_FREQ_BINS; k++) {
    fftFreqs[k] = (k * TARGET_SAMPLE_RATE) / N_FFT;
  }

  const bank: Float64Array[] = [];
  for (let m = 0; m < N_MELS; m++) {
    const weights = new Float64Array(NUM_FREQ_BINS);
    const fLow = hzPoints[m];
    const fCenter = hzPoints[m + 1];
    const fHigh = hzPoints[m + 2];
    const enorm = 2.0 / Math.max(1e-9, fHigh - fLow);

    for (let k = 0; k < NUM_FREQ_BINS; k++) {
      const f = fftFreqs[k];
      if (f >= fLow && f <= fCenter && fCenter > fLow) {
        weights[k] = ((f - fLow) / (fCenter - fLow)) * enorm;
      } else if (f > fCenter && f <= fHigh && fHigh > fCenter) {
        weights[k] = ((fHigh - f) / (fHigh - fCenter)) * enorm;
      }
    }
    bank.push(weights);
  }
  return bank;
})();

// Precompute orthonormal Type-II DCT basis [N_MFCC][N_MELS]
const DCT_BASIS: Float64Array[] = (() => {
  const basis: Float64Array[] = [];
  const scale0 = Math.sqrt(1 / N_MELS);
  const scaleK = Math.sqrt(2 / N_MELS);
  for (let k = 0; k < N_MFCC; k++) {
    const row = new Float64Array(N_MELS);
    const scale = k === 0 ? scale0 : scaleK;
    for (let n = 0; n < N_MELS; n++) {
      row[n] = scale * Math.cos((Math.PI * k * (2 * n + 1)) / (2 * N_MELS));
    }
    basis.push(row);
  }
  return basis;
})();

const BIT_REV = new Uint16Array(N_FFT);
const LOG2_N = Math.log2(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  let rev = 0;
  let x = i;
  for (let b = 0; b < LOG2_N; b++) {
    rev = (rev << 1) | (x & 1);
    x >>= 1;
  }
  BIT_REV[i] = rev;
}

const COS_TABLE = new Float64Array(N_FFT / 2);
const SIN_TABLE = new Float64Array(N_FFT / 2);
for (let i = 0; i < N_FFT / 2; i++) {
  const angle = (-2 * Math.PI * i) / N_FFT;
  COS_TABLE[i] = Math.cos(angle);
  SIN_TABLE[i] = Math.sin(angle);
}

// Reusable scratch buffers for zero-allocation real-time inference
const scratchFrame = new Float64Array(N_FFT);
const scratchRe = new Float64Array(N_FFT);
const scratchIm = new Float64Array(N_FFT);
const scratchPower = new Float64Array(NUM_FREQ_BINS);
const scratchLogMel = new Float64Array(N_MELS);

function fftPowerSpectrum(): void {
  for (let i = 0; i < N_FFT; i++) {
    scratchRe[i] = scratchFrame[BIT_REV[i]];
    scratchIm[i] = 0;
  }
  for (let size = 2; size <= N_FFT; size <<= 1) {
    const halfSize = size >> 1;
    const tableStep = N_FFT / size;
    for (let i = 0; i < N_FFT; i += size) {
      for (let j = 0; j < halfSize; j++) {
        const k = j * tableStep;
        const cos = COS_TABLE[k];
        const sin = SIN_TABLE[k];
        const idx1 = i + j;
        const idx2 = idx1 + halfSize;
        const tRe = scratchRe[idx2] * cos - scratchIm[idx2] * sin;
        const tIm = scratchRe[idx2] * sin + scratchIm[idx2] * cos;
        scratchRe[idx2] = scratchRe[idx1] - tRe;
        scratchIm[idx2] = scratchIm[idx1] - tIm;
        scratchRe[idx1] += tRe;
        scratchIm[idx1] += tIm;
      }
    }
  }
  for (let k = 0; k < NUM_FREQ_BINS; k++) {
    scratchPower[k] = scratchRe[k] * scratchRe[k] + scratchIm[k] * scratchIm[k];
  }
}

export function resampleTo22k(samples: Float32Array, srcRate: number): Float32Array {
  if (srcRate === TARGET_SAMPLE_RATE || samples.length === 0) {
    return samples;
  }
  const ratio = srcRate / TARGET_SAMPLE_RATE;
  const outLength = Math.max(1, Math.floor(samples.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    const s0 = samples[idx] ?? 0;
    const s1 = samples[Math.min(idx + 1, samples.length - 1)] ?? s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

export function extractLiveMfcc40(samples22k: Float32Array): {
  mfcc: number[];
  rms: number;
} {
  let energySum = 0;
  for (let i = 0; i < samples22k.length; i++) {
    energySum += samples22k[i] * samples22k[i];
  }
  const rms = samples22k.length > 0 ? Math.sqrt(energySum / samples22k.length) : 0;

  const signal =
    samples22k.length >= N_FFT
      ? samples22k
      : (() => {
          const buf = new Float32Array(N_FFT);
          buf.set(samples22k);
          return buf;
        })();

  const numFrames = Math.max(1, Math.floor((signal.length - N_FFT) / HOP_LENGTH) + 1);
  const allLogMel: Float64Array[] = new Array(numFrames);
  let maxDb = -Infinity;

  for (let f = 0; f < numFrames; f++) {
    const start = f * HOP_LENGTH;
    for (let i = 0; i < N_FFT; i++) {
      scratchFrame[i] = (signal[start + i] ?? 0) * HANN_WINDOW[i];
    }
    fftPowerSpectrum();
    const frameLogMel = new Float64Array(N_MELS);
    for (let m = 0; m < N_MELS; m++) {
      const filter = MEL_FILTERBANK[m];
      let energy = 0;
      for (let k = 0; k < NUM_FREQ_BINS; k++) {
        energy += scratchPower[k] * filter[k];
      }
      const db = 10 * Math.log10(Math.max(1e-10, energy));
      frameLogMel[m] = db;
      if (db > maxDb) maxDb = db;
    }
    allLogMel[f] = frameLogMel;
  }

  const minDb = maxDb - 80;
  const mfccAccum = new Float64Array(N_MFCC);
  for (let f = 0; f < numFrames; f++) {
    const row = allLogMel[f];
    for (let m = 0; m < N_MELS; m++) {
      scratchLogMel[m] = row[m] < minDb ? minDb : row[m];
    }
    for (let c = 0; c < N_MFCC; c++) {
      const basis = DCT_BASIS[c];
      let sum = 0;
      for (let m = 0; m < N_MELS; m++) {
        sum += scratchLogMel[m] * basis[m];
      }
      mfccAccum[c] += sum;
    }
  }

  const mfcc = new Array<number>(N_MFCC);
  for (let c = 0; c < N_MFCC; c++) {
    mfcc[c] = mfccAccum[c] / numFrames;
  }
  return { mfcc, rms };
}

export interface LivePredictionSnapshot {
  predictedClass: string;
  confidence: number;
  runnerUpClass: string | null;
  runnerUpProbability: number;
  margin: number;
  rms: number;
  probabilities: Array<{ className: string; probability: number }>;
  timestamp: number;
}

export function runClientMlpInference(
  artifact: SerializedModelArtifact,
  mfcc: number[],
  rms: number
): LivePredictionSnapshot {
  const { inputDim, featureMean, featureStd, layers, classes } = artifact;
  let prev = new Float64Array(inputDim);
  for (let d = 0; d < inputDim; d++) {
    prev[d] = ((mfcc[d] ?? 0) - featureMean[d]) / (featureStd[d] || 1);
  }

  for (let l = 0; l < layers.length; l++) {
    const layer = layers[l];
    const out = new Float64Array(layer.outDim);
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

  let maxLogit = -Infinity;
  for (let k = 0; k < prev.length; k++) {
    if (prev[k] > maxLogit) maxLogit = prev[k];
  }
  let sumExp = 0;
  const probs = new Float64Array(prev.length);
  for (let k = 0; k < prev.length; k++) {
    const e = Math.exp(prev[k] - maxLogit);
    probs[k] = e;
    sumExp += e;
  }
  const probabilities = classes
    .map((className, idx) => ({
      className,
      probability: Number((probs[idx] / Math.max(1e-12, sumExp)).toFixed(4)),
    }))
    .sort((a, b) => b.probability - a.probability);

  const top1 = probabilities[0];
  const top2 = probabilities[1] ?? null;

  return {
    predictedClass: top1?.className ?? classes[0] ?? 'unknown',
    confidence: top1?.probability ?? 0,
    runnerUpClass: top2?.className ?? null,
    runnerUpProbability: top2?.probability ?? 0,
    margin: Number(((top1?.probability ?? 0) - (top2?.probability ?? 0)).toFixed(4)),
    rms,
    probabilities,
    timestamp: Date.now(),
  };
}
