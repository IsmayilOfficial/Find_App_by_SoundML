export interface WavProperties {
  numChannels: number;
  sampleRate: number;
  bitDepth: number;
  audioFormat: number;
  durationSeconds: number;
  sampleCount: number;
  originalMin: number;
  originalMax: number;
  normalizedMin: number;
  normalizedMax: number;
  rmsEnergy: number;
  zeroCrossingRate: number;
}

export interface SpectrogramData {
  frames: number;
  bins: number;
  minDb: number;
  maxDb: number;
  /** Row-major [frame][melBin] normalized/clamped dB values */
  values: number[][];
}

export interface MfccHeatmapData {
  frames: number;
  coefficients: number;
  minVal: number;
  maxVal: number;
  /** Row-major [frame][coeffIndex] values */
  values: number[][];
}

export interface DecodedAudio {
  properties: WavProperties;
  mono22k: Float32Array;
  waveformPreview: number[];
  waveformEnvelope: number[];
  mfcc: number[];
  mfccHeatmap: MfccHeatmapData;
  spectrogram: SpectrogramData;
}

export const MAX_WAV_BYTES = 25 * 1024 * 1024;
const TARGET_SAMPLE_RATE = 22050;
const N_FFT = 2048;
const HOP_LENGTH = 512;
const N_MELS = 128;
const N_MFCC = 40;
const MAX_VIS_FRAMES = 64;
const SPECTROGRAM_BINS = 48;

// Precompute Hann window of size N_FFT
const HANN_WINDOW = new Float64Array(N_FFT);
for (let i = 0; i < N_FFT; i++) {
  HANN_WINDOW[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / N_FFT));
}

// Precompute Mel filterbank matrix [N_MELS][N_FFT/2 + 1] for TARGET_SAMPLE_RATE
const NUM_FREQ_BINS = N_FFT / 2 + 1;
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

// Precompute bit-reversal table and twiddle factors for N_FFT = 2048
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

function fftPowerSpectrum(frame: Float64Array, re: Float64Array, im: Float64Array, power: Float64Array): void {
  for (let i = 0; i < N_FFT; i++) {
    const j = BIT_REV[i];
    re[i] = frame[j];
    im[i] = 0;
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
        const tRe = re[idx2] * cos - im[idx2] * sin;
        const tIm = re[idx2] * sin + im[idx2] * cos;
        re[idx2] = re[idx1] - tRe;
        im[idx2] = im[idx1] - tIm;
        re[idx1] += tRe;
        im[idx1] += tIm;
      }
    }
  }

  for (let k = 0; k < NUM_FREQ_BINS; k++) {
    power[k] = re[k] * re[k] + im[k] * im[k];
  }
}

export function parseWavHeadersAndMono(buffer: Buffer): {
  properties: WavProperties;
  mono: Float32Array;
} {
  if (!Buffer.isBuffer(buffer) || buffer.length === 0) {
    throw new Error('Empty audio payload');
  }
  if (buffer.length > MAX_WAV_BYTES) {
    throw new Error(`WAV file exceeds ${MAX_WAV_BYTES / (1024 * 1024)} MB maximum upload limit`);
  }
  if (buffer.length < 44) {
    throw new Error('WAV file too small or invalid header');
  }
  const riff = buffer.toString('ascii', 0, 4);
  const wave = buffer.toString('ascii', 8, 12);
  if (riff !== 'RIFF' || wave !== 'WAVE') {
    throw new Error('Invalid RIFF/WAVE signature — only PCM/Float WAV files are supported');
  }

  let offset = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let sampleRate = 44100;
  let bitDepth = 16;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buffer.length) {
    const chunkId = buffer.toString('ascii', offset, offset + 4);
    const chunkSize = buffer.readUInt32LE(offset + 4);
    const chunkDataStart = offset + 8;

    if (chunkId === 'fmt ') {
      if (chunkSize >= 16 && chunkDataStart + 16 <= buffer.length) {
        audioFormat = buffer.readUInt16LE(chunkDataStart);
        numChannels = buffer.readUInt16LE(chunkDataStart + 2);
        sampleRate = buffer.readUInt32LE(chunkDataStart + 4);
        bitDepth = buffer.readUInt16LE(chunkDataStart + 14);
      }
    } else if (chunkId === 'data') {
      dataOffset = chunkDataStart;
      dataSize = Math.min(chunkSize, buffer.length - chunkDataStart);
      break;
    }

    offset = chunkDataStart + chunkSize + (chunkSize % 2);
  }

  if (dataOffset < 0 || dataSize <= 0) {
    throw new Error('No PCM audio data chunk found in WAV file');
  }
  if (numChannels <= 0 || numChannels > 16 || sampleRate <= 0 || sampleRate > 384000) {
    throw new Error('Unsupported WAV channel count or sample rate');
  }

  const bytesPerSample = Math.max(1, Math.floor(bitDepth / 8));
  const blockAlign = bytesPerSample * numChannels;
  const frameCount = Math.floor(dataSize / blockAlign);
  if (frameCount === 0) {
    throw new Error('WAV file contains zero audio frames');
  }
  const mono = new Float32Array(frameCount);

  let originalMin = Infinity;
  let originalMax = -Infinity;
  let normalizedMin = Infinity;
  let normalizedMax = -Infinity;
  let energySum = 0;
  let zeroCrossings = 0;
  let prevSample = 0;

  for (let i = 0; i < frameCount; i++) {
    let channelSum = 0;
    const frameBase = dataOffset + i * blockAlign;

    for (let ch = 0; ch < numChannels; ch++) {
      const sampleOffset = frameBase + ch * bytesPerSample;
      let raw = 0;
      let norm = 0;

      if (audioFormat === 3 && bitDepth === 32) {
        raw = buffer.readFloatLE(sampleOffset);
        norm = Math.max(-1, Math.min(1, raw));
      } else if (bitDepth === 8) {
        raw = buffer.readUInt8(sampleOffset);
        norm = (raw - 128) / 128;
      } else if (bitDepth === 16) {
        raw = buffer.readInt16LE(sampleOffset);
        norm = raw / 32768;
      } else if (bitDepth === 24) {
        const b0 = buffer[sampleOffset];
        const b1 = buffer[sampleOffset + 1];
        const b2 = buffer[sampleOffset + 2];
        let val = b0 | (b1 << 8) | (b2 << 16);
        if (val & 0x800000) val |= ~0xffffff;
        raw = val;
        norm = raw / 8388608;
      } else if (bitDepth === 32) {
        raw = buffer.readInt32LE(sampleOffset);
        norm = raw / 2147483648;
      } else {
        raw = buffer.readInt16LE(sampleOffset);
        norm = raw / 32768;
      }

      if (raw < originalMin) originalMin = raw;
      if (raw > originalMax) originalMax = raw;
      channelSum += norm;
    }

    const monoVal = channelSum / numChannels;
    mono[i] = monoVal;
    energySum += monoVal * monoVal;
    if (i > 0 && ((prevSample >= 0 && monoVal < 0) || (prevSample < 0 && monoVal >= 0))) {
      zeroCrossings++;
    }
    prevSample = monoVal;
    if (monoVal < normalizedMin) normalizedMin = monoVal;
    if (monoVal > normalizedMax) normalizedMax = monoVal;
  }

  const rmsEnergy = Math.sqrt(energySum / frameCount);
  const zeroCrossingRate = frameCount > 1 ? zeroCrossings / (frameCount - 1) : 0;

  return {
    properties: {
      numChannels,
      sampleRate,
      bitDepth,
      audioFormat,
      durationSeconds: sampleRate > 0 ? frameCount / sampleRate : 0,
      sampleCount: frameCount,
      originalMin: Number.isFinite(originalMin) ? originalMin : 0,
      originalMax: Number.isFinite(originalMax) ? originalMax : 0,
      normalizedMin: Number.isFinite(normalizedMin) ? Number(normalizedMin.toFixed(6)) : 0,
      normalizedMax: Number.isFinite(normalizedMax) ? Number(normalizedMax.toFixed(6)) : 0,
      rmsEnergy: Number(rmsEnergy.toFixed(6)),
      zeroCrossingRate: Number(zeroCrossingRate.toFixed(6)),
    },
    mono,
  };
}

export function resampleLinear(samples: Float32Array, srcRate: number, dstRate = TARGET_SAMPLE_RATE): Float32Array {
  if (srcRate === dstRate || samples.length === 0) {
    return samples;
  }
  const ratio = srcRate / dstRate;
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

export function computeWaveformPreview(samples: Float32Array, points = 160): number[] {
  if (samples.length === 0) return [];
  const step = Math.max(1, Math.floor(samples.length / points));
  const preview: number[] = [];
  for (let i = 0; i < samples.length && preview.length < points; i += step) {
    let peak = 0;
    const end = Math.min(samples.length, i + step);
    for (let j = i; j < end; j++) {
      const v = samples[j];
      if (Math.abs(v) > Math.abs(peak)) peak = v;
    }
    preview.push(Number(peak.toFixed(4)));
  }
  return preview;
}

function downsampleFrames<T>(rows: T[], maxFrames: number): T[] {
  if (rows.length <= maxFrames) return rows;
  const out: T[] = [];
  for (let i = 0; i < maxFrames; i++) {
    const idx = Math.min(rows.length - 1, Math.floor((i * rows.length) / maxFrames));
    out.push(rows[idx]);
  }
  return out;
}

export function extractAudioSpectraAndMfcc(samples22k: Float32Array): {
  mfcc: number[];
  mfccHeatmap: MfccHeatmapData;
  spectrogram: SpectrogramData;
} {
  const paddedLength = Math.max(N_FFT, samples22k.length);
  const signal =
    samples22k.length >= N_FFT
      ? samples22k
      : (() => {
          const buf = new Float32Array(paddedLength);
          buf.set(samples22k);
          return buf;
        })();

  const numFrames = Math.max(1, Math.floor((signal.length - N_FFT) / HOP_LENGTH) + 1);
  const frame = new Float64Array(N_FFT);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const power = new Float64Array(NUM_FREQ_BINS);
  const logMel = new Float64Array(N_MELS);
  const mfccAccum = new Float64Array(N_MFCC);

  const allLogMel: Float64Array[] = [];
  let maxDb = -Infinity;

  for (let f = 0; f < numFrames; f++) {
    const start = f * HOP_LENGTH;
    for (let i = 0; i < N_FFT; i++) {
      frame[i] = (signal[start + i] ?? 0) * HANN_WINDOW[i];
    }

    fftPowerSpectrum(frame, re, im, power);

    const frameLogMel = new Float64Array(N_MELS);
    for (let m = 0; m < N_MELS; m++) {
      const filter = MEL_FILTERBANK[m];
      let energy = 0;
      for (let k = 0; k < NUM_FREQ_BINS; k++) {
        energy += power[k] * filter[k];
      }
      const db = 10 * Math.log10(Math.max(1e-10, energy));
      frameLogMel[m] = db;
      if (db > maxDb) maxDb = db;
    }
    allLogMel.push(frameLogMel);
  }

  const minDb = maxDb - 80;
  const allFrameMfcc: number[][] = [];
  const allFrameSpec: number[][] = [];
  let mfccMin = Infinity;
  let mfccMax = -Infinity;

  // Group 128 Mel bins into SPECTROGRAM_BINS for compact high-res visual rendering
  const binGroupSize = N_MELS / SPECTROGRAM_BINS;

  for (let f = 0; f < allLogMel.length; f++) {
    const row = allLogMel[f];
    for (let m = 0; m < N_MELS; m++) {
      logMel[m] = row[m] < minDb ? minDb : row[m];
    }

    const frameMfcc = new Array<number>(N_MFCC);
    for (let c = 0; c < N_MFCC; c++) {
      const basis = DCT_BASIS[c];
      let sum = 0;
      for (let m = 0; m < N_MELS; m++) {
        sum += logMel[m] * basis[m];
      }
      mfccAccum[c] += sum;
      const rounded = Number(sum.toFixed(3));
      frameMfcc[c] = rounded;
      if (rounded < mfccMin) mfccMin = rounded;
      if (rounded > mfccMax) mfccMax = rounded;
    }
    allFrameMfcc.push(frameMfcc);

    const specRow = new Array<number>(SPECTROGRAM_BINS);
    for (let b = 0; b < SPECTROGRAM_BINS; b++) {
      const startBin = Math.floor(b * binGroupSize);
      const endBin = Math.min(N_MELS, Math.floor((b + 1) * binGroupSize));
      let dbSum = 0;
      for (let m = startBin; m < endBin; m++) {
        dbSum += logMel[m];
      }
      specRow[b] = Number((dbSum / Math.max(1, endBin - startBin)).toFixed(2));
    }
    allFrameSpec.push(specRow);
  }

  const meanMfcc: number[] = new Array(N_MFCC);
  for (let c = 0; c < N_MFCC; c++) {
    meanMfcc[c] = Number((mfccAccum[c] / allLogMel.length).toFixed(6));
  }

  const visMfcc = downsampleFrames(allFrameMfcc, MAX_VIS_FRAMES);
  const visSpec = downsampleFrames(allFrameSpec, MAX_VIS_FRAMES);

  return {
    mfcc: meanMfcc,
    mfccHeatmap: {
      frames: visMfcc.length,
      coefficients: N_MFCC,
      minVal: Number.isFinite(mfccMin) ? mfccMin : -50,
      maxVal: Number.isFinite(mfccMax) ? mfccMax : 50,
      values: visMfcc,
    },
    spectrogram: {
      frames: visSpec.length,
      bins: SPECTROGRAM_BINS,
      minDb: Number(minDb.toFixed(2)),
      maxDb: Number(maxDb.toFixed(2)),
      values: visSpec,
    },
  };
}

export function extractMfcc40(samples22k: Float32Array): number[] {
  return extractAudioSpectraAndMfcc(samples22k).mfcc;
}

export function decodeAndExtractWav(buffer: Buffer): DecodedAudio {
  const { properties, mono } = parseWavHeadersAndMono(buffer);
  const mono22k = resampleLinear(mono, properties.sampleRate, TARGET_SAMPLE_RATE);
  const waveformPreview = computeWaveformPreview(mono22k, 160);
  const waveformEnvelope = computeWaveformPreview(mono22k, 720);
  const { mfcc, mfccHeatmap, spectrogram } = extractAudioSpectraAndMfcc(mono22k);
  return {
    properties,
    mono22k,
    waveformPreview,
    waveformEnvelope,
    mfcc,
    mfccHeatmap,
    spectrogram,
  };
}
