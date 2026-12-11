import fs from 'node:fs';
import path from 'node:path';
import { decodeAndExtractWav, type DecodedAudio, type WavProperties } from './audio.ts';
import {
  predictWithMlp,
  trainMlpClassifier,
  type MlpSample,
  type PredictionResult,
  type TrainedMlpModel,
} from './mlp.ts';

export type DatasetId = 'datasetM2' | 'dataset';

export interface CsvRow {
  rowIndex: number;
  sliceFileName: string;
  fsId: string;
  salience: string;
  fold: number;
  classId: string;
  className: string;
  relativePath: string;
  exists: boolean;
}

export interface InspectedSample {
  fileName: string;
  relativePath: string;
  properties: WavProperties;
  waveformPreview: number[];
  mfcc: number[];
}

export interface SerializedModelSummary {
  datasetId: DatasetId;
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
  history: TrainedMlpModel['history'];
  perClassMetrics: TrainedMlpModel['perClassMetrics'];
  confusionMatrix: number[][];
  architecture: TrainedMlpModel['architecture'];
}

const ROOT_DIR = process.cwd();
const DATASET_DIR = path.join(ROOT_DIR, 'dataset');
const AUDIO_DIR = path.join(DATASET_DIR, 'audio');

const audioCache = new Map<string, DecodedAudio>();
const modelCache = new Map<DatasetId, TrainedMlpModel>();

export function resolveSafeAudioPath(relativePath: string): string {
  const cleaned = relativePath.replace(/^\/+/, '');
  const resolved = path.resolve(AUDIO_DIR, cleaned);
  if (!resolved.startsWith(AUDIO_DIR + path.sep) && resolved !== AUDIO_DIR) {
    throw new Error('Invalid audio path');
  }
  return resolved;
}

function getOrDecodeAudio(relativePath: string): DecodedAudio {
  const fullPath = resolveSafeAudioPath(relativePath);
  const cached = audioCache.get(fullPath);
  if (cached) return cached;

  if (!fs.existsSync(fullPath)) {
    throw new Error(`Audio file not found: ${relativePath}`);
  }
  const buffer = fs.readFileSync(fullPath);
  const decoded = decodeAndExtractWav(buffer);
  audioCache.set(fullPath, decoded);
  return decoded;
}

export function loadCsvRows(datasetId: DatasetId): CsvRow[] {
  const csvFile = datasetId === 'datasetM2' ? 'datasetM2.csv' : 'dataset.csv';
  const csvPath = path.join(DATASET_DIR, csvFile);
  const content = fs.readFileSync(csvPath, 'utf-8').trim();
  const lines = content.split(/\r?\n/).slice(1);

  return lines
    .filter((line) => line.trim().length > 0)
    .map((line, index) => {
      const [sliceFileName, fsId, salience, foldStr, classId, className] = line
        .split(',')
        .map((s) => s.trim());
      const fold = Number.parseInt(foldStr, 10);
      const relativePath = `fold${fold}/${sliceFileName}`;
      const fullPath = path.join(AUDIO_DIR, relativePath);
      return {
        rowIndex: index + 1,
        sliceFileName,
        fsId,
        salience,
        fold,
        classId,
        className,
        relativePath,
        exists: fs.existsSync(fullPath),
      };
    });
}

export function listStandaloneTestFiles(): Array<{
  fileName: string;
  relativePath: string;
  sizeBytes: number;
}> {
  const entries = fs.readdirSync(AUDIO_DIR, { withFileTypes: true });
  return entries
    .filter((e) => e.isFile() && e.name.toLowerCase().endsWith('.wav'))
    .map((e) => {
      const stats = fs.statSync(path.join(AUDIO_DIR, e.name));
      return {
        fileName: e.name,
        relativePath: e.name,
        sizeBytes: stats.size,
      };
    })
    .sort((a, b) => a.fileName.localeCompare(b.fileName));
}

function buildMlpSamples(datasetId: DatasetId): MlpSample[] {
  const rows = loadCsvRows(datasetId);
  const samples: MlpSample[] = [];
  for (const row of rows) {
    if (!row.exists) continue;
    try {
      const decoded = getOrDecodeAudio(row.relativePath);
      samples.push({
        id: `${datasetId}-${row.rowIndex}`,
        fileName: row.sliceFileName,
        fold: row.fold,
        className: row.className,
        features: decoded.mfcc,
      });
    } catch {
      // Skip unreadable files just as notebook extract_features returns None
    }
  }
  return samples;
}

export function serializeModel(model: TrainedMlpModel): SerializedModelSummary {
  return {
    datasetId: model.datasetId,
    classes: model.classes,
    inputDim: model.inputDim,
    hiddenDim: model.hiddenDim,
    totalParams: model.totalParams,
    trainSamples: model.trainSamples,
    testSamples: model.testSamples,
    epochsTrained: model.epochsTrained,
    bestEpoch: model.bestEpoch,
    trainAccuracy: model.trainAccuracy,
    testAccuracy: model.testAccuracy,
    durationMs: model.durationMs,
    history: model.history,
    perClassMetrics: model.perClassMetrics,
    confusionMatrix: model.confusionMatrix,
    architecture: model.architecture,
  };
}

export function getOrTrainModel(datasetId: DatasetId): TrainedMlpModel {
  const existing = modelCache.get(datasetId);
  if (existing) return existing;

  const samples = buildMlpSamples(datasetId);
  const trained = trainMlpClassifier(datasetId, samples, {
    epochs: datasetId === 'datasetM2' ? 60 : 75,
    batchSize: 32,
    learningRate: 0.0025,
  });
  modelCache.set(datasetId, trained);
  return trained;
}

export function retrainModel(
  datasetId: DatasetId,
  options: { epochs?: number; batchSize?: number; learningRate?: number }
): SerializedModelSummary {
  const samples = buildMlpSamples(datasetId);
  const trained = trainMlpClassifier(datasetId, samples, options);
  modelCache.set(datasetId, trained);
  return serializeModel(trained);
}

export function getDatasetOverview(datasetId: DatasetId): {
  datasetId: DatasetId;
  csvName: string;
  totalRows: number;
  validFiles: number;
  missingFiles: number;
  classCounts: Array<{ className: string; count: number }>;
  rows: CsvRow[];
  model: SerializedModelSummary;
} {
  const rows = loadCsvRows(datasetId);
  const validFiles = rows.filter((r) => r.exists).length;
  const countsMap = new Map<string, number>();
  for (const r of rows) {
    if (!r.exists) continue;
    countsMap.set(r.className, (countsMap.get(r.className) ?? 0) + 1);
  }
  const classCounts = Array.from(countsMap.entries())
    .map(([className, count]) => ({ className, count }))
    .sort((a, b) => a.className.localeCompare(b.className));

  const model = getOrTrainModel(datasetId);

  return {
    datasetId,
    csvName: datasetId === 'datasetM2' ? 'datasetM2.csv' : 'dataset.csv',
    totalRows: rows.length,
    validFiles,
    missingFiles: rows.length - validFiles,
    classCounts,
    rows,
    model: serializeModel(model),
  };
}

export function inspectAudio(relativePath: string): InspectedSample {
  const decoded = getOrDecodeAudio(relativePath);
  return {
    fileName: path.basename(relativePath),
    relativePath,
    properties: decoded.properties,
    waveformPreview: decoded.waveformPreview,
    mfcc: decoded.mfcc,
  };
}

export function predictFromDatasetFile(
  datasetId: DatasetId,
  relativePath: string
): {
  sample: InspectedSample;
  prediction: PredictionResult;
} {
  const model = getOrTrainModel(datasetId);
  const decoded = getOrDecodeAudio(relativePath);
  const prediction = predictWithMlp(model, decoded.mfcc);
  return {
    sample: {
      fileName: path.basename(relativePath),
      relativePath,
      properties: decoded.properties,
      waveformPreview: decoded.waveformPreview,
      mfcc: decoded.mfcc,
    },
    prediction,
  };
}

export function predictFromWavBuffer(
  datasetId: DatasetId,
  fileName: string,
  buffer: Buffer
): {
  sample: InspectedSample;
  prediction: PredictionResult;
} {
  const model = getOrTrainModel(datasetId);
  const decoded = decodeAndExtractWav(buffer);
  const prediction = predictWithMlp(model, decoded.mfcc);
  return {
    sample: {
      fileName,
      relativePath: 'uploaded',
      properties: decoded.properties,
      waveformPreview: decoded.waveformPreview,
      mfcc: decoded.mfcc,
    },
    prediction,
  };
}
