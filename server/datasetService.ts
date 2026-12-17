import fs from 'node:fs';
import path from 'node:path';
import {
  decodeAndExtractWav,
  type DecodedAudio,
  type MfccHeatmapData,
  type SpectrogramData,
  type WavProperties,
} from './audio.ts';
import {
  MODEL_ARCHITECTURES,
  predictWithMlp,
  trainMlpClassifier,
  trainMlpClassifierAsync,
  type DatasetId,
  type EpochMetric,
  type MlpSample,
  type ModelArchitectureId,
  type PredictionResult,
  type TrainedMlpModel,
} from './mlp.ts';
import {
  analyzeDatasetQuality,
  generateDiagnosticReport,
  type DatasetQualityReport,
  type DiagnosticReport,
  type SerializedModelSummary,
} from './analytics.ts';

export type { DatasetId, SerializedModelSummary };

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
  durationSeconds: number | null;
  rmsEnergy: number | null;
  isDuplicate: boolean;
  isOutlier: boolean;
  outlierReason: string | null;
}

export interface InspectedSample {
  fileName: string;
  relativePath: string;
  properties: WavProperties;
  waveformPreview: number[];
  waveformEnvelope: number[];
  mfcc: number[];
  mfccHeatmap: MfccHeatmapData;
  spectrogram: SpectrogramData;
}

export interface ExperimentRecord {
  id: string;
  name: string;
  createdAt: string;
  datasetId: DatasetId;
  stoppedEarly: boolean;
  model: SerializedModelSummary;
}

export interface PredictionHistoryEntry {
  id: string;
  timestamp: string;
  datasetId: DatasetId;
  fileName: string;
  relativePath: string;
  source: 'dataset' | 'upload' | 'microphone';
  predictedClass: string;
  confidence: number;
  probabilities: Array<{ className: string; probability: number }>;
  durationSeconds: number;
}

export interface ActivityEvent {
  id: string;
  timestamp: string;
  type: 'training' | 'prediction' | 'dataset' | 'experiment';
  datasetId: DatasetId;
  title: string;
  detail: string;
}

export interface TrainingJobStatus {
  jobId: string;
  datasetId: DatasetId;
  architectureId: ModelArchitectureId;
  status: 'running' | 'completed' | 'stopped' | 'failed';
  currentEpoch: number;
  totalEpochs: number;
  latestMetric: EpochMetric | null;
  history: EpochMetric[];
  startedAt: string;
  finishedAt: string | null;
  model: SerializedModelSummary | null;
  experiment: ExperimentRecord | null;
  error: string | null;
}

const ROOT_DIR = process.cwd();
const DATASET_DIR = path.join(ROOT_DIR, 'dataset');
const AUDIO_DIR = path.join(DATASET_DIR, 'audio');

const audioCache = new Map<string, DecodedAudio>();
const modelCache = new Map<DatasetId, TrainedMlpModel>();
const qualityCache = new Map<DatasetId, DatasetQualityReport>();
const experimentsStore: ExperimentRecord[] = [];
const predictionHistory: PredictionHistoryEntry[] = [];
const activityFeed: ActivityEvent[] = [];

interface InternalJob extends TrainingJobStatus {
  cancelRequested: boolean;
}
const trainingJobs = new Map<string, InternalJob>();

let idCounter = 1;
function nextId(prefix: string): string {
  return `${prefix}-${Date.now()}-${idCounter++}`;
}

function recordActivity(
  type: ActivityEvent['type'],
  datasetId: DatasetId,
  title: string,
  detail: string
): void {
  activityFeed.unshift({
    id: nextId('act'),
    timestamp: new Date().toISOString(),
    type,
    datasetId,
    title,
    detail,
  });
  if (activityFeed.length > 60) {
    activityFeed.length = 60;
  }
}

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

interface RawCsvRow {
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

function readRawCsvRows(datasetId: DatasetId): RawCsvRow[] {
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

function computeVectorNorm(vec: number[]): number {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    sum += vec[i] * vec[i];
  }
  return Math.sqrt(sum);
}

export function getDatasetQuality(datasetId: DatasetId): DatasetQualityReport {
  const cached = qualityCache.get(datasetId);
  if (cached) return cached;

  const rawRows = readRawCsvRows(datasetId);
  const enriched = rawRows.map((row) => {
    if (!row.exists) {
      return { ...row };
    }
    try {
      const decoded = getOrDecodeAudio(row.relativePath);
      return {
        ...row,
        durationSeconds: decoded.properties.durationSeconds,
        rmsEnergy: decoded.properties.rmsEnergy,
        mfccNorm: computeVectorNorm(decoded.mfcc),
      };
    } catch {
      return { ...row };
    }
  });

  const report = analyzeDatasetQuality(datasetId, enriched);
  qualityCache.set(datasetId, report);
  return report;
}

export function loadCsvRows(datasetId: DatasetId): CsvRow[] {
  const rawRows = readRawCsvRows(datasetId);
  const quality = getDatasetQuality(datasetId);

  const duplicateRowSet = new Set<number>();
  for (const grp of quality.duplicateGroups) {
    for (const rIdx of grp.rowIndices) {
      duplicateRowSet.add(rIdx);
    }
  }
  const outlierByRow = new Map<number, string>();
  for (const out of quality.outliers) {
    outlierByRow.set(out.rowIndex, out.reason);
  }

  return rawRows.map((row) => {
    let durationSeconds: number | null = null;
    let rmsEnergy: number | null = null;
    if (row.exists) {
      try {
        const decoded = getOrDecodeAudio(row.relativePath);
        durationSeconds = Number(decoded.properties.durationSeconds.toFixed(3));
        rmsEnergy = Number(decoded.properties.rmsEnergy.toFixed(4));
      } catch {
        // Unreadable WAV
      }
    }
    return {
      ...row,
      durationSeconds,
      rmsEnergy,
      isDuplicate: duplicateRowSet.has(row.rowIndex),
      isOutlier: outlierByRow.has(row.rowIndex),
      outlierReason: outlierByRow.get(row.rowIndex) ?? null,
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
  const rows = readRawCsvRows(datasetId);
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
      // Skip unreadable files
    }
  }
  return samples;
}

export function serializeModel(model: TrainedMlpModel): SerializedModelSummary {
  return {
    datasetId: model.datasetId,
    architectureId: model.architectureId,
    architectureName: model.architectureName,
    classes: model.classes,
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
    history: model.history,
    perClassMetrics: model.perClassMetrics,
    confusionMatrix: model.confusionMatrix,
    architecture: model.architecture,
  };
}

function saveExperimentInternal(
  summary: SerializedModelSummary,
  stoppedEarly: boolean,
  customName?: string
): ExperimentRecord {
  const record: ExperimentRecord = {
    id: nextId('exp'),
    name:
      customName?.trim() ||
      `${summary.datasetId === 'datasetM2' ? 'Touch Gestures' : 'App Categories'} · ${summary.architectureName} (${summary.epochsTrained} ep)`,
    createdAt: new Date().toISOString(),
    datasetId: summary.datasetId,
    stoppedEarly,
    model: summary,
  };
  experimentsStore.unshift(record);
  if (experimentsStore.length > 40) {
    experimentsStore.length = 40;
  }
  return record;
}

function getDefaultTrainingOptions(datasetId: DatasetId) {
  return {
    epochs: datasetId === 'datasetM2' ? 60 : 75,
    batchSize: 32,
    learningRate: 0.0025,
    architectureId: 'basic_mlp' as ModelArchitectureId,
  };
}

export function getOrTrainModel(datasetId: DatasetId): TrainedMlpModel {
  const existing = modelCache.get(datasetId);
  if (existing) return existing;

  const samples = buildMlpSamples(datasetId);
  const trained = trainMlpClassifier(datasetId, samples, getDefaultTrainingOptions(datasetId));
  modelCache.set(datasetId, trained);

  const summary = serializeModel(trained);
  saveExperimentInternal(
    summary,
    false,
    `${datasetId === 'datasetM2' ? 'Touch Gestures' : 'App Categories'} · Baseline MLP`
  );
  recordActivity(
    'training',
    datasetId,
    'Baseline MLP initialized',
    `Trained ${summary.architectureName} (${summary.epochsTrained} epochs, ${(summary.testAccuracy * 100).toFixed(1)}% test accuracy)`
  );
  return trained;
}

export function retrainModel(
  datasetId: DatasetId,
  options: {
    epochs?: number;
    batchSize?: number;
    learningRate?: number;
    architectureId?: ModelArchitectureId;
    experimentName?: string;
  }
): { model: SerializedModelSummary; experiment: ExperimentRecord } {
  const samples = buildMlpSamples(datasetId);
  const trained = trainMlpClassifier(datasetId, samples, options);
  modelCache.set(datasetId, trained);
  const summary = serializeModel(trained);
  const experiment = saveExperimentInternal(summary, false, options.experimentName);
  recordActivity(
    'training',
    datasetId,
    `Trained ${summary.architectureName}`,
    `${summary.epochsTrained} epochs · Test Acc ${(summary.testAccuracy * 100).toFixed(1)}% · Macro F1 ${(summary.macroF1 * 100).toFixed(1)}%`
  );
  return { model: summary, experiment };
}

export function resetModelToBaseline(datasetId: DatasetId): {
  model: SerializedModelSummary;
  experiment: ExperimentRecord;
} {
  const defaults = getDefaultTrainingOptions(datasetId);
  const samples = buildMlpSamples(datasetId);
  const trained = trainMlpClassifier(datasetId, samples, defaults);
  modelCache.set(datasetId, trained);
  const summary = serializeModel(trained);
  const experiment = saveExperimentInternal(
    summary,
    false,
    `${datasetId === 'datasetM2' ? 'Touch Gestures' : 'App Categories'} · Reset Baseline MLP`
  );
  recordActivity(
    'training',
    datasetId,
    'Model reset to default Sequential MLP',
    `Restored ${defaults.epochs} epochs, lr=${defaults.learningRate}, batch=${defaults.batchSize}`
  );
  return { model: summary, experiment };
}

export function startAsyncTraining(
  datasetId: DatasetId,
  options: {
    epochs?: number;
    batchSize?: number;
    learningRate?: number;
    architectureId?: ModelArchitectureId;
    experimentName?: string;
  }
): TrainingJobStatus {
  const archId: ModelArchitectureId =
    options.architectureId && options.architectureId in MODEL_ARCHITECTURES
      ? options.architectureId
      : 'basic_mlp';
  const totalEpochs = Math.max(5, Math.min(350, options.epochs ?? 120));
  const jobId = nextId('job');

  const job: InternalJob = {
    jobId,
    datasetId,
    architectureId: archId,
    status: 'running',
    currentEpoch: 0,
    totalEpochs,
    latestMetric: null,
    history: [],
    startedAt: new Date().toISOString(),
    finishedAt: null,
    model: null,
    experiment: null,
    error: null,
    cancelRequested: false,
  };
  trainingJobs.set(jobId, job);

  recordActivity(
    'training',
    datasetId,
    `Training started (${MODEL_ARCHITECTURES[archId].name})`,
    `${totalEpochs} target epochs · batch ${options.batchSize ?? 32} · lr ${options.learningRate ?? 0.0025}`
  );

  // Start async loop outside request cycle
  setImmediate(async () => {
    try {
      const samples = buildMlpSamples(datasetId);
      const { model: trained, stoppedEarly } = await trainMlpClassifierAsync(
        datasetId,
        samples,
        { ...options, epochs: totalEpochs, architectureId: archId },
        {
          onEpoch: (metric) => {
            job.currentEpoch = metric.epoch;
            job.latestMetric = metric;
            job.history.push(metric);
          },
          shouldStop: () => job.cancelRequested,
        }
      );

      if (trained.epochsTrained > 0) {
        modelCache.set(datasetId, trained);
        const summary = serializeModel(trained);
        const exp = saveExperimentInternal(summary, stoppedEarly, options.experimentName);
        job.model = summary;
        job.experiment = exp;
        job.status = stoppedEarly ? 'stopped' : 'completed';
        job.finishedAt = new Date().toISOString();
        recordActivity(
          'training',
          datasetId,
          stoppedEarly ? 'Training stopped early (best checkpoint kept)' : 'Training completed',
          `${summary.epochsTrained}/${totalEpochs} epochs · Test Acc ${(summary.testAccuracy * 100).toFixed(1)}%`
        );
      } else {
        job.status = 'stopped';
        job.finishedAt = new Date().toISOString();
      }
    } catch (err) {
      job.status = 'failed';
      job.error = err instanceof Error ? err.message : 'Training failed';
      job.finishedAt = new Date().toISOString();
    }
  });

  return serializeJob(job);
}

function serializeJob(job: InternalJob): TrainingJobStatus {
  return {
    jobId: job.jobId,
    datasetId: job.datasetId,
    architectureId: job.architectureId,
    status: job.status,
    currentEpoch: job.currentEpoch,
    totalEpochs: job.totalEpochs,
    latestMetric: job.latestMetric,
    history: job.history,
    startedAt: job.startedAt,
    finishedAt: job.finishedAt,
    model: job.model,
    experiment: job.experiment,
    error: job.error,
  };
}

export function getTrainingJobStatus(jobId: string): TrainingJobStatus | null {
  const job = trainingJobs.get(jobId);
  return job ? serializeJob(job) : null;
}

export function stopTrainingJob(jobId: string): TrainingJobStatus | null {
  const job = trainingJobs.get(jobId);
  if (!job) return null;
  job.cancelRequested = true;
  return serializeJob(job);
}

export function listExperiments(datasetId?: DatasetId): ExperimentRecord[] {
  if (!datasetId) return [...experimentsStore];
  return experimentsStore.filter((e) => e.datasetId === datasetId);
}

export function saveCustomExperiment(
  datasetId: DatasetId,
  name: string
): ExperimentRecord {
  const model = getOrTrainModel(datasetId);
  const exp = saveExperimentInternal(serializeModel(model), false, name);
  recordActivity('experiment', datasetId, `Saved experiment snapshot`, exp.name);
  return exp;
}

export function deleteExperiment(id: string): boolean {
  const idx = experimentsStore.findIndex((e) => e.id === id);
  if (idx < 0) return false;
  experimentsStore.splice(idx, 1);
  return true;
}

export function listPredictionHistory(datasetId?: DatasetId): PredictionHistoryEntry[] {
  if (!datasetId) return [...predictionHistory];
  return predictionHistory.filter((p) => p.datasetId === datasetId);
}

export function listActivityFeed(): ActivityEvent[] {
  return [...activityFeed];
}

export function getDatasetOverview(datasetId: DatasetId): {
  datasetId: DatasetId;
  csvName: string;
  totalRows: number;
  validFiles: number;
  missingFiles: number;
  classCounts: Array<{ className: string; count: number }>;
  rows: CsvRow[];
  quality: DatasetQualityReport;
  model: SerializedModelSummary;
  architectures: typeof MODEL_ARCHITECTURES;
} {
  const rows = loadCsvRows(datasetId);
  const quality = getDatasetQuality(datasetId);
  const model = getOrTrainModel(datasetId);

  return {
    datasetId,
    csvName: datasetId === 'datasetM2' ? 'datasetM2.csv' : 'dataset.csv',
    totalRows: quality.totalRows,
    validFiles: quality.validFiles,
    missingFiles: quality.missingFiles.length,
    classCounts: quality.classCounts.map((c) => ({ className: c.className, count: c.count })),
    rows,
    quality,
    model: serializeModel(model),
    architectures: MODEL_ARCHITECTURES,
  };
}

function buildInspectedSample(
  fileName: string,
  relativePath: string,
  decoded: DecodedAudio
): InspectedSample {
  return {
    fileName,
    relativePath,
    properties: decoded.properties,
    waveformPreview: decoded.waveformPreview,
    waveformEnvelope: decoded.waveformEnvelope,
    mfcc: decoded.mfcc,
    mfccHeatmap: decoded.mfccHeatmap,
    spectrogram: decoded.spectrogram,
  };
}

export function inspectAudio(relativePath: string): InspectedSample {
  const decoded = getOrDecodeAudio(relativePath);
  return buildInspectedSample(path.basename(relativePath), relativePath, decoded);
}

function pushPredictionHistory(
  datasetId: DatasetId,
  sample: InspectedSample,
  prediction: PredictionResult,
  source: 'dataset' | 'upload' | 'microphone'
): PredictionHistoryEntry {
  const entry: PredictionHistoryEntry = {
    id: nextId('pred'),
    timestamp: new Date().toISOString(),
    datasetId,
    fileName: sample.fileName,
    relativePath: sample.relativePath,
    source,
    predictedClass: prediction.predictedClass,
    confidence: prediction.confidence,
    probabilities: prediction.probabilities,
    durationSeconds: sample.properties.durationSeconds,
  };
  predictionHistory.unshift(entry);
  if (predictionHistory.length > 80) {
    predictionHistory.length = 80;
  }
  recordActivity(
    'prediction',
    datasetId,
    `Classified ${sample.fileName} as ${prediction.predictedClass}`,
    `Confidence ${(prediction.confidence * 100).toFixed(1)}% via ${source}`
  );
  return entry;
}

export function predictFromDatasetFile(
  datasetId: DatasetId,
  relativePath: string
): {
  sample: InspectedSample;
  prediction: PredictionResult;
  historyEntry: PredictionHistoryEntry;
} {
  const model = getOrTrainModel(datasetId);
  const decoded = getOrDecodeAudio(relativePath);
  const prediction = predictWithMlp(model, decoded.mfcc);
  const sample = buildInspectedSample(path.basename(relativePath), relativePath, decoded);
  const historyEntry = pushPredictionHistory(datasetId, sample, prediction, 'dataset');
  return { sample, prediction, historyEntry };
}

export function predictFromWavBuffer(
  datasetId: DatasetId,
  fileName: string,
  buffer: Buffer,
  source: 'upload' | 'microphone' = 'upload'
): {
  sample: InspectedSample;
  prediction: PredictionResult;
  historyEntry: PredictionHistoryEntry;
} {
  const model = getOrTrainModel(datasetId);
  const decoded = decodeAndExtractWav(buffer);
  const prediction = predictWithMlp(model, decoded.mfcc);
  const sample = buildInspectedSample(fileName, source, decoded);
  const historyEntry = pushPredictionHistory(datasetId, sample, prediction, source);
  return { sample, prediction, historyEntry };
}

export function exportFilteredDataset(
  datasetId: DatasetId,
  filters: {
    format: 'csv' | 'json';
    className?: string;
    fold?: string;
    search?: string;
    onlyMissing?: boolean;
    onlyOutliers?: boolean;
    onlyDuplicates?: boolean;
  }
): { contentType: string; fileName: string; body: string } {
  let rows = loadCsvRows(datasetId);
  if (filters.className && filters.className !== 'all') {
    rows = rows.filter((r) => r.className === filters.className);
  }
  if (filters.fold && filters.fold !== 'all') {
    const foldNum = Number.parseInt(filters.fold, 10);
    if (!Number.isNaN(foldNum)) {
      rows = rows.filter((r) => r.fold === foldNum);
    }
  }
  if (filters.search?.trim()) {
    const q = filters.search.trim().toLowerCase();
    rows = rows.filter(
      (r) =>
        r.sliceFileName.toLowerCase().includes(q) ||
        r.className.toLowerCase().includes(q) ||
        r.fsId.toLowerCase().includes(q)
    );
  }
  if (filters.onlyMissing) rows = rows.filter((r) => !r.exists);
  if (filters.onlyOutliers) rows = rows.filter((r) => r.isOutlier);
  if (filters.onlyDuplicates) rows = rows.filter((r) => r.isDuplicate);

  recordActivity(
    'dataset',
    datasetId,
    `Exported ${rows.length} dataset rows (${filters.format.toUpperCase()})`,
    `Filter: class=${filters.className || 'all'}, fold=${filters.fold || 'all'}`
  );

  if (filters.format === 'json') {
    return {
      contentType: 'application/json; charset=utf-8',
      fileName: `${datasetId}_filtered.json`,
      body: JSON.stringify({ datasetId, count: rows.length, rows }, null, 2),
    };
  }

  const header = 'rowIndex,sliceFileName,fsId,salience,fold,classId,className,exists,durationSeconds,rmsEnergy,isDuplicate,isOutlier';
  const csvRows = rows.map((r) =>
    [
      r.rowIndex,
      r.sliceFileName,
      r.fsId,
      r.salience,
      r.fold,
      r.classId,
      r.className,
      r.exists,
      r.durationSeconds ?? '',
      r.rmsEnergy ?? '',
      r.isDuplicate,
      r.isOutlier,
    ].join(',')
  );

  return {
    contentType: 'text/csv; charset=utf-8',
    fileName: `${datasetId}_filtered.csv`,
    body: [header, ...csvRows].join('\n'),
  };
}

export function buildDiagnosticAnalysis(params: {
  datasetId: DatasetId;
  experimentId?: string;
  latestSample?: { fileName: string; properties: WavProperties } | null;
  latestPrediction?: PredictionResult | null;
}): DiagnosticReport {
  const quality = getDatasetQuality(params.datasetId);
  let modelSummary: SerializedModelSummary;

  if (params.experimentId) {
    const exp = experimentsStore.find((e) => e.id === params.experimentId);
    modelSummary = exp ? exp.model : serializeModel(getOrTrainModel(params.datasetId));
  } else {
    modelSummary = serializeModel(getOrTrainModel(params.datasetId));
  }

  return generateDiagnosticReport({
    datasetId: params.datasetId,
    quality,
    model: modelSummary,
    latestSample: params.latestSample,
    latestPrediction: params.latestPrediction,
  });
}
