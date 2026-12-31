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
  hydrateTrainedModelArtifact,
  predictWithMlp,
  serializeTrainedModelArtifact,
  trainMlpClassifier,
  trainMlpClassifierAsync,
  type DatasetId,
  type EpochMetric,
  type MlpSample,
  type ModelArchitectureId,
  type PredictionResult,
  type SplitStrategy,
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
  splitStrategy: SplitStrategy;
  cvFolds: number;
  classWeighted: boolean;
  augmentJitter: boolean;
  currentFold: number;
  totalFolds: number;
  currentStep: number;
  totalSteps: number;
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

export interface BatchPredictionItemInput {
  filePath?: string;
  fileName?: string;
  wavBase64?: string;
  source?: 'dataset' | 'upload';
}

export interface BatchPredictionItemResult {
  fileName: string;
  relativePath: string;
  source: 'dataset' | 'upload';
  ok: boolean;
  error?: string;
  durationSeconds?: number;
  rmsEnergy?: number;
  predictedClass?: string;
  confidence?: number;
  runnerUpClass?: string | null;
  runnerUpProbability?: number | null;
  margin?: number;
  probabilities?: Array<{ className: string; probability: number }>;
  closestCentroidClass?: string | null;
  closestCentroidCosine?: number | null;
}

export interface BatchPredictionResponse {
  datasetId: DatasetId;
  totalItems: number;
  succeeded: number;
  failed: number;
  avgConfidence: number;
  classCounts: Array<{ className: string; count: number }>;
  results: BatchPredictionItemResult[];
}

export interface DatasetCatalogEntry {
  id: DatasetId;
  name: string;
  description: string;
  csvName: string;
  isCustom: boolean;
  totalRows: number;
  classCount: number;
  createdAt: string | null;
}

export interface CustomDatasetImportSample {
  fileName: string;
  className: string;
  fold?: number;
  wavBase64: string;
}

const ROOT_DIR = process.cwd();
const DATASET_DIR = path.join(ROOT_DIR, 'dataset');
const AUDIO_DIR = path.join(DATASET_DIR, 'audio');
const CUSTOM_AUDIO_DIR = path.join(AUDIO_DIR, 'custom');
const STATE_DIR = path.join(ROOT_DIR, 'data');
const MODELS_DIR = path.join(STATE_DIR, 'models');
const STATE_FILE = path.join(STATE_DIR, 'studio_state.json');
const CUSTOM_DATASETS_FILE = path.join(STATE_DIR, 'custom_datasets.json');

interface PersistedStudioState {
  version: number;
  experiments: ExperimentRecord[];
  predictionHistory: PredictionHistoryEntry[];
  activityFeed: ActivityEvent[];
}

const audioCache = new Map<string, DecodedAudio>();
const modelCache = new Map<DatasetId, TrainedMlpModel>();
const qualityCache = new Map<DatasetId, DatasetQualityReport>();
const experimentsStore: ExperimentRecord[] = [];
const predictionHistory: PredictionHistoryEntry[] = [];
const activityFeed: ActivityEvent[] = [];
const customDatasets: DatasetCatalogEntry[] = [];

interface InternalJob extends TrainingJobStatus {
  cancelRequested: boolean;
}
const trainingJobs = new Map<string, InternalJob>();

let idCounter = 1;
function nextId(prefix: string): string {
  return `${prefix}-${Date.now()}-${idCounter++}`;
}

function loadCustomDatasets(): void {
  try {
    if (!fs.existsSync(CUSTOM_DATASETS_FILE)) return;
    const raw = fs.readFileSync(CUSTOM_DATASETS_FILE, 'utf-8');
    const parsed = JSON.parse(raw) as unknown;
    if (Array.isArray(parsed)) {
      for (const entry of parsed) {
        if (
          entry &&
          typeof entry === 'object' &&
          typeof (entry as DatasetCatalogEntry).id === 'string' &&
          typeof (entry as DatasetCatalogEntry).csvName === 'string'
        ) {
          const csvPath = path.join(DATASET_DIR, (entry as DatasetCatalogEntry).csvName);
          if (fs.existsSync(csvPath)) {
            customDatasets.push({ ...(entry as DatasetCatalogEntry), isCustom: true });
          }
        }
      }
    }
  } catch {
    // Gracefully start with built-in datasets only
  }
}

function persistCustomDatasets(): void {
  try {
    fs.mkdirSync(STATE_DIR, { recursive: true });
    const tmpPath = `${CUSTOM_DATASETS_FILE}.${process.pid}.${Date.now()}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(customDatasets, null, 2), 'utf-8');
    fs.renameSync(tmpPath, CUSTOM_DATASETS_FILE);
  } catch {
    // Non-fatal
  }
}

loadCustomDatasets();

export function isCustomDatasetId(datasetId: DatasetId): boolean {
  return customDatasets.some((d) => d.id === datasetId);
}

export function isValidDatasetId(datasetId: string): boolean {
  return datasetId === 'datasetM2' || datasetId === 'dataset' || isCustomDatasetId(datasetId);
}

export function getDatasetLabel(datasetId: DatasetId): string {
  if (datasetId === 'datasetM2') return 'Touch Gestures';
  if (datasetId === 'dataset') return 'App Categories';
  return customDatasets.find((d) => d.id === datasetId)?.name ?? datasetId;
}

function getDatasetCsvName(datasetId: DatasetId): string {
  if (datasetId === 'datasetM2') return 'datasetM2.csv';
  if (datasetId === 'dataset') return 'dataset.csv';
  const entry = customDatasets.find((d) => d.id === datasetId);
  if (!entry) throw new Error(`Unknown dataset: ${datasetId}`);
  return entry.csvName;
}

export function listAvailableDatasets(): DatasetCatalogEntry[] {
  const builtins: DatasetCatalogEntry[] = [
    {
      id: 'datasetM2',
      name: 'Touch Gestures',
      description: 'Original 5-class smartphone touch gesture acoustic corpus (datasetM2.csv)',
      csvName: 'datasetM2.csv',
      isCustom: false,
      totalRows: 207,
      classCount: 5,
      createdAt: null,
    },
    {
      id: 'dataset',
      name: 'App Categories',
      description: 'Original 5-class mobile app interaction acoustic corpus (dataset.csv)',
      csvName: 'dataset.csv',
      isCustom: false,
      totalRows: 127,
      classCount: 5,
      createdAt: null,
    },
  ];
  return [...builtins, ...customDatasets];
}

function loadPersistedState(): void {
  try {
    if (!fs.existsSync(STATE_FILE)) return;
    const raw = fs.readFileSync(STATE_FILE, 'utf-8');
    const parsed = JSON.parse(raw) as Partial<PersistedStudioState>;
    if (Array.isArray(parsed.experiments)) {
      for (const exp of parsed.experiments.slice(0, 40)) {
        if (exp && typeof exp.id === 'string' && exp.model) {
          // Backfill legacy records saved before splitStrategy fields existed
          const m = exp.model as SerializedModelSummary;
          if (!m.splitStrategy) m.splitStrategy = 'random_80_20';
          if (typeof m.totalInputSamples !== 'number') m.totalInputSamples = m.trainSamples + m.testSamples;
          if (typeof m.uniqueSamples !== 'number') m.uniqueSamples = m.totalInputSamples;
          if (typeof m.duplicatesRemoved !== 'number') m.duplicatesRemoved = 0;
          if (typeof m.leakageCount !== 'number') m.leakageCount = 0;
          if (typeof m.classWeighted !== 'boolean') m.classWeighted = false;
          if (typeof m.augmentJitter !== 'boolean') m.augmentJitter = false;
          if (!Array.isArray(m.classWeights)) m.classWeights = [];
          if (m.cvSummary === undefined) m.cvSummary = null;
          experimentsStore.push(exp);
        }
      }
    }
    if (Array.isArray(parsed.predictionHistory)) {
      predictionHistory.push(...parsed.predictionHistory.slice(0, 80));
    }
    if (Array.isArray(parsed.activityFeed)) {
      activityFeed.push(...parsed.activityFeed.slice(0, 60));
    }
  } catch {
    // Gracefully start fresh if state file is missing or unreadable
  }
}

function persistState(): void {
  try {
    fs.mkdirSync(STATE_DIR, { recursive: true });
    const payload: PersistedStudioState = {
      version: 1,
      experiments: experimentsStore,
      predictionHistory,
      activityFeed,
    };
    const tmpPath = `${STATE_FILE}.${process.pid}.${Date.now()}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(payload, null, 2), 'utf-8');
    fs.renameSync(tmpPath, STATE_FILE);
  } catch {
    // Avoid failing interactive requests if disk write encounters a transient issue
  }
}

function getPersistedModelPath(datasetId: DatasetId): string {
  return path.join(MODELS_DIR, `${datasetId}.json`);
}

function loadPersistedModel(datasetId: DatasetId): TrainedMlpModel | null {
  try {
    const filePath = getPersistedModelPath(datasetId);
    if (!fs.existsSync(filePath)) return null;
    const raw = fs.readFileSync(filePath, 'utf-8');
    const parsed = JSON.parse(raw) as unknown;
    return hydrateTrainedModelArtifact(parsed);
  } catch {
    return null;
  }
}

function savePersistedModel(model: TrainedMlpModel): void {
  try {
    fs.mkdirSync(MODELS_DIR, { recursive: true });
    const artifact = serializeTrainedModelArtifact(model);
    const targetPath = getPersistedModelPath(model.datasetId);
    const tmpPath = `${targetPath}.${process.pid}.${Date.now()}.tmp`;
    fs.writeFileSync(tmpPath, JSON.stringify(artifact, null, 2), 'utf-8');
    fs.renameSync(tmpPath, targetPath);
  } catch {
    // Non-fatal if model snapshot write fails
  }
}

loadPersistedState();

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
  persistState();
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
  const csvFile = getDatasetCsvName(datasetId);
  const csvPath = path.join(DATASET_DIR, csvFile);
  const content = fs.readFileSync(csvPath, 'utf-8').trim();
  const lines = content.split(/\r?\n/).slice(1);
  const isCustom = isCustomDatasetId(datasetId);

  return lines
    .filter((line) => line.trim().length > 0)
    .map((line, index) => {
      const [sliceFileName, fsId, salience, foldStr, classId, className] = line
        .split(',')
        .map((s) => s.trim());
      const fold = Number.parseInt(foldStr, 10);
      const relativePath = isCustom
        ? `custom/${datasetId}/fold${fold}/${sliceFileName}`
        : `fold${fold}/${sliceFileName}`;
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

function sanitizeSlug(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 32);
}

function sanitizeClassName(raw: string): string {
  return raw
    .trim()
    .replace(/[,\r\n/\\]+/g, '_')
    .replace(/\s+/g, '_')
    .replace(/[^a-zA-Z0-9_-]/g, '')
    .slice(0, 32);
}

function sanitizeWavFileName(raw: string, fallbackIndex: number): string {
  const base = path
    .basename(raw.trim())
    .replace(/[,\r\n/\\]+/g, '_')
    .replace(/[^a-zA-Z0-9._-]/g, '_');
  const withoutExt = base.replace(/\.[^.]+$/, '') || `sample_${fallbackIndex}`;
  return `${withoutExt.slice(0, 48)}.wav`;
}

export function importCustomDataset(params: {
  name: string;
  description?: string;
  samples: CustomDatasetImportSample[];
}): { dataset: DatasetCatalogEntry; overview: ReturnType<typeof getDatasetOverview> } {
  const trimmedName = params.name.trim();
  if (trimmedName.length < 2) {
    throw new Error('Dataset name must be at least 2 characters long.');
  }
  if (!Array.isArray(params.samples) || params.samples.length < 4) {
    throw new Error('Upload at least 4 valid audio clips to create a dataset.');
  }
  if (params.samples.length > 150) {
    throw new Error('Custom datasets support up to 150 audio clips per import.');
  }

  let slug = sanitizeSlug(trimmedName) || 'dataset';
  let datasetId = `custom_${slug}`;
  if (isValidDatasetId(datasetId)) {
    datasetId = `custom_${slug}_${String(Date.now()).slice(-4)}`;
  }

  // Validate & decode every audio sample before touching disk
  const validated: Array<{
    fileName: string;
    className: string;
    requestedFold?: number;
    buffer: Buffer;
  }> = [];
  const usedNames = new Set<string>();
  const classSet = new Set<string>();

  for (let i = 0; i < params.samples.length; i++) {
    const s = params.samples[i];
    const cleanClass = sanitizeClassName(s.className ?? '');
    if (!cleanClass) {
      throw new Error(`Sample #${i + 1} is missing a valid class label.`);
    }
    const stripped = (s.wavBase64 ?? '').includes(',')
      ? s.wavBase64.split(',')[1]
      : (s.wavBase64 ?? '');
    const buffer = Buffer.from(stripped, 'base64');
    if (buffer.length === 0) {
      throw new Error(`Sample "${s.fileName}" contains empty audio data.`);
    }
    // Strict WAV verification via existing DSP parser
    decodeAndExtractWav(buffer);

    let safeFile = sanitizeWavFileName(s.fileName || `sample_${i + 1}.wav`, i + 1);
    if (usedNames.has(safeFile.toLowerCase())) {
      const stem = safeFile.replace(/\.wav$/i, '');
      safeFile = `${stem}_${i + 1}.wav`;
    }
    usedNames.add(safeFile.toLowerCase());
    classSet.add(cleanClass);

    validated.push({
      fileName: safeFile,
      className: cleanClass,
      requestedFold: typeof s.fold === 'number' && s.fold >= 1 && s.fold <= 5 ? Math.round(s.fold) : undefined,
      buffer,
    });
  }

  if (classSet.size < 2) {
    throw new Error('Assign at least 2 distinct class labels to train a classifier.');
  }

  const classesSorted = Array.from(classSet).sort();
  const classToId = new Map<string, number>();
  classesSorted.forEach((c, idx) => classToId.set(c, idx));

  // Stratified fold assignment for any sample without an explicit fold
  const perClassCounter = new Map<string, number>();
  const csvLines = ['slice_file_name,fsID,salience,fold,classID,class'];
  const datasetAudioRoot = path.join(CUSTOM_AUDIO_DIR, datasetId);
  fs.mkdirSync(datasetAudioRoot, { recursive: true });

  for (let i = 0; i < validated.length; i++) {
    const item = validated[i];
    const seen = perClassCounter.get(item.className) ?? 0;
    perClassCounter.set(item.className, seen + 1);
    const fold = item.requestedFold ?? ((seen % 5) + 1);
    const foldDir = path.join(datasetAudioRoot, `fold${fold}`);
    fs.mkdirSync(foldDir, { recursive: true });
    fs.writeFileSync(path.join(foldDir, item.fileName), item.buffer);

    const fsId = String(900000 + i + 1);
    const classId = classToId.get(item.className) ?? 0;
    csvLines.push(`${item.fileName},${fsId},1,${fold},${classId},${item.className}`);
  }

  const csvName = `${datasetId}.csv`;
  const csvPath = path.join(DATASET_DIR, csvName);
  fs.writeFileSync(csvPath, csvLines.join('\n') + '\n', 'utf-8');

  const entry: DatasetCatalogEntry = {
    id: datasetId,
    name: trimmedName.slice(0, 60),
    description: (params.description ?? '').trim().slice(0, 160) || `Custom audio dataset (${validated.length} clips, ${classesSorted.length} classes)`,
    csvName,
    isCustom: true,
    totalRows: validated.length,
    classCount: classesSorted.length,
    createdAt: new Date().toISOString(),
  };

  customDatasets.push(entry);
  persistCustomDatasets();
  qualityCache.delete(datasetId);
  modelCache.delete(datasetId);

  recordActivity(
    'dataset',
    datasetId,
    `Imported custom dataset "${entry.name}"`,
    `${validated.length} WAV clips · ${classesSorted.length} classes · generated ${csvName}`
  );

  const overview = getDatasetOverview(datasetId);
  return { dataset: entry, overview };
}

export function deleteCustomDataset(datasetId: DatasetId): boolean {
  if (datasetId === 'datasetM2' || datasetId === 'dataset') {
    throw new Error('Built-in datasets cannot be deleted.');
  }
  const idx = customDatasets.findIndex((d) => d.id === datasetId);
  if (idx < 0) return false;

  const entry = customDatasets[idx];
  customDatasets.splice(idx, 1);
  persistCustomDatasets();

  qualityCache.delete(datasetId);
  modelCache.delete(datasetId);

  // Clean up generated CSV, audio directory, and persisted model file safely
  try {
    const csvPath = path.join(DATASET_DIR, entry.csvName);
    if (fs.existsSync(csvPath)) fs.unlinkSync(csvPath);
  } catch {
    // Ignore cleanup errors
  }
  try {
    const audioDir = path.resolve(CUSTOM_AUDIO_DIR, datasetId);
    if (audioDir.startsWith(CUSTOM_AUDIO_DIR + path.sep) && fs.existsSync(audioDir)) {
      fs.rmSync(audioDir, { recursive: true, force: true });
    }
  } catch {
    // Ignore cleanup errors
  }
  try {
    const modelFile = getPersistedModelPath(datasetId);
    if (fs.existsSync(modelFile)) fs.unlinkSync(modelFile);
  } catch {
    // Ignore cleanup errors
  }

  // Clear cached audio buffers belonging to the deleted dataset
  const prefix = path.resolve(CUSTOM_AUDIO_DIR, datasetId) + path.sep;
  for (const key of audioCache.keys()) {
    if (key.startsWith(prefix)) {
      audioCache.delete(key);
    }
  }

  recordActivity('dataset', 'datasetM2', `Deleted custom dataset "${entry.name}"`, `Removed ${entry.csvName} and audio files`);
  return true;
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
    splitStrategy: model.splitStrategy,
    totalInputSamples: model.totalInputSamples,
    uniqueSamples: model.uniqueSamples,
    duplicatesRemoved: model.duplicatesRemoved,
    leakageCount: model.leakageCount,
    classWeighted: model.classWeighted,
    augmentJitter: model.augmentJitter,
    classWeights: model.classWeights,
    cvSummary: model.cvSummary,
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
  const splitTag =
    summary.splitStrategy === 'kfold_cv' && summary.cvSummary
      ? `${summary.cvSummary.k}-fold CV`
      : summary.splitStrategy === 'random_80_20'
        ? 'random 80/20'
        : 'dedup 80/20';
  const record: ExperimentRecord = {
    id: nextId('exp'),
    name:
      customName?.trim() ||
      `${getDatasetLabel(summary.datasetId)} · ${summary.architectureName} (${splitTag})`,
    createdAt: new Date().toISOString(),
    datasetId: summary.datasetId,
    stoppedEarly,
    model: summary,
  };
  experimentsStore.unshift(record);
  if (experimentsStore.length > 40) {
    experimentsStore.length = 40;
  }
  persistState();
  return record;
}

function getDefaultTrainingOptions(datasetId: DatasetId) {
  return {
    epochs: datasetId === 'datasetM2' ? 60 : 75,
    batchSize: 32,
    learningRate: 0.0025,
    architectureId: 'basic_mlp' as ModelArchitectureId,
    splitStrategy: 'deduplicated_80_20' as SplitStrategy,
    cvFolds: 5,
    classWeighted: true,
    augmentJitter: true,
  };
}

export function getOrTrainModel(datasetId: DatasetId): TrainedMlpModel {
  const existing = modelCache.get(datasetId);
  if (existing) return existing;

  const persisted = loadPersistedModel(datasetId);
  if (persisted) {
    modelCache.set(datasetId, persisted);
    return persisted;
  }

  const samples = buildMlpSamples(datasetId);
  const trained = trainMlpClassifier(datasetId, samples, getDefaultTrainingOptions(datasetId));
  modelCache.set(datasetId, trained);
  savePersistedModel(trained);

  const summary = serializeModel(trained);
  const hasSavedBaseline = experimentsStore.some((e) => e.datasetId === datasetId);
  if (!hasSavedBaseline) {
    saveExperimentInternal(
      summary,
      false,
      `${getDatasetLabel(datasetId)} · Baseline MLP (dedup 80/20)`
    );
    recordActivity(
      'training',
      datasetId,
      'Baseline MLP initialized (deduplicated 80/20)',
      `Trained ${summary.architectureName} on ${summary.uniqueSamples} unique samples (${(summary.testAccuracy * 100).toFixed(1)}% test accuracy, 0 leakage)`
    );
  }
  return trained;
}

export function retrainModel(
  datasetId: DatasetId,
  options: {
    epochs?: number;
    batchSize?: number;
    learningRate?: number;
    architectureId?: ModelArchitectureId;
    splitStrategy?: SplitStrategy;
    cvFolds?: number;
    classWeighted?: boolean;
    augmentJitter?: boolean;
    experimentName?: string;
  }
): { model: SerializedModelSummary; experiment: ExperimentRecord } {
  const samples = buildMlpSamples(datasetId);
  const trained = trainMlpClassifier(datasetId, samples, options);
  modelCache.set(datasetId, trained);
  savePersistedModel(trained);
  const summary = serializeModel(trained);
  const experiment = saveExperimentInternal(summary, false, options.experimentName);
  const splitLabel =
    summary.splitStrategy === 'kfold_cv' && summary.cvSummary
      ? `${summary.cvSummary.k}-fold CV ${(summary.cvSummary.meanValAccuracy * 100).toFixed(1)}% ± ${(summary.cvSummary.stdValAccuracy * 100).toFixed(1)}%`
      : `Test Acc ${(summary.testAccuracy * 100).toFixed(1)}% (${summary.leakageCount} leaked)`;
  recordActivity(
    'training',
    datasetId,
    `Trained ${summary.architectureName}`,
    `${summary.epochsTrained} epochs · ${splitLabel} · Macro F1 ${(summary.macroF1 * 100).toFixed(1)}%`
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
  savePersistedModel(trained);
  const summary = serializeModel(trained);
  const experiment = saveExperimentInternal(
    summary,
    false,
    `${getDatasetLabel(datasetId)} · Reset Baseline MLP`
  );
  recordActivity(
    'training',
    datasetId,
    'Model reset to default Sequential MLP',
    `Restored deduplicated 80/20 · ${defaults.epochs} epochs, lr=${defaults.learningRate}, batch=${defaults.batchSize}`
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
    splitStrategy?: SplitStrategy;
    cvFolds?: number;
    classWeighted?: boolean;
    augmentJitter?: boolean;
    experimentName?: string;
  }
): TrainingJobStatus {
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
  const classWeighted = typeof options.classWeighted === 'boolean' ? options.classWeighted : true;
  const augmentJitter = typeof options.augmentJitter === 'boolean' ? options.augmentJitter : true;
  const totalFolds = splitStrategy === 'kfold_cv' ? cvFolds : 1;
  const totalEpochs = Math.max(5, Math.min(350, options.epochs ?? 120));
  const totalSteps = totalFolds * totalEpochs;
  const jobId = nextId('job');

  const job: InternalJob = {
    jobId,
    datasetId,
    architectureId: archId,
    splitStrategy,
    cvFolds,
    classWeighted,
    augmentJitter,
    currentFold: 1,
    totalFolds,
    currentStep: 0,
    totalSteps,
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

  const strategyDesc =
    splitStrategy === 'kfold_cv'
      ? `${cvFolds}-fold stratified CV`
      : splitStrategy === 'random_80_20'
        ? 'random 80/20 (legacy)'
        : 'deduplicated 80/20';

  recordActivity(
    'training',
    datasetId,
    `Training started (${MODEL_ARCHITECTURES[archId].name})`,
    `${strategyDesc} · ${totalEpochs} epochs · batch ${options.batchSize ?? 32} · lr ${options.learningRate ?? 0.0025} · ${classWeighted ? 'weighted' : 'uniform'}${augmentJitter ? ' + jitter' : ''}`
  );

  // Start async loop outside request cycle
  setImmediate(async () => {
    try {
      const samples = buildMlpSamples(datasetId);
      const { model: trained, stoppedEarly } = await trainMlpClassifierAsync(
        datasetId,
        samples,
        {
          ...options,
          epochs: totalEpochs,
          architectureId: archId,
          splitStrategy,
          cvFolds,
          classWeighted,
          augmentJitter,
        },
        {
          onEpoch: (metric, _totalEpochs, meta) => {
            if (meta) {
              if (meta.fold !== job.currentFold) {
                job.history = [];
              }
              job.currentFold = meta.fold;
              job.totalFolds = meta.totalFolds;
              job.currentStep = meta.currentStep;
              job.totalSteps = meta.totalSteps;
            } else {
              job.currentStep = metric.epoch;
            }
            job.currentEpoch = metric.epoch;
            job.latestMetric = metric;
            job.history.push(metric);
          },
          shouldStop: () => job.cancelRequested,
        }
      );

      if (trained.epochsTrained > 0) {
        modelCache.set(datasetId, trained);
        savePersistedModel(trained);
        const summary = serializeModel(trained);
        const exp = saveExperimentInternal(summary, stoppedEarly, options.experimentName);
        job.model = summary;
        job.experiment = exp;
        job.history = summary.history;
        job.status = stoppedEarly ? 'stopped' : 'completed';
        job.finishedAt = new Date().toISOString();
        const resultDesc = summary.cvSummary
          ? `${summary.cvSummary.k}-fold CV ${(summary.cvSummary.meanValAccuracy * 100).toFixed(1)}% ± ${(summary.cvSummary.stdValAccuracy * 100).toFixed(1)}%`
          : `Test Acc ${(summary.testAccuracy * 100).toFixed(1)}% (${summary.leakageCount} leaked)`;
        recordActivity(
          'training',
          datasetId,
          stoppedEarly ? 'Training stopped early (best checkpoint kept)' : 'Training completed',
          `${summary.epochsTrained}/${totalEpochs} epochs · ${resultDesc}`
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
    splitStrategy: job.splitStrategy,
    cvFolds: job.cvFolds,
    classWeighted: job.classWeighted,
    augmentJitter: job.augmentJitter,
    currentFold: job.currentFold,
    totalFolds: job.totalFolds,
    currentStep: job.currentStep,
    totalSteps: job.totalSteps,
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
  persistState();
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
    csvName: getDatasetCsvName(datasetId),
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

export function predictBatchAudio(
  datasetId: DatasetId,
  items: BatchPredictionItemInput[]
): BatchPredictionResponse {
  if (!Array.isArray(items) || items.length === 0) {
    throw new Error('Provide at least one audio item for batch evaluation');
  }

  const model = getOrTrainModel(datasetId);
  const capped = items.slice(0, 50);
  const results: BatchPredictionItemResult[] = [];
  const classCountMap = new Map<string, number>();
  let confSum = 0;
  let succeeded = 0;
  let failed = 0;

  for (const item of capped) {
    const filePath = typeof item.filePath === 'string' ? item.filePath : '';
    const wavBase64 = typeof item.wavBase64 === 'string' ? item.wavBase64 : '';
    const fallbackName = filePath ? path.basename(filePath) : 'uploaded.wav';
    const fileName = typeof item.fileName === 'string' && item.fileName.trim() ? item.fileName.trim() : fallbackName;
    const source: 'dataset' | 'upload' = item.source === 'upload' || wavBase64 ? 'upload' : 'dataset';

    try {
      let decoded: DecodedAudio;
      let relPath = filePath || fileName;
      if (wavBase64) {
        const stripped = wavBase64.includes(',') ? wavBase64.split(',')[1] : wavBase64;
        const buffer = Buffer.from(stripped, 'base64');
        if (buffer.length === 0) {
          throw new Error('Empty WAV payload');
        }
        decoded = decodeAndExtractWav(buffer);
        relPath = fileName;
      } else if (filePath) {
        decoded = getOrDecodeAudio(filePath);
      } else {
        throw new Error('Missing filePath or wavBase64');
      }

      const prediction = predictWithMlp(model, decoded.mfcc);
      const top1 = prediction.probabilities[0];
      const top2 = prediction.probabilities[1] ?? null;
      const margin = top2 ? prediction.confidence - top2.probability : prediction.confidence;
      const closestCentroid = prediction.explainability?.centroidDistances[0] ?? null;

      succeeded++;
      confSum += prediction.confidence;
      classCountMap.set(prediction.predictedClass, (classCountMap.get(prediction.predictedClass) ?? 0) + 1);

      results.push({
        fileName,
        relativePath: relPath,
        source,
        ok: true,
        durationSeconds: decoded.properties.durationSeconds,
        rmsEnergy: decoded.properties.rmsEnergy,
        predictedClass: top1?.className ?? prediction.predictedClass,
        confidence: prediction.confidence,
        runnerUpClass: top2?.className ?? null,
        runnerUpProbability: top2?.probability ?? null,
        margin: Number(margin.toFixed(4)),
        probabilities: prediction.probabilities,
        closestCentroidClass: closestCentroid?.className ?? null,
        closestCentroidCosine: closestCentroid?.cosineSimilarity ?? null,
      });
    } catch (err) {
      failed++;
      results.push({
        fileName,
        relativePath: filePath || fileName,
        source,
        ok: false,
        error: err instanceof Error ? err.message : 'Classification failed',
      });
    }
  }

  const classCounts = Array.from(classCountMap.entries())
    .map(([className, count]) => ({ className, count }))
    .sort((a, b) => b.count - a.count);
  const avgConfidence = succeeded > 0 ? Number((confSum / succeeded).toFixed(4)) : 0;

  recordActivity(
    'prediction',
    datasetId,
    `Batch evaluated ${capped.length} audio clip(s)`,
    `${succeeded} classified · avg confidence ${(avgConfidence * 100).toFixed(1)}%${failed > 0 ? ` · ${failed} failed` : ''}`
  );

  return {
    datasetId,
    totalItems: capped.length,
    succeeded,
    failed,
    avgConfidence,
    classCounts,
    results,
  };
}

export function exportTrainedModelJson(datasetId: DatasetId): {
  contentType: string;
  fileName: string;
  body: string;
} {
  const model = getOrTrainModel(datasetId);
  const artifact = serializeTrainedModelArtifact(model);
  recordActivity(
    'experiment',
    datasetId,
    `Exported trained model JSON (${model.architectureName})`,
    `${model.totalParams.toLocaleString()} params · ${model.classes.length} classes · ${(model.testAccuracy * 100).toFixed(1)}% val acc`
  );
  return {
    contentType: 'application/json; charset=utf-8',
    fileName: `${datasetId}_${model.architectureId}_model.json`,
    body: JSON.stringify(artifact, null, 2),
  };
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
