export type DatasetId = string;
export type ModelArchitectureId = 'basic_mlp' | 'compact_mlp' | 'deep_mlp';
export type SplitStrategy = 'deduplicated_80_20' | 'kfold_cv' | 'random_80_20';
export type NavRoute = 'dashboard' | 'studio' | 'lab' | 'features' | 'explorer' | 'analyst' | 'reports';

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
  featureMean: number[];
  featureStd: number[];
  layers: Array<{
    inDim: number;
    outDim: number;
    dropout: number;
    w: number[];
    b: number[];
  }>;
  classCentroids: Array<{
    className: string;
    sampleCount: number;
    meanMfcc: number[];
  }>;
}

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
  values: number[][];
}

export interface MfccHeatmapData {
  frames: number;
  coefficients: number;
  minVal: number;
  maxVal: number;
  values: number[][];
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

export interface PredictionResult {
  predictedClass: string;
  confidence: number;
  probabilities: Array<{ className: string; probability: number }>;
  mfcc: number[];
  explainability?: PredictionExplainability;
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

export interface ArchitectureSpec {
  id: ModelArchitectureId;
  name: string;
  description: string;
  hiddenDims: number[];
  dropouts: number[];
}

export interface ModelSummary {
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
  cvSummary: CrossValidationSummary | null;
  history: EpochMetric[];
  perClassMetrics: ClassMetric[];
  confusionMatrix: number[][];
  architecture: ModelArchitectureLayer[];
}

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
  originalClassName?: string;
  isRelabeled?: boolean;
  isExcluded?: boolean;
  isAppended?: boolean;
}

export interface OutlierFinding {
  rowIndex: number;
  sliceFileName: string;
  className: string;
  fold: number;
  metric: 'duration' | 'rms_energy' | 'mfcc_norm';
  value: number;
  zScore: number;
  reason: string;
}

export interface DuplicateGroup {
  key: string;
  sliceFileName: string;
  fold: number;
  classNames: string[];
  rowIndices: number[];
  count: number;
}

export interface DatasetQualityReport {
  datasetId: DatasetId;
  totalRows: number;
  validFiles: number;
  missingFiles: Array<{ rowIndex: number; sliceFileName: string; fold: number; className: string; relativePath: string }>;
  duplicateGroups: DuplicateGroup[];
  duplicateRecordCount: number;
  outliers: OutlierFinding[];
  classCounts: Array<{ className: string; count: number; percentage: number }>;
  classBalanceRatio: number;
  avgDurationSeconds: number;
  avgRmsEnergy: number;
  healthScore: number;
  breakdown: {
    completenessScore: number;
    uniquenessScore: number;
    consistencyScore: number;
    balanceScore: number;
  };
}

export interface CurationSummary {
  relabeledCount: number;
  excludedCount: number;
  appendedCount: number;
  hasChanges: boolean;
  retrainRecommended: boolean;
}

export interface PcaAxisLoading {
  bandIndex: number;
  loading: number;
  absLoading: number;
}

export interface PcaPoint {
  rowIndex: number;
  fileName: string;
  relativePath: string;
  fold: number;
  className: string;
  originalClassName: string;
  predictedClass: string;
  confidence: number;
  isCorrect: boolean;
  isDuplicate: boolean;
  isOutlier: boolean;
  isExcluded: boolean;
  isRelabeled: boolean;
  isAppended: boolean;
  durationSeconds: number | null;
  rmsEnergy: number | null;
  pc1: number;
  pc2: number;
}

export interface DatasetPcaReport {
  datasetId: DatasetId;
  totalPoints: number;
  explainedVarianceRatio: [number, number];
  totalExplainedVariance: number;
  classes: string[];
  points: PcaPoint[];
  centroids: Array<{
    className: string;
    sampleCount: number;
    pc1: number;
    pc2: number;
  }>;
  topPc1Bands: PcaAxisLoading[];
  topPc2Bands: PcaAxisLoading[];
  activeClipPoint: {
    fileName: string;
    relativePath: string;
    predictedClass: string;
    confidence: number;
    pc1: number;
    pc2: number;
  } | null;
}

export interface GridSearchEntry {
  configId: string;
  rank: number;
  architectureId: ModelArchitectureId;
  architectureName: string;
  learningRate: number;
  batchSize: number;
  epochs: number;
  splitStrategy: SplitStrategy;
  cvFolds: number;
  classWeighted: boolean;
  augmentJitter: boolean;
  testAccuracy: number;
  macroF1: number;
  weightedF1: number;
  finalTestLoss: number;
  bestEpoch: number;
  durationMs: number;
  promoted: boolean;
}

export interface GridSearchJobStatus {
  jobId: string;
  datasetId: DatasetId;
  status: 'running' | 'completed' | 'stopped' | 'failed';
  totalConfigs: number;
  completedConfigs: number;
  currentConfigLabel: string | null;
  startedAt: string;
  finishedAt: string | null;
  results: GridSearchEntry[];
  error: string | null;
}

export interface DatasetOverview {
  datasetId: DatasetId;
  csvName: string;
  totalRows: number;
  validFiles: number;
  missingFiles: number;
  classCounts: Array<{ className: string; count: number }>;
  rows: CsvRow[];
  quality: DatasetQualityReport;
  model: ModelSummary;
  architectures: Record<ModelArchitectureId, ArchitectureSpec>;
  curationSummary: CurationSummary;
}

export interface TestFileEntry {
  fileName: string;
  relativePath: string;
  sizeBytes: number;
}

export interface ExperimentRecord {
  id: string;
  name: string;
  createdAt: string;
  datasetId: DatasetId;
  stoppedEarly: boolean;
  model: ModelSummary;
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
  model: ModelSummary | null;
  experiment: ExperimentRecord | null;
  error: string | null;
}

export interface DiagnosticReport {
  analysisMode: 'local-statistical-diagnostics';
  disclosure: string;
  generatedAt: string;
  datasetId: DatasetId;
  overallStatus: 'healthy' | 'attention' | 'critical';
  headline: string;
  measuredHighlights: Array<{ label: string; value: string; context: string }>;
  confusionInsights: Array<{
    actualClass: string;
    predictedClass: string;
    count: number;
    shareOfErrors: number;
    interpretation: string;
  }>;
  classImbalanceFindings: string[];
  dataQualityAlerts: string[];
  hyperparameterRecommendations: Array<{
    parameter: string;
    currentValue: string;
    suggestedValue: string;
    rationale: string;
  }>;
  predictionExplanation: {
    fileName: string;
    predictedClass: string;
    confidence: number;
    marginOverRunnerUp: number;
    runnerUpClass: string | null;
    summary: string;
  } | null;
  markdownSummary: string;
}
