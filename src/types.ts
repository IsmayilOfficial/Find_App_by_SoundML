export type DatasetId = 'datasetM2' | 'dataset';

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
}

export interface InspectedSample {
  fileName: string;
  relativePath: string;
  properties: WavProperties;
  waveformPreview: number[];
  mfcc: number[];
}

export interface PredictionResult {
  predictedClass: string;
  confidence: number;
  probabilities: Array<{ className: string; probability: number }>;
  mfcc: number[];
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

export interface ModelSummary {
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
}

export interface DatasetOverview {
  datasetId: DatasetId;
  csvName: string;
  totalRows: number;
  validFiles: number;
  missingFiles: number;
  classCounts: Array<{ className: string; count: number }>;
  rows: CsvRow[];
  model: ModelSummary;
}

export interface TestFileEntry {
  fileName: string;
  relativePath: string;
  sizeBytes: number;
}
