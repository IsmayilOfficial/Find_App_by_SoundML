import type {
  ActivityEvent,
  BatchPredictionItemInput,
  BatchPredictionResponse,
  CustomDatasetImportSample,
  DatasetCatalogEntry,
  DatasetId,
  DatasetOverview,
  DiagnosticReport,
  ExperimentRecord,
  InspectedSample,
  ModelArchitectureId,
  ModelSummary,
  PredictionHistoryEntry,
  PredictionResult,
  SerializedModelArtifact,
  SplitStrategy,
  TestFileEntry,
  TrainingJobStatus,
} from '../types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    throw new Error(`Unexpected response from server (${res.status})`);
  }
  if (!res.ok) {
    const errMsg =
      data && typeof data === 'object' && 'error' in data && typeof (data as { error: unknown }).error === 'string'
        ? (data as { error: string }).error
        : `Request failed with status ${res.status}`;
    throw new Error(errMsg);
  }
  return data as T;
}

export function fetchDatasets(): Promise<{ datasets: DatasetCatalogEntry[] }> {
  return requestJson<{ datasets: DatasetCatalogEntry[] }>('/api/datasets');
}

export function fetchDatasetOverview(datasetId: DatasetId): Promise<DatasetOverview> {
  return requestJson<DatasetOverview>(`/api/datasets/${encodeURIComponent(datasetId)}`);
}

export function importCustomDatasetRequest(params: {
  name: string;
  description?: string;
  samples: CustomDatasetImportSample[];
}): Promise<{ dataset: DatasetCatalogEntry; overview: DatasetOverview }> {
  return requestJson('/api/datasets/import', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
}

export function deleteCustomDatasetRequest(datasetId: DatasetId): Promise<{ deleted: boolean }> {
  return requestJson(`/api/datasets/${encodeURIComponent(datasetId)}`, {
    method: 'DELETE',
  });
}

export function fetchModelArtifact(datasetId: DatasetId): Promise<SerializedModelArtifact> {
  return requestJson<SerializedModelArtifact>(`/api/models/${encodeURIComponent(datasetId)}/export`);
}

export function fetchTestFiles(): Promise<{ files: TestFileEntry[] }> {
  return requestJson<{ files: TestFileEntry[] }>('/api/test-files');
}

export function fetchInspectAudio(relativePath: string): Promise<InspectedSample> {
  return requestJson<InspectedSample>(`/api/inspect?path=${encodeURIComponent(relativePath)}`);
}

export function predictFromFile(
  datasetId: DatasetId,
  filePath: string
): Promise<{ sample: InspectedSample; prediction: PredictionResult; historyEntry: PredictionHistoryEntry }> {
  return requestJson('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ datasetId, filePath }),
  });
}

export function predictFromWavBase64(
  datasetId: DatasetId,
  fileName: string,
  wavBase64: string,
  source: 'upload' | 'microphone'
): Promise<{ sample: InspectedSample; prediction: PredictionResult; historyEntry: PredictionHistoryEntry }> {
  return requestJson('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ datasetId, fileName, wavBase64, source }),
  });
}

export function predictBatchRequest(
  datasetId: DatasetId,
  items: BatchPredictionItemInput[]
): Promise<BatchPredictionResponse> {
  return requestJson('/api/predict/batch', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ datasetId, items }),
  });
}

export function getModelExportUrl(datasetId: DatasetId): string {
  return `/api/models/${encodeURIComponent(datasetId)}/export`;
}

export function startAsyncTrainingJob(params: {
  datasetId: DatasetId;
  epochs: number;
  batchSize: number;
  learningRate: number;
  architectureId: ModelArchitectureId;
  splitStrategy: SplitStrategy;
  cvFolds?: number;
  classWeighted?: boolean;
  augmentJitter?: boolean;
  experimentName?: string;
}): Promise<TrainingJobStatus> {
  return requestJson('/api/train/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
}

export function fetchTrainingJobStatus(jobId: string): Promise<TrainingJobStatus> {
  return requestJson(`/api/train/status/${encodeURIComponent(jobId)}`);
}

export function stopTrainingJobRequest(jobId: string): Promise<TrainingJobStatus> {
  return requestJson(`/api/train/stop/${encodeURIComponent(jobId)}`, {
    method: 'POST',
  });
}

export function resetModelRequest(
  datasetId: DatasetId
): Promise<{ model: ModelSummary; experiment: ExperimentRecord }> {
  return requestJson('/api/train/reset', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ datasetId }),
  });
}

export function fetchExperiments(datasetId?: DatasetId): Promise<{ experiments: ExperimentRecord[] }> {
  const qs = datasetId ? `?datasetId=${datasetId}` : '';
  return requestJson(`/api/experiments${qs}`);
}

export function saveExperimentSnapshot(
  datasetId: DatasetId,
  name: string
): Promise<{ experiment: ExperimentRecord }> {
  return requestJson('/api/experiments', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ datasetId, name }),
  });
}

export function deleteExperimentRequest(id: string): Promise<{ deleted: boolean }> {
  return requestJson(`/api/experiments/${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
}

export function fetchPredictionHistory(datasetId?: DatasetId): Promise<{ history: PredictionHistoryEntry[] }> {
  const qs = datasetId ? `?datasetId=${datasetId}` : '';
  return requestJson(`/api/predictions/history${qs}`);
}

export function fetchActivityFeed(): Promise<{ events: ActivityEvent[] }> {
  return requestJson('/api/activity');
}

export function fetchDiagnosticReport(params: {
  datasetId: DatasetId;
  experimentId?: string;
  latestSample?: { fileName: string; properties: InspectedSample['properties'] } | null;
  latestPrediction?: PredictionResult | null;
}): Promise<DiagnosticReport> {
  return requestJson('/api/analyst', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
}
