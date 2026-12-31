import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Sidebar } from './components/layout/Sidebar';
import { TopBar } from './components/layout/TopBar';
import { CommandPalette } from './components/layout/CommandPalette';
import { DashboardView } from './views/DashboardView';
import { AudioStudioView } from './views/AudioStudioView';
import { MlLabView } from './views/MlLabView';
import { FeatureMapView } from './views/FeatureMapView';
import { DatasetExplorerView } from './views/DatasetExplorerView';
import { AiAnalystView } from './views/AiAnalystView';
import { ReportsView } from './views/ReportsView';
import { useTheme } from './hooks/useTheme';
import {
  deleteCustomDatasetRequest,
  deleteExperimentRequest,
  fetchActivityFeed,
  fetchDatasetOverview,
  fetchDatasets,
  fetchDiagnosticReport,
  fetchExperiments,
  fetchPredictionHistory,
  fetchTestFiles,
  fetchTrainingJobStatus,
  predictFromFile,
  predictFromWavBase64,
  resetModelRequest,
  saveExperimentSnapshot,
  startAsyncTrainingJob,
  stopTrainingJobRequest,
} from './services/api';
import type {
  ActivityEvent,
  DatasetCatalogEntry,
  DatasetId,
  DatasetOverview,
  DiagnosticReport,
  ExperimentRecord,
  InspectedSample,
  ModelArchitectureId,
  NavRoute,
  PredictionHistoryEntry,
  PredictionResult,
  SplitStrategy,
  TestFileEntry,
  TrainingJobStatus,
} from './types';

function DashboardSkeleton() {
  return (
    <div className="space-y-6 animate-pulse">
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-6 gap-4">
        {Array.from({ length: 6 }).map((_, idx) => (
          <div
            key={idx}
            className="h-28 rounded-xl border border-slate-200 dark:border-white/[0.06] bg-white dark:bg-[#12151C]"
          />
        ))}
      </div>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {Array.from({ length: 3 }).map((_, idx) => (
          <div
            key={idx}
            className="h-64 rounded-xl border border-slate-200 dark:border-white/[0.06] bg-white dark:bg-[#12151C]"
          />
        ))}
      </div>
    </div>
  );
}

export function App() {
  const { theme, toggleTheme } = useTheme();
  const [activeRoute, setActiveRoute] = useState<NavRoute>('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [commandOpen, setCommandOpen] = useState(false);

  const [datasetId, setDatasetId] = useState<DatasetId>('datasetM2');
  const [datasets, setDatasets] = useState<DatasetCatalogEntry[]>([]);
  const [overview, setOverview] = useState<DatasetOverview | null>(null);
  const [testFiles, setTestFiles] = useState<TestFileEntry[]>([]);
  const [experiments, setExperiments] = useState<ExperimentRecord[]>([]);
  const [predictionHistory, setPredictionHistory] = useState<PredictionHistoryEntry[]>([]);
  const [activityEvents, setActivityEvents] = useState<ActivityEvent[]>([]);

  const [activeSample, setActiveSample] = useState<InspectedSample | null>(null);
  const [activePrediction, setActivePrediction] = useState<PredictionResult | null>(null);
  const [activeAudioUrl, setActiveAudioUrl] = useState<string | null>(null);
  const [lastSampleInput, setLastSampleInput] = useState<
    { type: 'file'; path: string } | { type: 'base64'; fileName: string; wavBase64: string; url: string; source: 'upload' | 'microphone' } | null
  >(null);

  const [trainingJob, setTrainingJob] = useState<TrainingJobStatus | null>(null);
  const [diagnostic, setDiagnostic] = useState<DiagnosticReport | null>(null);
  const [selectedAnalystExpId, setSelectedAnalystExpId] = useState('');
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [analystLoading, setAnalystLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [studioError, setStudioError] = useState<string | null>(null);

  const pollTimerRef = useRef<number | null>(null);

  // Global Cmd/Ctrl+K shortcut
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setCommandOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const refreshDatasetCatalog = useCallback(async () => {
    try {
      const res = await fetchDatasets();
      setDatasets(res.datasets);
    } catch {
      // Ignore transient catalog fetch error
    }
  }, []);

  useEffect(() => {
    void refreshDatasetCatalog();
  }, [refreshDatasetCatalog]);

  const refreshOverview = useCallback(async (ds: DatasetId) => {
    try {
      const ov = await fetchDatasetOverview(ds);
      setOverview(ov);
    } catch {
      // Ignore background refresh failure
    }
  }, []);

  const refreshSharedFeeds = useCallback(async (ds: DatasetId) => {
    try {
      const [exps, hist, act] = await Promise.all([
        fetchExperiments(),
        fetchPredictionHistory(ds),
        fetchActivityFeed(),
      ]);
      setExperiments(exps.experiments);
      setPredictionHistory(hist.history);
      setActivityEvents(act.events);
    } catch {
      // Ignore background feed error
    }
  }, []);

  const refreshDiagnostics = useCallback(
    async (
      ds: DatasetId,
      expId = selectedAnalystExpId,
      sampleOverride = activeSample,
      predOverride = activePrediction
    ) => {
      setAnalystLoading(true);
      try {
        const rep = await fetchDiagnosticReport({
          datasetId: ds,
          experimentId: expId || undefined,
          latestSample: sampleOverride
            ? { fileName: sampleOverride.fileName, properties: sampleOverride.properties }
            : null,
          latestPrediction: predOverride,
        });
        setDiagnostic(rep);
      } catch {
        // Ignore non-fatal analyst errors
      } finally {
        setAnalystLoading(false);
      }
    },
    [activePrediction, activeSample, selectedAnalystExpId]
  );

  // Load dataset overview + standalone test files
  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    setSelectedAnalystExpId('');

    Promise.all([
      fetchDatasetOverview(datasetId),
      fetchTestFiles(),
      fetchExperiments(),
      fetchPredictionHistory(datasetId),
      fetchActivityFeed(),
    ])
      .then(([dsOverview, tfRes, expRes, histRes, actRes]) => {
        if (cancelled) return;
        setOverview(dsOverview);
        setTestFiles(tfRes.files);
        setExperiments(expRes.experiments);
        setPredictionHistory(histRes.history);
        setActivityEvents(actRes.events);

        // Auto-inspect & classify a default standalone clip if none selected yet
        const defaultClip = tfRes.files[0];
        if (!lastSampleInput && defaultClip) {
          void predictFromFile(datasetId, defaultClip.relativePath).then((res) => {
            if (cancelled) return;
            setActiveSample(res.sample);
            setActivePrediction(res.prediction);
            setActiveAudioUrl(`/api/audio?path=${encodeURIComponent(defaultClip.relativePath)}`);
            setLastSampleInput({ type: 'file', path: defaultClip.relativePath });
            void refreshSharedFeeds(datasetId);
          });
        } else if (lastSampleInput) {
          // Re-classify active audio against newly selected dataset model
          if (lastSampleInput.type === 'file') {
            void predictFromFile(datasetId, lastSampleInput.path).then((res) => {
              if (cancelled) return;
              setActiveSample(res.sample);
              setActivePrediction(res.prediction);
              void refreshSharedFeeds(datasetId);
            });
          } else {
            void predictFromWavBase64(
              datasetId,
              lastSampleInput.fileName,
              lastSampleInput.wavBase64,
              lastSampleInput.source
            ).then((res) => {
              if (cancelled) return;
              setActiveSample(res.sample);
              setActivePrediction(res.prediction);
              void refreshSharedFeeds(datasetId);
            });
          }
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load workspace data');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [datasetId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Keep diagnostic report updated when overview or active prediction changes
  useEffect(() => {
    if (overview) {
      void refreshDiagnostics(overview.datasetId, selectedAnalystExpId, activeSample, activePrediction);
    }
  }, [overview?.model.testAccuracy, overview?.model.epochsTrained, overview?.model.splitStrategy, overview?.model.leakageCount, overview?.datasetId, selectedAnalystExpId, activePrediction]); // eslint-disable-line react-hooks/exhaustive-deps

  // Cleanup polling interval on unmount
  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) {
        window.clearInterval(pollTimerRef.current);
      }
    };
  }, []);

  const handlePredictFile = async (relativePath: string) => {
    setPredicting(true);
    setStudioError(null);
    try {
      const res = await predictFromFile(datasetId, relativePath);
      setActiveSample(res.sample);
      setActivePrediction(res.prediction);
      setActiveAudioUrl(`/api/audio?path=${encodeURIComponent(relativePath)}`);
      setLastSampleInput({ type: 'file', path: relativePath });
      void refreshSharedFeeds(datasetId);
    } catch (err) {
      setStudioError(err instanceof Error ? err.message : 'Failed to classify audio file');
    } finally {
      setPredicting(false);
    }
  };

  const handlePredictWavBase64 = async (
    fileName: string,
    wavBase64: string,
    previewUrl: string,
    source: 'upload' | 'microphone'
  ) => {
    setPredicting(true);
    setStudioError(null);
    try {
      const res = await predictFromWavBase64(datasetId, fileName, wavBase64, source);
      setActiveSample(res.sample);
      setActivePrediction(res.prediction);
      setActiveAudioUrl(previewUrl);
      setLastSampleInput({ type: 'base64', fileName, wavBase64, url: previewUrl, source });
      void refreshSharedFeeds(datasetId);
    } catch (err) {
      setStudioError(err instanceof Error ? err.message : 'Audio classification failed');
    } finally {
      setPredicting(false);
    }
  };

  const handleStartTraining = async (config: {
    epochs: number;
    batchSize: number;
    learningRate: number;
    architectureId: ModelArchitectureId;
    splitStrategy: SplitStrategy;
    cvFolds?: number;
    classWeighted?: boolean;
    augmentJitter?: boolean;
    experimentName?: string;
  }) => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }

    try {
      const initialJob = await startAsyncTrainingJob({
        datasetId,
        ...config,
      });
      setTrainingJob(initialJob);

      pollTimerRef.current = window.setInterval(async () => {
        try {
          const status = await fetchTrainingJobStatus(initialJob.jobId);
          setTrainingJob(status);
          if (status.status !== 'running') {
            if (pollTimerRef.current !== null) {
              window.clearInterval(pollTimerRef.current);
              pollTimerRef.current = null;
            }
            if (status.model) {
              setOverview((prev) => (prev ? { ...prev, model: status.model! } : prev));
            }
            void refreshSharedFeeds(datasetId);
          }
        } catch {
          if (pollTimerRef.current !== null) {
            window.clearInterval(pollTimerRef.current);
            pollTimerRef.current = null;
          }
        }
      }, 250);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start training');
    }
  };

  const handleStopTraining = async () => {
    if (!trainingJob || trainingJob.status !== 'running') return;
    try {
      const updated = await stopTrainingJobRequest(trainingJob.jobId);
      setTrainingJob(updated);
    } catch {
      // Ignore stop race condition
    }
  };

  const handleResetModel = async () => {
    try {
      const res = await resetModelRequest(datasetId);
      setOverview((prev) => (prev ? { ...prev, model: res.model } : prev));
      setTrainingJob(null);
      void refreshSharedFeeds(datasetId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to reset model');
    }
  };

  const handleSaveSnapshot = async (name: string) => {
    try {
      await saveExperimentSnapshot(datasetId, name);
      void refreshSharedFeeds(datasetId);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save experiment');
    }
  };

  const handleDeleteExperiment = async (id: string) => {
    try {
      await deleteExperimentRequest(id);
      setExperiments((prev) => prev.filter((e) => e.id !== id));
    } catch {
      // Ignore delete errors
    }
  };

  const handleDatasetImported = (ds: DatasetCatalogEntry) => {
    void refreshDatasetCatalog();
    setTrainingJob(null);
    setDatasetId(ds.id);
  };

  const handleDeleteCustomDataset = async (id: DatasetId) => {
    try {
      await deleteCustomDatasetRequest(id);
      await refreshDatasetCatalog();
      setTrainingJob(null);
      setDatasetId('datasetM2');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete custom dataset');
    }
  };

  const activeDatasetLabel =
    datasets.find((d) => d.id === datasetId)?.name ??
    (datasetId === 'datasetM2'
      ? 'Touch Gestures'
      : datasetId === 'dataset'
        ? 'App Categories'
        : datasetId);

  const modelVersionKey = overview
    ? `${overview.model.datasetId}-${overview.model.epochsTrained}-${overview.model.testAccuracy}-${overview.model.durationMs}`
    : '';

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900 dark:bg-[#0B0D12] dark:text-slate-100">
      <Sidebar
        activeRoute={activeRoute}
        onNavigate={setActiveRoute}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        datasetId={datasetId}
        testAccuracy={overview?.model.testAccuracy ?? null}
        trainingActive={trainingJob?.status === 'running'}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        <TopBar
          activeRoute={activeRoute}
          datasetId={datasetId}
          datasets={datasets}
          onDatasetChange={(id) => {
            setTrainingJob(null);
            setDatasetId(id);
          }}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onOpenCommandPalette={() => setCommandOpen(true)}
          theme={theme}
          onToggleTheme={toggleTheme}
        />

        <main className="flex-1 p-4 sm:p-6 max-w-[1600px] w-full mx-auto">
          {error && (
            <div
              role="alert"
              className="mb-5 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-700 dark:text-red-300"
            >
              {error}
            </div>
          )}

          {loading || !overview ? (
            <DashboardSkeleton />
          ) : (
            <>
              {activeRoute === 'dashboard' && (
                <DashboardView
                  overview={overview}
                  experiments={experiments}
                  predictionHistory={predictionHistory}
                  activityEvents={activityEvents}
                  trainingJob={trainingJob}
                  onNavigate={setActiveRoute}
                />
              )}

              {activeRoute === 'studio' && (
                <AudioStudioView
                  datasetId={datasetId}
                  datasetLabel={activeDatasetLabel}
                  modelVersionKey={modelVersionKey}
                  testFiles={testFiles}
                  activeSample={activeSample}
                  activePrediction={activePrediction}
                  activeAudioUrl={activeAudioUrl}
                  predictionHistory={predictionHistory}
                  predicting={predicting}
                  error={studioError}
                  onPredictFile={handlePredictFile}
                  onPredictWavBase64={handlePredictWavBase64}
                />
              )}

              {activeRoute === 'lab' && (
                <MlLabView
                  overview={overview}
                  trainingJob={trainingJob}
                  experiments={experiments}
                  onStartTraining={handleStartTraining}
                  onStopTraining={handleStopTraining}
                  onResetModel={handleResetModel}
                  onSaveSnapshot={handleSaveSnapshot}
                  onModelPromoted={(model) => {
                    setOverview((prev) => (prev ? { ...prev, model } : prev));
                    void refreshSharedFeeds(datasetId);
                  }}
                />
              )}

              {activeRoute === 'features' && (
                <FeatureMapView
                  datasetId={datasetId}
                  datasetLabel={activeDatasetLabel}
                  activeClipPath={lastSampleInput?.type === 'file' ? lastSampleInput.path : undefined}
                  availableClasses={overview.model.classes}
                  modelVersionKey={modelVersionKey}
                  onInspectInStudio={(relPath) => {
                    setActiveRoute('studio');
                    void handlePredictFile(relPath);
                  }}
                  onDatasetCurated={() => {
                    void refreshOverview(datasetId);
                    void refreshSharedFeeds(datasetId);
                  }}
                />
              )}

              {activeRoute === 'explorer' && (
                <DatasetExplorerView
                  overview={overview}
                  datasets={datasets}
                  onInspectInStudio={(relPath) => {
                    setActiveRoute('studio');
                    void handlePredictFile(relPath);
                  }}
                  onDatasetImported={handleDatasetImported}
                  onDeleteCustomDataset={(id) => void handleDeleteCustomDataset(id)}
                  onDatasetCurated={() => {
                    void refreshOverview(datasetId);
                    void refreshSharedFeeds(datasetId);
                  }}
                  onRetrainNow={() => setActiveRoute('lab')}
                />
              )}

              {activeRoute === 'analyst' && (
                <AiAnalystView
                  diagnostic={diagnostic}
                  loading={analystLoading}
                  experiments={experiments}
                  selectedExperimentId={selectedAnalystExpId}
                  onSelectExperiment={(id) => setSelectedAnalystExpId(id)}
                  onRefreshDiagnostics={() => void refreshDiagnostics(datasetId, selectedAnalystExpId)}
                />
              )}

              {activeRoute === 'reports' && (
                <ReportsView
                  overview={overview}
                  datasetLabel={activeDatasetLabel}
                  experiments={experiments}
                  predictionHistory={predictionHistory}
                  diagnostic={diagnostic}
                  onDeleteExperiment={(id) => void handleDeleteExperiment(id)}
                />
              )}
            </>
          )}
        </main>
      </div>

      <CommandPalette
        open={commandOpen}
        onClose={() => setCommandOpen(false)}
        onNavigate={setActiveRoute}
        onDatasetChange={(id) => {
          setTrainingJob(null);
          setDatasetId(id);
        }}
        onInspectAndPredict={(relPath) => void handlePredictFile(relPath)}
        datasets={datasets}
        testFiles={testFiles}
        rows={overview?.rows ?? []}
      />
    </div>
  );
}

export default App;
