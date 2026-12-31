import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  AudioLines,
  Download,
  Eye,
  FolderUp,
  Layers,
  Mic,
  Pause,
  Play,
  Sparkles,
  Square,
  Upload,
} from 'lucide-react';
import type {
  BatchPredictionItemInput,
  BatchPredictionResponse,
  DatasetId,
  InspectedSample,
  PredictionHistoryEntry,
  PredictionResult,
  TestFileEntry,
} from '../types';
import { useAudioRecorder } from '../hooks/useAudioRecorder';
import { predictBatchRequest } from '../services/api';
import { downloadTextFile } from '../utils/exportData';
import { blobToBase64, decodeAnyAudioFileToWavBlob } from '../utils/wavRecorder';
import { WaveformZoomChart } from '../components/charts/WaveformZoomChart';
import { SpectrogramCanvas } from '../components/charts/SpectrogramCanvas';
import { MfccHeatmapCanvas } from '../components/charts/MfccHeatmapCanvas';
import { MfccCentroidOverlayChart, MfccMeanBarChart } from '../components/charts/TrainingCharts';
import { LiveStreamClassifier } from '../components/studio/LiveStreamClassifier';

interface AudioStudioViewProps {
  datasetId: DatasetId;
  datasetLabel?: string;
  modelVersionKey?: string;
  testFiles: TestFileEntry[];
  activeSample: InspectedSample | null;
  activePrediction: PredictionResult | null;
  activeAudioUrl: string | null;
  predictionHistory: PredictionHistoryEntry[];
  predicting: boolean;
  error: string | null;
  onPredictFile: (relativePath: string) => void;
  onPredictWavBase64: (
    fileName: string,
    wavBase64: string,
    previewUrl: string,
    source: 'upload' | 'microphone'
  ) => void;
}

export function AudioStudioView({
  datasetId,
  datasetLabel,
  modelVersionKey,
  testFiles,
  activeSample,
  activePrediction,
  activeAudioUrl,
  predictionHistory,
  predicting,
  error,
  onPredictFile,
  onPredictWavBase64,
}: AudioStudioViewProps) {
  const [dragActive, setDragActive] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);
  const [decodingAudio, setDecodingAudio] = useState(false);
  const [showNormalized, setShowNormalized] = useState(false);
  const [excludeDcBand, setExcludeDcBand] = useState(true);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  const [batchLoading, setBatchLoading] = useState(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<BatchPredictionResponse | null>(null);
  const [batchUploadedAssets, setBatchUploadedAssets] = useState<
    Record<string, { fileName: string; wavBase64: string; previewUrl: string }>
  >({});

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const batchFileInputRef = useRef<HTMLInputElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const recorder = useAudioRecorder();

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
  }, [activeAudioUrl]);

  useEffect(() => {
    setBatchResult(null);
    setBatchError(null);
  }, [datasetId]);

  const handleFile = async (file: File) => {
    setLocalError(null);
    const lowerName = file.name.toLowerCase();
    const supportedExts = ['.wav', '.mp3', '.m4a', '.ogg', '.webm', '.flac'];
    const isSupportedExt = supportedExts.some((ext) => lowerName.endsWith(ext));
    const isAudioMime = file.type.startsWith('audio/');
    if (!isSupportedExt && !isAudioMime) {
      setLocalError(
        `Unsupported file "${file.name}". Please upload a WAV, MP3, M4A, OGG, WebM, or FLAC audio file.`
      );
      return;
    }
    if (file.size > 25 * 1024 * 1024) {
      setLocalError('Audio file exceeds the 25 MB upload limit.');
      return;
    }
    try {
      let targetBlob: Blob = file;
      let targetName = file.name;
      if (!lowerName.endsWith('.wav')) {
        setDecodingAudio(true);
        targetBlob = await decodeAnyAudioFileToWavBlob(file);
        const baseName = file.name.replace(/\.[^.]+$/, '') || 'uploaded_audio';
        targetName = `${baseName}.wav`;
      }
      const previewUrl = URL.createObjectURL(targetBlob);
      const b64 = await blobToBase64(targetBlob);
      onPredictWavBase64(targetName, b64, previewUrl, 'upload');
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : 'Unable to decode uploaded audio file.');
    } finally {
      setDecodingAudio(false);
    }
  };

  const handleRecordToggle = async () => {
    setLocalError(null);
    if (recorder.isRecording) {
      const captured = await recorder.stopRecording();
      if (captured) {
        onPredictWavBase64(captured.fileName, captured.wavBase64, captured.previewUrl, 'microphone');
      }
    } else {
      await recorder.startRecording();
    }
  };

  const togglePlayback = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      void el.play();
    } else {
      el.pause();
    }
  };

  const handleEvaluateSampleClips = async () => {
    if (testFiles.length === 0) return;
    setBatchLoading(true);
    setBatchError(null);
    try {
      const items: BatchPredictionItemInput[] = testFiles.map((tf) => ({
        filePath: tf.relativePath,
        fileName: tf.fileName,
        source: 'dataset',
      }));
      const res = await predictBatchRequest(datasetId, items);
      setBatchResult(res);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : 'Batch evaluation failed');
    } finally {
      setBatchLoading(false);
    }
  };

  const handleBatchFilesSelected = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBatchLoading(true);
    setBatchError(null);
    try {
      const supportedExts = ['.wav', '.mp3', '.m4a', '.ogg', '.webm', '.flac'];
      const selected = Array.from(files).slice(0, 25);
      const items: BatchPredictionItemInput[] = [];
      const uploadedMap: Record<string, { fileName: string; wavBase64: string; previewUrl: string }> = {};

      for (const file of selected) {
        const lowerName = file.name.toLowerCase();
        const isSupported = supportedExts.some((ext) => lowerName.endsWith(ext)) || file.type.startsWith('audio/');
        if (!isSupported) continue;
        let targetBlob: Blob = file;
        let targetName = file.name;
        if (!lowerName.endsWith('.wav')) {
          targetBlob = await decodeAnyAudioFileToWavBlob(file);
          targetName = `${file.name.replace(/\.[^.]+$/, '') || 'audio'}.wav`;
        }
        const wavBase64 = await blobToBase64(targetBlob);
        const previewUrl = URL.createObjectURL(targetBlob);
        uploadedMap[targetName] = { fileName: targetName, wavBase64, previewUrl };
        items.push({ fileName: targetName, wavBase64, source: 'upload' });
      }

      if (items.length === 0) {
        setBatchError('No supported WAV, MP3, M4A, OGG, WebM, or FLAC files selected.');
        return;
      }

      setBatchUploadedAssets((prev) => ({ ...prev, ...uploadedMap }));
      const res = await predictBatchRequest(datasetId, items);
      setBatchResult(res);
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : 'Failed to process batch audio files');
    } finally {
      setBatchLoading(false);
    }
  };

  const handleExportBatchCsv = () => {
    if (!batchResult) return;
    const header =
      'fileName,source,predictedClass,confidence,runnerUpClass,runnerUpProbability,margin,closestCentroidClass,closestCentroidCosine,durationSeconds,status,error';
    const rows = batchResult.results.map((r) =>
      [
        r.fileName,
        r.source,
        r.predictedClass ?? '',
        r.confidence ?? '',
        r.runnerUpClass ?? '',
        r.runnerUpProbability ?? '',
        r.margin ?? '',
        r.closestCentroidClass ?? '',
        r.closestCentroidCosine ?? '',
        r.durationSeconds ?? '',
        r.ok ? 'ok' : 'error',
        r.error ? `"${r.error.replace(/"/g, '""')}"` : '',
      ].join(',')
    );
    downloadTextFile(
      [header, ...rows].join('\n'),
      'text/csv;charset=utf-8',
      `${datasetId}_batch_predictions.csv`
    );
  };

  const handleExportBatchJson = () => {
    if (!batchResult) return;
    downloadTextFile(
      JSON.stringify(batchResult, null, 2),
      'application/json;charset=utf-8',
      `${datasetId}_batch_predictions.json`
    );
  };

  const peakAbs = activeSample
    ? Math.max(
        Math.abs(activeSample.properties.normalizedMin),
        Math.abs(activeSample.properties.normalizedMax),
        0.01
      )
    : 1;
  const normalizationScale = Math.min(8, 1 / peakAbs);
  const mergedError = localError || recorder.error || error;

  return (
    <div className="space-y-6">
      {mergedError && (
        <div
          role="alert"
          className="flex items-center gap-2.5 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-xs text-red-700 dark:text-red-300"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{mergedError}</span>
        </div>
      )}

      {/* Top Input + Prediction Grid */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Audio Input Console */}
        <div className="xl:col-span-5 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Audio Input & Capture
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Target model:{' '}
                {datasetLabel
                  ? `${datasetLabel} MLP`
                  : datasetId === 'datasetM2'
                    ? 'Touch Gestures MLP'
                    : datasetId === 'dataset'
                      ? 'App Categories MLP'
                      : `${datasetId} MLP`}
              </p>
            </div>
            <button
              type="button"
              onClick={handleRecordToggle}
              disabled={predicting}
              data-testid="mic-record-button"
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
                recorder.isRecording
                  ? 'bg-red-600 text-white hover:bg-red-500'
                  : 'border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#181C26] text-slate-700 dark:text-slate-200 hover:border-violet-500/50'
              }`}
            >
              {recorder.isRecording ? (
                <>
                  <Square className="h-3.5 w-3.5 fill-current" />
                  <span>Stop ({recorder.recordingSeconds.toFixed(1)}s)</span>
                </>
              ) : (
                <>
                  <Mic className="h-3.5 w-3.5 text-violet-500" />
                  <span>Record Mic</span>
                </>
              )}
            </button>
          </div>

          {recorder.isRecording && (
            <div className="rounded-lg border border-red-500/30 bg-red-500/5 p-3 space-y-1.5">
              <div className="flex justify-between text-[11px] font-mono text-red-500">
                <span>Live Microphone Waveform</span>
                <span>{recorder.recordingSeconds.toFixed(1)}s</span>
              </div>
              <div className="flex h-8 items-center gap-0.5">
                {Array.from({ length: 40 }).map((_, idx) => {
                  const amp = recorder.liveAmplitude[idx] ?? 0.04;
                  const h = Math.max(8, Math.min(100, amp * 260));
                  return (
                    <div
                      key={idx}
                      className="flex-1 rounded-full bg-red-500/80"
                      style={{ height: `${h}%` }}
                    />
                  );
                })}
              </div>
            </div>
          )}

          {/* Drag & Drop WAV */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void handleFile(f);
            }}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
            }}
            className={`cursor-pointer rounded-xl border border-dashed p-5 text-center transition-colors ${
              dragActive
                ? 'border-violet-500 bg-violet-500/10'
                : 'border-slate-300 dark:border-white/[0.14] hover:border-violet-500/60 bg-slate-50/70 dark:bg-[#0D1017]'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".wav,.mp3,.m4a,.ogg,.webm,.flac,audio/*"
              data-testid="audio-file-input"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleFile(f);
                e.target.value = '';
              }}
            />
            <Upload className="mx-auto h-5 w-5 text-violet-500 mb-2" />
            <div className="text-xs font-medium text-slate-800 dark:text-slate-200">
              {decodingAudio
                ? 'Decoding audio in browser...'
                : 'Drop WAV, MP3, M4A, OGG, or WebM audio here'}
            </div>
            <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
              Browser-decoded to PCM WAV · resampled to 22,050 Hz mono · 40 MFCCs
            </div>
          </div>

          {/* Built-in Test Clips Selector */}
          <div className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700 dark:text-slate-300">
                Sample Clips ({testFiles.length})
              </span>
              <span className="text-[11px] text-slate-400">Click to inspect & classify</span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5 max-h-40 overflow-y-auto pr-1">
              {testFiles.map((tf) => {
                const selected = activeSample?.relativePath === tf.relativePath;
                return (
                  <button
                    key={tf.relativePath}
                    type="button"
                    data-test-clip={tf.fileName}
                    onClick={() => onPredictFile(tf.relativePath)}
                    disabled={predicting}
                    className={`truncate rounded-lg border px-2.5 py-1.5 text-left font-mono text-[11px] transition-colors ${
                      selected
                        ? 'border-violet-500 bg-violet-600/15 text-violet-700 dark:text-violet-300 font-semibold'
                        : 'border-slate-200 dark:border-white/[0.08] text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.05]'
                    }`}
                    title={`${tf.fileName} (${(tf.sizeBytes / 1024).toFixed(1)} KB)`}
                  >
                    {tf.fileName}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Classification Result & Class Probabilities */}
        <div className="xl:col-span-7 rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-5">
          {activePrediction && activeSample ? (
            <>
              <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-100 dark:border-white/[0.06] pb-4">
                <div>
                  <div className="text-xs font-medium text-slate-500 dark:text-slate-400">
                    Predicted Class · <span className="font-mono">{activeSample.fileName}</span>
                  </div>
                  <div
                    data-testid="studio-predicted-class"
                    className="mt-1 font-display text-3xl font-bold text-slate-900 dark:text-white"
                  >
                    {activePrediction.predictedClass}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xs text-slate-500 dark:text-slate-400">Softmax Confidence</div>
                  <div
                    data-testid="studio-confidence"
                    className="font-mono text-3xl font-bold tabular-nums text-violet-600 dark:text-violet-400"
                  >
                    {(activePrediction.confidence * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              {/* Audio Playback & Properties */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg bg-slate-50 dark:bg-[#0D1017] px-3.5 py-2.5 border border-slate-200 dark:border-white/[0.06]">
                <div className="flex items-center gap-3">
                  <button
                    type="button"
                    onClick={togglePlayback}
                    disabled={!activeAudioUrl}
                    aria-label={isPlaying ? 'Pause audio' : 'Play audio'}
                    className="flex h-8 w-8 items-center justify-center rounded-lg bg-blue-600 text-white hover:bg-blue-500 disabled:opacity-40"
                  >
                    {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5 ml-0.5" />}
                  </button>
                  <div className="font-mono text-xs tabular-nums text-slate-600 dark:text-slate-300">
                    {currentTime.toFixed(2)}s / {activeSample.properties.durationSeconds.toFixed(2)}s
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
                  <span>{activeSample.properties.sampleRate} Hz</span>
                  <span>{activeSample.properties.numChannels} ch</span>
                  <span>{activeSample.properties.bitDepth}-bit PCM</span>
                  <span>RMS {activeSample.properties.rmsEnergy.toFixed(3)}</span>
                </div>

                {activeAudioUrl && (
                  <audio
                    ref={audioRef}
                    src={activeAudioUrl}
                    onPlay={() => setIsPlaying(true)}
                    onPause={() => setIsPlaying(false)}
                    onEnded={() => {
                      setIsPlaying(false);
                      setCurrentTime(0);
                    }}
                    onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                    className="hidden"
                  />
                )}
              </div>

              {/* Class Probability Comparison */}
              <div className="space-y-2.5">
                <div className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Class Probability Distribution
                </div>
                {activePrediction.probabilities.map((prob, idx) => {
                  const pct = prob.probability * 100;
                  return (
                    <div key={prob.className} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span
                          className={
                            idx === 0
                              ? 'font-semibold text-slate-900 dark:text-slate-100'
                              : 'text-slate-600 dark:text-slate-400'
                          }
                        >
                          {prob.className}
                        </span>
                        <span className="font-mono tabular-nums text-slate-600 dark:text-slate-300">
                          {pct.toFixed(2)}%
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-white/[0.06]">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            idx === 0
                              ? 'bg-gradient-to-r from-violet-600 to-blue-500'
                              : 'bg-slate-400/50 dark:bg-slate-600/70'
                          }`}
                          style={{ width: `${Math.max(1.5, pct)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          ) : (
            <div className="flex h-64 flex-col items-center justify-center text-center space-y-2">
              <AudioLines className="h-7 w-7 text-slate-400" />
              <div className="text-sm font-medium text-slate-700 dark:text-slate-200">
                Select a sample clip, upload a WAV file, or record via microphone
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                The studio extracts 40-band MFCC features and visualizes the full acoustic profile.
              </p>
            </div>
          )}
        </div>
      </section>

      {/* Real-Time Live Audio Stream Classifier */}
      <LiveStreamClassifier
        datasetId={datasetId}
        datasetLabel={
          datasetLabel ??
          (datasetId === 'datasetM2'
            ? 'Touch Gestures'
            : datasetId === 'dataset'
              ? 'App Categories'
              : datasetId)
        }
        modelVersionKey={modelVersionKey ?? ''}
        onSaveSnapshotToStudio={onPredictWavBase64}
      />

      {/* Deep DSP Visualizations */}
      {activeSample && (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          {/* Interactive Zoomable Waveform + Normalization Preview */}
          <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                  Zoomable Waveform & Normalization Preview
                </h3>
                <p className="text-xs text-slate-500 dark:text-slate-400 font-mono">
                  Raw [{activeSample.properties.originalMin}, {activeSample.properties.originalMax}] → Norm [
                  {activeSample.properties.normalizedMin.toFixed(3)},{' '}
                  {activeSample.properties.normalizedMax.toFixed(3)}]
                </p>
              </div>
              <label className="inline-flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={showNormalized}
                  onChange={(e) => setShowNormalized(e.target.checked)}
                  className="rounded accent-violet-600"
                />
                <span>Peak-Normalized Gain ({normalizationScale.toFixed(1)}x)</span>
              </label>
            </div>
            <WaveformZoomChart
              envelope={activeSample.waveformEnvelope}
              durationSeconds={activeSample.properties.durationSeconds}
              currentTimeSeconds={currentTime}
              onSeek={(sec) => {
                if (audioRef.current) {
                  audioRef.current.currentTime = sec;
                  setCurrentTime(sec);
                }
              }}
              normalizationScale={normalizationScale}
              showNormalizedOverlay={showNormalized}
            />
          </div>

          {/* Log-Mel Spectrogram */}
          <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Log-Mel Spectrogram
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                STFT power mapped across 128 Mel filters (22,050 Hz, 2048 FFT, 512 hop)
              </p>
            </div>
            <SpectrogramCanvas
              spectrogram={activeSample.spectrogram}
              durationSeconds={activeSample.properties.durationSeconds}
            />
          </div>

          {/* Frame-by-Frame MFCC Heatmap */}
          <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                40-Band MFCC Frame Heatmap
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Temporal cepstral evolution before mean pooling
              </p>
            </div>
            <MfccHeatmapCanvas heatmap={activeSample.mfccHeatmap} />
          </div>

          {/* Mean 40-MFCC Feature Vector */}
          <div className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-3">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
                Mean 40-MFCC Input Vector
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Exact 40 features passed into the Sequential MLP input layer
              </p>
            </div>
            <MfccMeanBarChart mfcc={activeSample.mfcc} />
          </div>
        </section>
      )}

      {/* Audio Explainability: Clip MFCC Profile vs Class Centroids */}
      {activeSample && activePrediction?.explainability && (
        <section
          data-testid="centroid-explainability-panel"
          className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-violet-500" />
                <span>MFCC Explainability · Clip vs Class Centroids</span>
              </h3>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Comparing <span className="font-mono">{activeSample.fileName}</span> against learned{' '}
                <span className="font-semibold text-violet-600 dark:text-violet-400">
                  {activePrediction.explainability.predictedClass}
                </span>{' '}
                {activePrediction.explainability.runnerUpClass ? (
                  <>
                    and runner-up{' '}
                    <span className="font-semibold text-amber-600 dark:text-amber-400">
                      {activePrediction.explainability.runnerUpClass}
                    </span>{' '}
                    spectral centroids
                  </>
                ) : (
                  'spectral centroid'
                )}
              </p>
            </div>
            <label className="inline-flex items-center gap-2 text-xs text-slate-600 dark:text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={excludeDcBand}
                onChange={(e) => setExcludeDcBand(e.target.checked)}
                className="rounded accent-violet-600"
              />
              <span>Zoom MFCC[1..39] (Hide DC Energy Band 0)</span>
            </label>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
            <div className="xl:col-span-7 space-y-2">
              <MfccCentroidOverlayChart
                clipMfcc={activeSample.mfcc}
                predictedCentroid={activePrediction.explainability.predictedCentroidMfcc}
                runnerUpCentroid={activePrediction.explainability.runnerUpCentroidMfcc}
                predictedClass={activePrediction.explainability.predictedClass}
                runnerUpClass={activePrediction.explainability.runnerUpClass}
                excludeDc={excludeDcBand}
              />
              <div className="flex flex-wrap items-center gap-4 text-[11px] text-slate-500 dark:text-slate-400">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-4 rounded-xs bg-blue-500" />
                  <span>Clip MFCC</span>
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-4 rounded-xs bg-violet-500" />
                  <span>Predicted Centroid ({activePrediction.explainability.predictedClass})</span>
                </span>
                {activePrediction.explainability.runnerUpClass && (
                  <span className="inline-flex items-center gap-1.5">
                    <span className="h-0.5 w-4 border-t-2 border-dashed border-amber-500" />
                    <span>Runner-Up Centroid ({activePrediction.explainability.runnerUpClass})</span>
                  </span>
                )}
              </div>
            </div>

            <div className="xl:col-span-5 space-y-3">
              <div className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                Standardized Centroid Proximity
              </div>
              <div className="space-y-1.5">
                {activePrediction.explainability.centroidDistances.map((cd) => {
                  const isPredicted = cd.className === activePrediction.explainability?.predictedClass;
                  return (
                    <div
                      key={cd.className}
                      className={`flex items-center justify-between rounded-lg border px-3 py-1.5 text-xs ${
                        isPredicted
                          ? 'border-violet-500/40 bg-violet-500/10 text-slate-900 dark:text-slate-100 font-semibold'
                          : 'border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] text-slate-600 dark:text-slate-300'
                      }`}
                    >
                      <span>{cd.className}</span>
                      <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
                        <span title="Cosine similarity in standardized MFCC space">
                          cos {cd.cosineSimilarity.toFixed(3)}
                        </span>
                        <span className="text-slate-400">|</span>
                        <span title="Euclidean L2 distance in standardized MFCC space">
                          L2 {cd.standardizedDistance.toFixed(2)}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="grid grid-cols-2 gap-2.5 pt-1">
                <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-2.5 space-y-1.5">
                  <div className="text-[11px] font-semibold text-emerald-700 dark:text-emerald-300">
                    Closest Matching Bands
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {activePrediction.explainability.topMatchingBands.slice(0, 4).map((b) => (
                      <span
                        key={b.bandIndex}
                        title={`Clip ${b.clipValue} vs Centroid ${b.predictedCentroid} (|Δz|=${b.zDiffFromPredicted})`}
                        className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] text-emerald-800 dark:text-emerald-200"
                      >
                        B{b.bandIndex} ({b.zDiffFromPredicted.toFixed(2)}σ)
                      </span>
                    ))}
                  </div>
                </div>
                <div className="rounded-lg border border-amber-500/20 bg-amber-500/5 p-2.5 space-y-1.5">
                  <div className="text-[11px] font-semibold text-amber-700 dark:text-amber-300">
                    Largest Diverging Bands
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {activePrediction.explainability.topDivergingBands.slice(0, 4).map((b) => (
                      <span
                        key={b.bandIndex}
                        title={`Clip ${b.clipValue} vs Centroid ${b.predictedCentroid} (|Δz|=${b.zDiffFromPredicted})`}
                        className="rounded bg-amber-500/15 px-1.5 py-0.5 font-mono text-[10px] text-amber-800 dark:text-amber-200"
                      >
                        B{b.bandIndex} ({b.zDiffFromPredicted.toFixed(2)}σ)
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Batch Audio Evaluation */}
      <section
        data-testid="batch-eval-panel"
        className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <Layers className="h-4 w-4 text-blue-500" />
              <span>Batch Audio Evaluation</span>
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Run multi-file inference across uploaded WAV/MP3/M4A/OGG/WebM clips or all {testFiles.length} sample clips
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={batchFileInputRef}
              type="file"
              multiple
              accept=".wav,.mp3,.m4a,.ogg,.webm,.flac,audio/*"
              data-testid="batch-file-input"
              className="hidden"
              onChange={(e) => {
                void handleBatchFilesSelected(e.target.files);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => batchFileInputRef.current?.click()}
              disabled={batchLoading}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#181C26] px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-violet-500/50 disabled:opacity-50"
            >
              <FolderUp className="h-3.5 w-3.5 text-violet-500" />
              <span>Upload Batch Files</span>
            </button>

            <button
              type="button"
              data-testid="evaluate-sample-clips-btn"
              onClick={() => void handleEvaluateSampleClips()}
              disabled={batchLoading || testFiles.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              <span>{batchLoading ? 'Evaluating...' : `Evaluate All ${testFiles.length} Sample Clips`}</span>
            </button>

            {batchResult && (
              <>
                <button
                  type="button"
                  onClick={handleExportBatchCsv}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-white/[0.1] px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>CSV</span>
                </button>
                <button
                  type="button"
                  onClick={handleExportBatchJson}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-white/[0.1] px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>JSON</span>
                </button>
              </>
            )}
          </div>
        </div>

        {batchError && (
          <div className="rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
            {batchError}
          </div>
        )}

        {batchResult && (
          <div className="space-y-3">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] p-3">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Clips Evaluated</div>
                <div className="mt-0.5 font-mono text-base font-bold tabular-nums text-slate-900 dark:text-slate-100">
                  {batchResult.succeeded} / {batchResult.totalItems}
                </div>
              </div>
              <div className="rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] p-3">
                <div className="text-[11px] text-slate-500 dark:text-slate-400">Avg Confidence</div>
                <div className="mt-0.5 font-mono text-base font-bold tabular-nums text-violet-600 dark:text-violet-400">
                  {(batchResult.avgConfidence * 100).toFixed(1)}%
                </div>
              </div>
              <div className="col-span-2 rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] p-3">
                <div className="text-[11px] text-slate-500 dark:text-slate-400 mb-1">Predicted Class Breakdown</div>
                <div className="flex flex-wrap gap-1.5">
                  {batchResult.classCounts.map((c) => (
                    <span
                      key={c.className}
                      className="rounded border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] px-2 py-0.5 font-mono text-[11px] text-slate-700 dark:text-slate-200"
                    >
                      {c.className}: {c.count}
                    </span>
                  ))}
                </div>
              </div>
            </div>

            <div className="overflow-x-auto max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500 dark:text-slate-400">
                    <th className="py-2 pr-3 font-medium">File</th>
                    <th className="py-2 px-2 font-medium">Predicted Class</th>
                    <th className="py-2 px-2 font-medium text-right">Confidence</th>
                    <th className="py-2 px-2 font-medium text-right">Margin</th>
                    <th className="py-2 px-2 font-medium">Closest Centroid</th>
                    <th className="py-2 px-2 font-medium text-right">Duration</th>
                    <th className="py-2 pl-2 font-medium text-right">Inspect</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05]">
                  {batchResult.results.map((row, idx) => (
                    <tr key={`${row.fileName}-${idx}`}>
                      <td className="py-2 pr-3 font-mono text-slate-800 dark:text-slate-200">{row.fileName}</td>
                      <td className="py-2 px-2 font-semibold text-violet-600 dark:text-violet-400">
                        {row.ok ? row.predictedClass : <span className="text-red-500">{row.error}</span>}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums">
                        {row.confidence !== undefined ? `${(row.confidence * 100).toFixed(1)}%` : '--'}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-500">
                        {row.margin !== undefined ? `+${(row.margin * 100).toFixed(1)} pts` : '--'}
                      </td>
                      <td className="py-2 px-2 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                        {row.closestCentroidClass
                          ? `${row.closestCentroidClass} (${(row.closestCentroidCosine ?? 0).toFixed(2)})`
                          : '--'}
                      </td>
                      <td className="py-2 px-2 text-right font-mono tabular-nums text-slate-500">
                        {row.durationSeconds !== undefined ? `${row.durationSeconds.toFixed(2)}s` : '--'}
                      </td>
                      <td className="py-2 pl-2 text-right">
                        {row.ok && (
                          <button
                            type="button"
                            onClick={() => {
                              if (row.source === 'dataset') {
                                onPredictFile(row.relativePath);
                              } else {
                                const asset = batchUploadedAssets[row.fileName];
                                if (asset) {
                                  onPredictWavBase64(asset.fileName, asset.wavBase64, asset.previewUrl, 'upload');
                                }
                              }
                            }}
                            className="inline-flex items-center gap-1 rounded border border-slate-200 dark:border-white/[0.1] px-2 py-0.5 text-[11px] text-blue-600 dark:text-blue-400 hover:bg-blue-500/10"
                          >
                            <Eye className="h-3 w-3" />
                            <span>Inspect</span>
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* Prediction History Table */}
      <section className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100">
              Session Prediction History
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Logged real inferences across uploads, microphone recordings, and corpus clips
            </p>
          </div>
          <span className="font-mono text-xs tabular-nums text-slate-400">
            {predictionHistory.length} records
          </span>
        </div>

        {predictionHistory.length === 0 ? (
          <div className="py-6 text-center text-xs text-slate-500 dark:text-slate-400">
            No predictions logged yet for this dataset.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500 dark:text-slate-400">
                  <th className="py-2 pr-3 font-medium">File</th>
                  <th className="py-2 px-3 font-medium">Source</th>
                  <th className="py-2 px-3 font-medium">Predicted Class</th>
                  <th className="py-2 px-3 font-medium text-right">Confidence</th>
                  <th className="py-2 px-3 font-medium text-right">Duration</th>
                  <th className="py-2 pl-3 font-medium text-right">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05]">
                {predictionHistory.slice(0, 10).map((item) => (
                  <tr key={item.id}>
                    <td className="py-2 pr-3 font-mono text-slate-800 dark:text-slate-200">
                      {item.fileName}
                    </td>
                    <td className="py-2 px-3 text-slate-500 dark:text-slate-400">{item.source}</td>
                    <td className="py-2 px-3 font-semibold text-violet-600 dark:text-violet-400">
                      {item.predictedClass}
                    </td>
                    <td className="py-2 px-3 text-right font-mono tabular-nums">
                      {(item.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-500">
                      {item.durationSeconds.toFixed(2)}s
                    </td>
                    <td className="py-2 pl-3 text-right font-mono tabular-nums text-slate-400">
                      {new Date(item.timestamp).toLocaleTimeString([], {
                        hour: '2-digit',
                        minute: '2-digit',
                        second: '2-digit',
                      })}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
