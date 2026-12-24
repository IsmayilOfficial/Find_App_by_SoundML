import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  AudioLines,
  Mic,
  Pause,
  Play,
  Square,
  Upload,
} from 'lucide-react';
import type {
  DatasetId,
  InspectedSample,
  PredictionHistoryEntry,
  PredictionResult,
  TestFileEntry,
} from '../types';
import { useAudioRecorder } from '../hooks/useAudioRecorder';
import { blobToBase64, decodeAnyAudioFileToWavBlob } from '../utils/wavRecorder';
import { WaveformZoomChart } from '../components/charts/WaveformZoomChart';
import { SpectrogramCanvas } from '../components/charts/SpectrogramCanvas';
import { MfccHeatmapCanvas } from '../components/charts/MfccHeatmapCanvas';
import { MfccMeanBarChart } from '../components/charts/TrainingCharts';

interface AudioStudioViewProps {
  datasetId: DatasetId;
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
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const recorder = useAudioRecorder();

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
  }, [activeAudioUrl]);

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
                Target model: {datasetId === 'datasetM2' ? 'Touch Gestures MLP' : 'App Categories MLP'}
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
