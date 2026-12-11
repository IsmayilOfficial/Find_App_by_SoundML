import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AudioLines,
  Brain,
  Database,
  FileAudio,
  Layers,
  Mic,
  Play,
  RefreshCw,
  Square,
  Upload,
} from 'lucide-react';
import { MfccChart, TrainingCurveChart, WaveformChart } from './components/Charts';
import type {
  DatasetId,
  DatasetOverview,
  InspectedSample,
  PredictionResult,
  TestFileEntry,
} from './types';
import { blobToBase64, encodeFloat32ToWavBlob } from './utils/wavRecorder';

type ActiveTab = 'predict' | 'model' | 'dataset';

export function App() {
  const [datasetId, setDatasetId] = useState<DatasetId>('datasetM2');
  const [activeTab, setActiveTab] = useState<ActiveTab>('predict');
  const [overview, setOverview] = useState<DatasetOverview | null>(null);
  const [testFiles, setTestFiles] = useState<TestFileEntry[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('whatsappTest.wav');
  const [uploadedAudioUrl, setUploadedAudioUrl] = useState<string | null>(null);
  const [inspected, setInspected] = useState<InspectedSample | null>(null);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);

  const [loadingDataset, setLoadingDataset] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const [training, setTraining] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Retrain hyperparameters
  const [epochsInput, setEpochsInput] = useState<number>(120);
  const [batchSizeInput, setBatchSizeInput] = useState<number>(32);
  const [lrInput, setLrInput] = useState<number>(0.0025);

  // Dataset table filters
  const [classFilter, setClassFilter] = useState<string>('ALL');
  const [searchTerm, setSearchTerm] = useState<string>('');

  // Mic recording state
  const [recording, setRecording] = useState(false);
  const recorderRef = useRef<{
    stream: MediaStream;
    context: AudioContext;
    processor: ScriptProcessorNode;
    chunks: Float32Array[];
  } | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Load standalone test files once
  useEffect(() => {
    fetch('/api/test-files')
      .then((res) => res.json())
      .then((data) => {
        if (Array.isArray(data.files)) {
          setTestFiles(data.files);
        }
      })
      .catch((err) => setErrorMsg(err.message));
  }, []);

  // Load dataset overview & default model when datasetId changes
  useEffect(() => {
    let cancelled = false;
    setLoadingDataset(true);
    setErrorMsg(null);
    setClassFilter('ALL');
    setSearchTerm('');

    fetch(`/api/datasets/${datasetId}`)
      .then(async (res) => {
        const json = await res.json();
        if (!res.ok) throw new Error(json.error || 'Failed to load dataset');
        return json as DatasetOverview;
      })
      .then((data) => {
        if (cancelled) return;
        setOverview(data);
        setEpochsInput(data.model.epochsTrained);
        const defaultFile = datasetId === 'datasetM2' ? 'whatsappTest.wav' : 'alibaba4.wav';
        setSelectedPath(defaultFile);
        setUploadedAudioUrl(null);
        return runPredictFile(datasetId, defaultFile);
      })
      .catch((err) => {
        if (!cancelled) setErrorMsg(err instanceof Error ? err.message : 'Error loading dataset');
      })
      .finally(() => {
        if (!cancelled) setLoadingDataset(false);
      });

    return () => {
      cancelled = true;
    };
  }, [datasetId]);

  async function runPredictFile(targetDataset: DatasetId, relPath: string) {
    setPredicting(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ datasetId: targetDataset, filePath: relPath }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Prediction failed');
      setInspected(data.sample);
      setPrediction(data.prediction);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Prediction failed');
    } finally {
      setPredicting(false);
    }
  }

  async function runPredictWavBlob(fileName: string, blob: Blob) {
    setPredicting(true);
    setErrorMsg(null);
    try {
      const wavBase64 = await blobToBase64(blob);
      const localUrl = URL.createObjectURL(blob);
      setUploadedAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return localUrl;
      });
      setSelectedPath('');

      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ datasetId, wavBase64, fileName }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Prediction failed');
      setInspected(data.sample);
      setPrediction(data.prediction);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to classify audio');
    } finally {
      setPredicting(false);
    }
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    await runPredictWavBlob(file.name, file);
    e.target.value = '';
  }

  async function startRecording() {
    setErrorMsg(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const context = new AudioContext();
      const source = context.createMediaStreamSource(stream);
      const processor = context.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];

      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(input));
      };

      source.connect(processor);
      processor.connect(context.destination);

      recorderRef.current = { stream, context, processor, chunks };
      setRecording(true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Microphone access denied');
    }
  }

  async function stopRecording() {
    const rec = recorderRef.current;
    if (!rec) return;
    recorderRef.current = null;
    setRecording(false);

    rec.processor.disconnect();
    rec.stream.getTracks().forEach((t) => t.stop());
    const sampleRate = rec.context.sampleRate;
    await rec.context.close();

    const totalLen = rec.chunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const chunk of rec.chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    const wavBlob = encodeFloat32ToWavBlob(merged, sampleRate);
    await runPredictWavBlob('mic-recording.wav', wavBlob);
  }

  async function handleRetrain(e: React.FormEvent) {
    e.preventDefault();
    setTraining(true);
    setErrorMsg(null);
    try {
      const res = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          datasetId,
          epochs: epochsInput,
          batchSize: batchSizeInput,
          learningRate: lrInput,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Training failed');
      setOverview((prev) => (prev ? { ...prev, model: data.model } : prev));
      if (selectedPath) {
        await runPredictFile(datasetId, selectedPath);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Training failed');
    } finally {
      setTraining(false);
    }
  }

  const audioPlayerSrc = useMemo(() => {
    if (uploadedAudioUrl) return uploadedAudioUrl;
    if (selectedPath) return `/api/audio?path=${encodeURIComponent(selectedPath)}`;
    return '';
  }, [uploadedAudioUrl, selectedPath]);

  const filteredRows = useMemo(() => {
    if (!overview) return [];
    return overview.rows.filter((row) => {
      if (classFilter !== 'ALL' && row.className !== classFilter) return false;
      if (searchTerm.trim()) {
        const q = searchTerm.toLowerCase();
        return (
          row.sliceFileName.toLowerCase().includes(q) ||
          row.className.toLowerCase().includes(q) ||
          `fold${row.fold}`.includes(q)
        );
      }
      return true;
    });
  }, [overview, classFilter, searchTerm]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-4 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400 ring-1 ring-sky-500/30">
              <AudioLines className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">Find App by Sound ML</h1>
              <p className="text-xs text-slate-400">
                40-Band MFCC Feature Extraction &amp; Sequential MLP Audio Classifier
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-slate-400">Model Dataset:</span>
            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-1">
              <button
                type="button"
                onClick={() => setDatasetId('datasetM2')}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  datasetId === 'datasetM2'
                    ? 'bg-sky-500 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                Touch Gestures (datasetM2.csv)
              </button>
              <button
                type="button"
                onClick={() => setDatasetId('dataset')}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  datasetId === 'dataset'
                    ? 'bg-sky-500 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                App Categories (dataset.csv)
              </button>
            </div>
          </div>
        </div>

        <div className="mx-auto flex max-w-7xl gap-1 px-4 sm:px-6">
          <button
            type="button"
            onClick={() => setActiveTab('predict')}
            className={`flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
              activeTab === 'predict'
                ? 'border-sky-400 text-sky-400'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            <Activity className="h-4 w-4" />
            Sound Predictor
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('model')}
            className={`flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
              activeTab === 'model'
                ? 'border-sky-400 text-sky-400'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            <Brain className="h-4 w-4" />
            MLP Architecture &amp; Training
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('dataset')}
            className={`flex items-center gap-2 border-b-2 px-4 py-2.5 text-sm font-medium transition ${
              activeTab === 'dataset'
                ? 'border-sky-400 text-sky-400'
                : 'border-transparent text-slate-400 hover:text-slate-200'
            }`}
          >
            <Database className="h-4 w-4" />
            Dataset &amp; Preprocessing
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {errorMsg && (
          <div className="mb-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {errorMsg}
          </div>
        )}

        {loadingDataset && !overview ? (
          <div className="flex h-64 items-center justify-center rounded-xl border border-slate-800 bg-slate-900/40">
            <div className="flex items-center gap-3 text-sm text-slate-300">
              <RefreshCw className="h-4 w-4 animate-spin text-sky-400" />
              Extracting 40-MFCC features and training MLP model...
            </div>
          </div>
        ) : (
          <>
            {activeTab === 'predict' && (
              <div className="grid gap-6 lg:grid-cols-12">
                {/* Left Column: Audio Source & Playback */}
                <section className="space-y-4 lg:col-span-5">
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
                    <h2 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                      <FileAudio className="h-4 w-4 text-sky-400" />
                      Audio Input &amp; Test Samples
                    </h2>

                    <div className="mb-4 flex flex-wrap gap-2">
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".wav,audio/wav"
                        onChange={handleFileUpload}
                        className="hidden"
                      />
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-100 transition hover:bg-slate-700"
                      >
                        <Upload className="h-3.5 w-3.5 text-sky-400" />
                        Upload .WAV File
                      </button>

                      {!recording ? (
                        <button
                          type="button"
                          onClick={startRecording}
                          className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-medium text-emerald-200 transition hover:bg-emerald-500/25"
                        >
                          <Mic className="h-3.5 w-3.5" />
                          Record Mic Audio
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={stopRecording}
                          className="inline-flex items-center gap-2 rounded-lg border border-rose-500/50 bg-rose-500/20 px-3 py-2 text-xs font-medium text-rose-200 transition hover:bg-rose-500/30"
                        >
                          <Square className="h-3.5 w-3.5 fill-current" />
                          Stop &amp; Classify
                        </button>
                      )}
                    </div>

                    <div className="mb-3">
                      <label className="mb-1.5 block text-xs font-medium text-slate-400">
                        Standalone Audio Clips (dataset/audio/*.wav)
                      </label>
                      <div className="max-h-60 space-y-1 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950 p-2">
                        {testFiles.map((file) => {
                          const isSelected = selectedPath === file.relativePath;
                          return (
                            <button
                              key={file.relativePath}
                              type="button"
                              onClick={() => {
                                setUploadedAudioUrl(null);
                                setSelectedPath(file.relativePath);
                                runPredictFile(datasetId, file.relativePath);
                              }}
                              className={`flex w-full items-center justify-between rounded-md px-2.5 py-1.5 text-left text-xs transition ${
                                isSelected
                                  ? 'bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40'
                                  : 'text-slate-300 hover:bg-slate-800/80'
                              }`}
                            >
                              <span className="truncate font-mono">{file.fileName}</span>
                              <span className="ml-2 shrink-0 text-[11px] text-slate-500">
                                {(file.sizeBytes / 1024).toFixed(0)} KB
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>

                    {audioPlayerSrc && (
                      <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
                        <div className="mb-1.5 flex items-center justify-between text-xs text-slate-400">
                          <span className="font-mono text-slate-200">{inspected?.fileName || selectedPath}</span>
                          <span>WAV Playback</span>
                        </div>
                        <audio controls src={audioPlayerSrc} className="h-9 w-full" />
                      </div>
                    )}
                  </div>

                  {/* WavFileHelper Properties */}
                  {inspected && (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
                      <h3 className="mb-3 text-sm font-semibold text-white">
                        Audio Preprocessing Properties (WavFileHelper)
                      </h3>
                      <div className="grid grid-cols-2 gap-3 text-xs">
                        <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                          <div className="text-slate-400">Channels</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold text-white">
                            {inspected.properties.numChannels} → 1 (mono)
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                          <div className="text-slate-400">Sample Rate</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold text-white">
                            {inspected.properties.sampleRate} → 22050 Hz
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                          <div className="text-slate-400">Bit Depth</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold text-white">
                            {inspected.properties.bitDepth}-bit PCM
                          </div>
                        </div>
                        <div className="rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                          <div className="text-slate-400">Duration</div>
                          <div className="mt-0.5 font-mono text-sm font-semibold text-white">
                            {inspected.properties.durationSeconds.toFixed(2)} s
                          </div>
                        </div>
                        <div className="col-span-2 rounded-lg border border-slate-800 bg-slate-950 p-2.5">
                          <div className="flex justify-between text-slate-400">
                            <span>Original PCM Range</span>
                            <span className="font-mono text-slate-200">
                              {inspected.properties.originalMin} to {inspected.properties.originalMax}
                            </span>
                          </div>
                          <div className="mt-1 flex justify-between text-slate-400">
                            <span>Normalized Mono Range</span>
                            <span className="font-mono text-emerald-300">
                              {inspected.properties.normalizedMin} to {inspected.properties.normalizedMax}
                            </span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </section>

                {/* Right Column: Prediction & Signal Visualizations */}
                <section className="space-y-4 lg:col-span-7">
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
                    <div className="mb-4 flex items-center justify-between">
                      <div>
                        <h2 className="text-sm font-semibold text-white">MLP Classification Result</h2>
                        <p className="text-xs text-slate-400">
                          {overview?.csvName} • {overview?.model.classes.length ?? 5} output classes •{' '}
                          {overview ? `${(overview.model.testAccuracy * 100).toFixed(1)}% test accuracy` : ''}
                        </p>
                      </div>
                      {predicting && (
                        <span className="inline-flex items-center gap-1.5 text-xs text-sky-400">
                          <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                          Classifying...
                        </span>
                      )}
                    </div>

                    {prediction && (
                      <div className="space-y-4">
                        <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-sky-500/30 bg-sky-500/10 px-4 py-3.5">
                          <div>
                            <div className="text-xs uppercase tracking-wider text-sky-300/80">
                              Predicted Class
                            </div>
                            <div className="mt-0.5 text-2xl font-bold text-white">
                              {prediction.predictedClass}
                            </div>
                          </div>
                          <div className="text-right">
                            <div className="text-xs text-slate-400">Confidence</div>
                            <div className="font-mono text-xl font-semibold text-sky-300">
                              {(prediction.confidence * 100).toFixed(2)}%
                            </div>
                          </div>
                        </div>

                        <div className="space-y-2.5">
                          {prediction.probabilities.map((item) => {
                            const pct = item.probability * 100;
                            const isTop = item.className === prediction.predictedClass;
                            return (
                              <div key={item.className} className="space-y-1">
                                <div className="flex items-center justify-between text-xs">
                                  <span className={isTop ? 'font-semibold text-white' : 'text-slate-300'}>
                                    {item.className}
                                  </span>
                                  <span className="font-mono text-slate-400">{pct.toFixed(4)}%</span>
                                </div>
                                <div className="h-2.5 overflow-hidden rounded-full bg-slate-800">
                                  <div
                                    className={`h-full rounded-full transition-all duration-300 ${
                                      isTop ? 'bg-sky-400' : 'bg-slate-600'
                                    }`}
                                    style={{ width: `${Math.max(1, pct)}%` }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>

                  {inspected && (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
                      <div>
                        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                          Normalized Mono Audio Waveform (22.05 kHz)
                        </h3>
                        <WaveformChart data={inspected.waveformPreview} />
                      </div>
                      <div>
                        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                          Extracted 40-MFCC Mean Feature Vector
                        </h3>
                        <MfccChart mfcc={inspected.mfcc} />
                      </div>
                    </div>
                  )}
                </section>
              </div>
            )}

            {activeTab === 'model' && overview && (
              <div className="space-y-6">
                {/* Summary KPI Row */}
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                    <div className="text-xs text-slate-400">Training Accuracy</div>
                    <div className="mt-1 font-mono text-2xl font-bold text-sky-400">
                      {(overview.model.trainAccuracy * 100).toFixed(2)}%
                    </div>
                    <div className="mt-1 text-xs text-slate-500">
                      {overview.model.trainSamples} samples (80% split)
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                    <div className="text-xs text-slate-400">Testing Accuracy</div>
                    <div className="mt-1 font-mono text-2xl font-bold text-emerald-400">
                      {(overview.model.testAccuracy * 100).toFixed(2)}%
                    </div>
                    <div className="mt-1 text-xs text-slate-500">
                      {overview.model.testSamples} samples (20% split)
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                    <div className="text-xs text-slate-400">Total Trainable Params</div>
                    <div className="mt-1 font-mono text-2xl font-bold text-white">
                      {overview.model.totalParams.toLocaleString()}
                    </div>
                    <div className="mt-1 text-xs text-slate-500">Sequential 40 → 256 → 256 → 5</div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                    <div className="text-xs text-slate-400">Best Checkpoint Epoch</div>
                    <div className="mt-1 font-mono text-2xl font-bold text-amber-400">
                      {overview.model.bestEpoch} / {overview.model.epochsTrained}
                    </div>
                    <div className="mt-1 text-xs text-slate-500">
                      Trained in {(overview.model.durationMs / 1000).toFixed(2)}s
                    </div>
                  </div>
                </div>

                {/* Training Curves */}
                <div className="grid gap-6 lg:grid-cols-2">
                  <TrainingCurveChart history={overview.model.history} metric="accuracy" />
                  <TrainingCurveChart history={overview.model.history} metric="loss" />
                </div>

                {/* Architecture + Hyperparameters + Confusion Matrix */}
                <div className="grid gap-6 lg:grid-cols-12">
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-6">
                    <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                      <Layers className="h-4 w-4 text-sky-400" />
                      Sequential MLP Architecture Summary
                    </h3>
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-slate-800 text-slate-400">
                            <th className="py-2 pr-3">Layer</th>
                            <th className="py-2 pr-3">Type</th>
                            <th className="py-2 pr-3">Output Shape</th>
                            <th className="py-2 text-right">Params</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/70 font-mono">
                          {overview.model.architecture.map((layer) => (
                            <tr key={layer.name}>
                              <td className="py-2 pr-3 text-slate-200">{layer.name}</td>
                              <td className="py-2 pr-3 text-slate-400">
                                {layer.type}
                                {layer.activation ? ` (${layer.activation})` : ''}
                                {layer.rate ? ` (${layer.rate})` : ''}
                              </td>
                              <td className="py-2 pr-3 text-slate-300">{layer.outputShape}</td>
                              <td className="py-2 text-right text-sky-300">
                                {layer.params.toLocaleString()}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <form onSubmit={handleRetrain} className="mt-5 border-t border-slate-800 pt-4">
                      <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Retrain MLP Classifier
                      </h4>
                      <div className="grid grid-cols-3 gap-3">
                        <label className="text-xs text-slate-300">
                          Epochs
                          <input
                            type="number"
                            min={10}
                            max={350}
                            value={epochsInput}
                            onChange={(e) => setEpochsInput(Number(e.target.value))}
                            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white"
                          />
                        </label>
                        <label className="text-xs text-slate-300">
                          Batch Size
                          <input
                            type="number"
                            min={8}
                            max={64}
                            value={batchSizeInput}
                            onChange={(e) => setBatchSizeInput(Number(e.target.value))}
                            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white"
                          />
                        </label>
                        <label className="text-xs text-slate-300">
                          Adam LR
                          <input
                            type="number"
                            step="0.0005"
                            min={0.0005}
                            max={0.02}
                            value={lrInput}
                            onChange={(e) => setLrInput(Number(e.target.value))}
                            className="mt-1 w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-white"
                          />
                        </label>
                      </div>
                      <button
                        type="submit"
                        disabled={training}
                        className="mt-3 inline-flex items-center gap-2 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:opacity-50"
                      >
                        <RefreshCw className={`h-3.5 w-3.5 ${training ? 'animate-spin' : ''}`} />
                        {training ? 'Training Model...' : 'Retrain MLP Model'}
                      </button>
                    </form>
                  </div>

                  {/* Confusion Matrix & Per-Class Test Metrics */}
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 lg:col-span-6">
                    <h3 className="mb-3 text-sm font-semibold text-white">
                      Test Split Confusion Matrix &amp; Class Accuracy
                    </h3>
                    <div className="overflow-x-auto">
                      <table className="w-full border-collapse text-center text-xs">
                        <thead>
                          <tr>
                            <th className="p-1.5 text-left text-slate-400">Actual \ Pred</th>
                            {overview.model.classes.map((cls) => (
                              <th key={cls} className="p-1.5 font-mono text-slate-300">
                                {cls}
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {overview.model.confusionMatrix.map((row, rIdx) => (
                            <tr key={overview.model.classes[rIdx]} className="border-t border-slate-800">
                              <td className="p-1.5 text-left font-mono text-slate-300">
                                {overview.model.classes[rIdx]}
                              </td>
                              {row.map((count, cIdx) => {
                                const isDiag = rIdx === cIdx;
                                return (
                                  <td
                                    key={cIdx}
                                    className={`p-1.5 font-mono ${
                                      isDiag && count > 0
                                        ? 'bg-emerald-500/20 font-semibold text-emerald-300'
                                        : count > 0
                                          ? 'bg-rose-500/15 text-rose-300'
                                          : 'text-slate-600'
                                    }`}
                                  >
                                    {count}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <div className="mt-5 space-y-2 border-t border-slate-800 pt-4">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                        Per-Class Validation Accuracy
                      </h4>
                      {overview.model.perClassMetrics.map((m) => (
                        <div key={m.className} className="flex items-center justify-between text-xs">
                          <span className="font-mono text-slate-200">{m.className}</span>
                          <span className="font-mono text-slate-400">
                            {m.correct}/{m.total} ({(m.accuracy * 100).toFixed(1)}%)
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}

            {activeTab === 'dataset' && overview && (
              <div className="space-y-6">
                <div className="grid gap-4 sm:grid-cols-3">
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                    <div className="text-xs text-slate-400">Metadata CSV</div>
                    <div className="mt-1 font-mono text-lg font-bold text-white">{overview.csvName}</div>
                    <div className="mt-1 text-xs text-slate-500">{overview.totalRows} indexed records</div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                    <div className="text-xs text-slate-400">Valid Audio Files</div>
                    <div className="mt-1 font-mono text-lg font-bold text-emerald-400">
                      {overview.validFiles}
                    </div>
                    <div className="mt-1 text-xs text-slate-500">
                      {overview.missingFiles} missing in repository
                    </div>
                  </div>
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                    <div className="text-xs text-slate-400">Class Distribution</div>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {overview.classCounts.map((c) => (
                        <span
                          key={c.className}
                          className="rounded border border-slate-700 bg-slate-950 px-2 py-0.5 font-mono text-[11px] text-slate-300"
                        >
                          {c.className}: {c.count}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <select
                        value={classFilter}
                        onChange={(e) => setClassFilter(e.target.value)}
                        className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200"
                      >
                        <option value="ALL">All Classes ({overview.totalRows})</option>
                        {overview.classCounts.map((c) => (
                          <option key={c.className} value={c.className}>
                            {c.className} ({c.count})
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        placeholder="Filter by file or fold..."
                        value={searchTerm}
                        onChange={(e) => setSearchTerm(e.target.value)}
                        className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-200 placeholder:text-slate-500"
                      />
                    </div>
                    <span className="text-xs text-slate-400">
                      Showing {filteredRows.length} of {overview.rows.length} rows
                    </span>
                  </div>

                  <div className="max-h-[460px] overflow-auto rounded-lg border border-slate-800">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-slate-950 text-slate-400">
                        <tr className="border-b border-slate-800">
                          <th className="px-3 py-2.5">#</th>
                          <th className="px-3 py-2.5">Slice File</th>
                          <th className="px-3 py-2.5">Fold</th>
                          <th className="px-3 py-2.5">Class</th>
                          <th className="px-3 py-2.5">fsID</th>
                          <th className="px-3 py-2.5">Status</th>
                          <th className="px-3 py-2.5 text-right">Action</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800/70">
                        {filteredRows.map((row) => (
                          <tr key={row.rowIndex} className="hover:bg-slate-800/40">
                            <td className="px-3 py-2 font-mono text-slate-500">{row.rowIndex}</td>
                            <td className="px-3 py-2 font-mono text-slate-200">{row.sliceFileName}</td>
                            <td className="px-3 py-2 font-mono text-slate-400">fold{row.fold}</td>
                            <td className="px-3 py-2 font-medium text-sky-300">{row.className}</td>
                            <td className="px-3 py-2 font-mono text-slate-400">{row.fsId}</td>
                            <td className="px-3 py-2">
                              {row.exists ? (
                                <span className="text-emerald-400">Available</span>
                              ) : (
                                <span className="text-rose-400">Missing WAV</span>
                              )}
                            </td>
                            <td className="px-3 py-2 text-right">
                              {row.exists && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setUploadedAudioUrl(null);
                                    setSelectedPath(row.relativePath);
                                    setActiveTab('predict');
                                    runPredictFile(datasetId, row.relativePath);
                                  }}
                                  className="inline-flex items-center gap-1 rounded bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-300 hover:bg-sky-500/25"
                                >
                                  <Play className="h-3 w-3" />
                                  Inspect &amp; Predict
                                </button>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}

export default App;
