import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Activity, AlertCircle, BookmarkPlus, Radio, Square, Volume2 } from 'lucide-react';
import type { DatasetId, SerializedModelArtifact } from '../../types';
import { fetchModelArtifact } from '../../services/api';
import {
  extractLiveMfcc40,
  resampleTo22k,
  runClientMlpInference,
  type LivePredictionSnapshot,
} from '../../utils/liveAudioClassifier';
import { blobToBase64, encodeFloat32ToWavBlob } from '../../utils/wavRecorder';

interface LiveStreamClassifierProps {
  datasetId: DatasetId;
  datasetLabel: string;
  modelVersionKey: string;
  onSaveSnapshotToStudio: (
    fileName: string,
    wavBase64: string,
    previewUrl: string,
    source: 'microphone'
  ) => void;
}

function spectroColor(t: number): [number, number, number] {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.25) {
    const k = c / 0.25;
    return [Math.round(13 + k * 42), Math.round(16 + k * 20), Math.round(23 + k * 102)];
  }
  if (c < 0.55) {
    const k = (c - 0.25) / 0.3;
    return [Math.round(55 + k * 79), Math.round(36 + k * 24), Math.round(125 + k * 112)];
  }
  if (c < 0.82) {
    const k = (c - 0.55) / 0.27;
    return [Math.round(134 - k * 45), Math.round(60 + k * 90), Math.round(237 + k * 18)];
  }
  const k = (c - 0.82) / 0.18;
  return [Math.round(89 + k * 155), Math.round(150 + k * 98), Math.round(255 - k * 10)];
}

export function LiveStreamClassifier({
  datasetId,
  datasetLabel,
  modelVersionKey,
  onSaveSnapshotToStudio,
}: LiveStreamClassifierProps) {
  const [streaming, setStreaming] = useState(false);
  const [loadingWeights, setLoadingWeights] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [rmsThreshold, setRmsThreshold] = useState(0.012);
  const [windowSeconds, setWindowSeconds] = useState(1.5);
  const [liveRms, setLiveRms] = useState(0);
  const [currentPred, setCurrentPred] = useState<LivePredictionSnapshot | null>(null);
  const [ticker, setTicker] = useState<LivePredictionSnapshot[]>([]);
  const [weightsInfo, setWeightsInfo] = useState<{
    classes: number;
    params: number;
    ready: boolean;
  }>({ classes: 0, params: 0, ready: false });

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const artifactRef = useRef<SerializedModelArtifact | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const inferTimerRef = useRef<number | null>(null);
  const ringBufferRef = useRef<Float32Array>(new Float32Array(44100 * 2));
  const ringWriteRef = useRef<number>(0);
  const ringFilledRef = useRef<number>(0);
  const sampleRateRef = useRef<number>(44100);
  const rmsThresholdRef = useRef<number>(rmsThreshold);
  const windowSecondsRef = useRef<number>(windowSeconds);
  const lastWindowRef = useRef<{ samples: Float32Array; sampleRate: number } | null>(null);

  rmsThresholdRef.current = rmsThreshold;
  windowSecondsRef.current = windowSeconds;

  const paintIdleCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = '#0D1017';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    for (let y = 1; y < 4; y++) {
      const py = (canvas.height / 4) * y;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(canvas.width, py);
      ctx.stroke();
    }

    ctx.fillStyle = 'rgba(148,163,184,0.65)';
    ctx.font = '12px ui-monospace, SFMono-Regular, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(
      'Click "Start Live Stream" to enable real-time rolling spectrogram & classification',
      canvas.width / 2,
      canvas.height / 2 + 4
    );
  }, []);

  // Load latest trained weights whenever dataset or retrained model changes
  useEffect(() => {
    let cancelled = false;
    setLoadingWeights(true);
    fetchModelArtifact(datasetId)
      .then((artifact) => {
        if (cancelled) return;
        artifactRef.current = artifact;
        setWeightsInfo({
          classes: artifact.classes.length,
          params: artifact.totalParams,
          ready: true,
        });
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : 'Unable to load trained model weights');
      })
      .finally(() => {
        if (!cancelled) setLoadingWeights(false);
      });
    return () => {
      cancelled = true;
    };
  }, [datasetId, modelVersionKey]);

  useEffect(() => {
    if (!streaming) {
      paintIdleCanvas();
    }
  }, [paintIdleCanvas, streaming]);

  const stopStream = useCallback(async () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (inferTimerRef.current !== null) {
      window.clearInterval(inferTimerRef.current);
      inferTimerRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (analyserRef.current) {
      analyserRef.current.disconnect();
      analyserRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
      await audioCtxRef.current.close().catch(() => undefined);
      audioCtxRef.current = null;
    }
    setStreaming(false);
  }, []);

  useEffect(() => {
    return () => {
      void stopStream();
    };
  }, [stopStream]);

  // Reset prediction readout when dataset switches
  useEffect(() => {
    setCurrentPred(null);
    setTicker([]);
  }, [datasetId]);

  const readLatestWindow = (): Float32Array | null => {
    const cap = ringBufferRef.current.length;
    const desired = Math.min(cap, Math.floor(sampleRateRef.current * windowSecondsRef.current));
    const available = Math.min(ringFilledRef.current, desired);
    if (available < 2048) return null;

    const out = new Float32Array(available);
    const buf = ringBufferRef.current;
    const start = (ringWriteRef.current - available + cap) % cap;
    for (let i = 0; i < available; i++) {
      out[i] = buf[(start + i) % cap];
    }
    return out;
  };

  const startStream = async () => {
    setError(null);
    if (!artifactRef.current) {
      setError('Model weights are still loading. Please wait a moment and try again.');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone streaming is unavailable in this browser environment.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const sr = ctx.sampleRate;
      sampleRateRef.current = sr;
      ringBufferRef.current = new Float32Array(sr * 3);
      ringWriteRef.current = 0;
      ringFilledRef.current = 0;

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.2;

      const processor = ctx.createScriptProcessor(2048, 1, 1);
      processor.onaudioprocess = (event) => {
        const input = event.inputBuffer.getChannelData(0);
        const buf = ringBufferRef.current;
        const cap = buf.length;
        let write = ringWriteRef.current;
        let energy = 0;
        for (let i = 0; i < input.length; i++) {
          const s = input[i];
          buf[write] = s;
          write = (write + 1) % cap;
          energy += s * s;
        }
        ringWriteRef.current = write;
        ringFilledRef.current = Math.min(cap, ringFilledRef.current + input.length);
        setLiveRms(Math.sqrt(energy / Math.max(1, input.length)));
      };

      source.connect(analyser);
      analyser.connect(processor);
      processor.connect(ctx.destination);

      streamRef.current = stream;
      audioCtxRef.current = ctx;
      analyserRef.current = analyser;
      processorRef.current = processor;

      const canvas = canvasRef.current;
      if (canvas) {
        const cctx = canvas.getContext('2d');
        if (cctx) {
          cctx.fillStyle = '#0D1017';
          cctx.fillRect(0, 0, canvas.width, canvas.height);
        }
      }

      const freqBins = new Uint8Array(analyser.frequencyBinCount);
      const drawRollingFrame = () => {
        const c = canvasRef.current;
        const a = analyserRef.current;
        if (!c || !a) return;
        const cctx = c.getContext('2d');
        if (!cctx) return;

        a.getByteFrequencyData(freqBins);
        const w = c.width;
        const h = c.height;
        const shift = 3;

        // Scroll previous spectrogram columns left
        const img = cctx.getImageData(shift, 0, w - shift, h);
        cctx.putImageData(img, 0, 0);

        const colImg = cctx.createImageData(shift, h);
        const data = colImg.data;
        const maxBin = Math.min(freqBins.length, 260);
        for (let y = 0; y < h; y++) {
          const freqRatio = 1 - y / h;
          const binIdx = Math.min(maxBin - 1, Math.floor(Math.pow(freqRatio, 1.5) * maxBin));
          const intensity = freqBins[binIdx] / 255;
          const [r, g, b] = spectroColor(intensity);
          for (let x = 0; x < shift; x++) {
            const idx = (y * shift + x) * 4;
            data[idx] = r;
            data[idx + 1] = g;
            data[idx + 2] = b;
            data[idx + 3] = 255;
          }
        }
        cctx.putImageData(colImg, w - shift, 0);

        rafRef.current = requestAnimationFrame(drawRollingFrame);
      };

      rafRef.current = requestAnimationFrame(drawRollingFrame);

      inferTimerRef.current = window.setInterval(() => {
        const art = artifactRef.current;
        if (!art) return;
        const rawWindow = readLatestWindow();
        if (!rawWindow) return;

        const samples22k = resampleTo22k(rawWindow, sampleRateRef.current);
        const { mfcc, rms } = extractLiveMfcc40(samples22k);
        if (rms < rmsThresholdRef.current) {
          return;
        }
        lastWindowRef.current = { samples: rawWindow, sampleRate: sampleRateRef.current };
        const snap = runClientMlpInference(art, mfcc, rms);
        setCurrentPred(snap);
        setTicker((prev) => [snap, ...prev].slice(0, 6));
      }, 450);

      setStreaming(true);
    } catch (err) {
      await stopStream();
      setError(
        err instanceof Error
          ? `Microphone stream error: ${err.message}`
          : 'Unable to access microphone for live stream classification.'
      );
    }
  };

  const handleCaptureToStudio = async () => {
    const last = lastWindowRef.current;
    if (!last) return;
    const blob = encodeFloat32ToWavBlob(last.samples, last.sampleRate);
    const previewUrl = URL.createObjectURL(blob);
    const wavBase64 = await blobToBase64(blob);
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    onSaveSnapshotToStudio(`live_${stamp}.wav`, wavBase64, previewUrl, 'microphone');
  };

  const signalAboveGate = liveRms >= rmsThreshold;
  const confPct = currentPred ? currentPred.confidence * 100 : 0;

  return (
    <section
      data-testid="live-stream-panel"
      className="rounded-xl border border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] p-5 space-y-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <Radio className={`h-4 w-4 ${streaming ? 'text-emerald-500 animate-pulse' : 'text-violet-500'}`} />
            <span>Real-Time Live Stream Classifier</span>
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            In-browser rolling spectrogram &amp; live 40-MFCC MLP inference ({datasetLabel}
            {weightsInfo.ready ? ` · ${weightsInfo.classes} classes · ${weightsInfo.params.toLocaleString()} params` : ''})
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {lastWindowRef.current && (
            <button
              type="button"
              onClick={() => void handleCaptureToStudio()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-1.5 text-xs font-medium text-blue-600 dark:text-blue-400 hover:bg-blue-500/10"
            >
              <BookmarkPlus className="h-3.5 w-3.5" />
              <span>Inspect Last Window</span>
            </button>
          )}
          <button
            type="button"
            data-testid="live-stream-toggle-btn"
            disabled={loadingWeights}
            onClick={() => (streaming ? void stopStream() : void startStream())}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition-colors disabled:opacity-50 ${
              streaming
                ? 'bg-red-600 text-white hover:bg-red-500'
                : 'bg-violet-600 text-white hover:bg-violet-500'
            }`}
          >
            {streaming ? (
              <>
                <Square className="h-3.5 w-3.5 fill-current" />
                <span>Stop Live Stream</span>
              </>
            ) : (
              <>
                <Activity className="h-3.5 w-3.5" />
                <span>{loadingWeights ? 'Loading Weights...' : 'Start Live Stream'}</span>
              </>
            )}
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Continuous Rolling Spectrogram */}
        <div className="xl:col-span-7 space-y-3">
          <div className="relative overflow-hidden rounded-xl border border-slate-200 dark:border-white/[0.08] bg-[#0D1017]">
            <canvas
              ref={canvasRef}
              width={640}
              height={180}
              className="block h-44 w-full"
            />
            <div className="pointer-events-none absolute top-2 left-3 flex items-center gap-2 font-mono text-[10px] text-slate-300/90">
              <span>{streaming ? 'LIVE SPECTROGRAM · 22.05 kHz' : 'STANDBY'}</span>
              {streaming && (
                <span className={signalAboveGate ? 'text-emerald-400' : 'text-amber-300'}>
                  {signalAboveGate ? 'SIGNAL ACTIVE' : 'BELOW GATE'}
                </span>
              )}
            </div>
            <div className="pointer-events-none absolute bottom-1.5 right-3 font-mono text-[10px] text-slate-400">
              0 Hz → 5.6 kHz · Rolling 450ms inference
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] px-3 py-2 space-y-1">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-slate-600 dark:text-slate-300 font-medium">
                  <Volume2 className="h-3.5 w-3.5 text-blue-500" />
                  <span>Signal Gate (RMS)</span>
                </span>
                <span className="font-mono tabular-nums text-slate-500">
                  {liveRms.toFixed(3)} / {rmsThreshold.toFixed(3)}
                </span>
              </div>
              <input
                type="range"
                min={0.002}
                max={0.08}
                step={0.002}
                value={rmsThreshold}
                onChange={(e) => setRmsThreshold(Number(e.target.value))}
                className="w-full accent-violet-600"
              />
            </div>

            <div className="rounded-lg border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] px-3 py-2 space-y-1">
              <div className="flex items-center justify-between">
                <span className="text-slate-600 dark:text-slate-300 font-medium">
                  Rolling Analysis Window
                </span>
                <span className="font-mono tabular-nums text-violet-600 dark:text-violet-400 font-semibold">
                  {windowSeconds.toFixed(1)}s
                </span>
              </div>
              <div className="flex gap-1.5 pt-0.5">
                {[1.0, 1.5, 2.0].map((sec) => (
                  <button
                    key={sec}
                    type="button"
                    onClick={() => setWindowSeconds(sec)}
                    className={`flex-1 rounded px-2 py-0.5 font-mono text-[11px] transition-colors ${
                      windowSeconds === sec
                        ? 'bg-violet-600 text-white'
                        : 'border border-slate-200 dark:border-white/[0.1] text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-white/[0.06]'
                    }`}
                  >
                    {sec.toFixed(1)}s
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Live Confidence Meter & Class Probabilities */}
        <div className="xl:col-span-5 flex flex-col justify-between gap-3 rounded-xl border border-slate-200 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] p-4">
          <div className="space-y-2.5">
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                  Live Prediction
                </div>
                <div
                  data-testid="live-predicted-class"
                  className="font-display text-2xl font-bold text-slate-900 dark:text-white"
                >
                  {currentPred ? currentPred.predictedClass : streaming ? 'Listening...' : 'Idle'}
                </div>
              </div>
              <div className="text-right">
                <div className="text-[11px] text-slate-400">Confidence</div>
                <div
                  data-testid="live-confidence-meter"
                  className="font-mono text-2xl font-bold tabular-nums text-violet-600 dark:text-violet-400"
                >
                  {currentPred ? `${confPct.toFixed(1)}%` : '--'}
                </div>
              </div>
            </div>

            {/* Confidence Meter Gauge */}
            <div className="space-y-1">
              <div className="h-3 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-white/[0.08]">
                <div
                  className={`h-full rounded-full transition-all duration-200 ${
                    confPct >= 75
                      ? 'bg-gradient-to-r from-violet-600 to-emerald-500'
                      : confPct >= 50
                        ? 'bg-gradient-to-r from-blue-600 to-violet-500'
                        : 'bg-amber-500'
                  }`}
                  style={{ width: `${currentPred ? Math.max(4, confPct) : 0}%` }}
                />
              </div>
              <div className="flex justify-between font-mono text-[10px] text-slate-400">
                <span>0%</span>
                <span>
                  {currentPred?.runnerUpClass
                    ? `Margin +${(currentPred.margin * 100).toFixed(1)} pts vs ${currentPred.runnerUpClass}`
                    : 'Waiting for audio above RMS gate'}
                </span>
                <span>100%</span>
              </div>
            </div>

            {/* Live Class Probability Bars */}
            {currentPred && (
              <div className="space-y-1.5 pt-1">
                {currentPred.probabilities.slice(0, 5).map((p, idx) => (
                  <div key={p.className} className="space-y-0.5">
                    <div className="flex justify-between text-[11px]">
                      <span className={idx === 0 ? 'font-semibold text-slate-900 dark:text-slate-100' : 'text-slate-500 dark:text-slate-400'}>
                        {p.className}
                      </span>
                      <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                        {(p.probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-white/[0.06]">
                      <div
                        className={`h-full rounded-full transition-all duration-150 ${
                          idx === 0 ? 'bg-violet-500' : 'bg-blue-500/45'
                        }`}
                        style={{ width: `${Math.max(1.5, p.probability * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Live Detections Ticker */}
          {ticker.length > 0 && (
            <div className="border-t border-slate-200 dark:border-white/[0.06] pt-2 space-y-1">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Recent Stream Detections
              </div>
              <div className="flex flex-wrap gap-1.5">
                {ticker.map((t, idx) => (
                  <span
                    key={`${t.timestamp}-${idx}`}
                    className={`rounded border px-2 py-0.5 font-mono text-[10px] tabular-nums ${
                      idx === 0
                        ? 'border-violet-500/40 bg-violet-500/15 text-violet-700 dark:text-violet-300 font-semibold'
                        : 'border-slate-200 dark:border-white/[0.08] bg-white dark:bg-[#12151C] text-slate-600 dark:text-slate-400'
                    }`}
                  >
                    {t.predictedClass} {(t.confidence * 100).toFixed(0)}%
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
