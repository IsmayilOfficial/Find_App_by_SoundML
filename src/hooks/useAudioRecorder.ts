import { useCallback, useEffect, useRef, useState } from 'react';
import { blobToBase64, encodeFloat32ToWavBlob } from '../utils/wavRecorder';

interface RecorderResult {
  wavBase64: string;
  previewUrl: string;
  fileName: string;
}

export function useAudioRecorder() {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [liveAmplitude, setLiveAmplitude] = useState<number[]>([]);
  const [error, setError] = useState<string | null>(null);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);
  const chunksRef = useRef<Float32Array[]>([]);
  const timerRef = useRef<number | null>(null);
  const sampleRateRef = useRef<number>(44100);

  const cleanupResources = useCallback(async () => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (audioCtxRef.current && audioCtxRef.current.state !== 'closed') {
      try {
        await audioCtxRef.current.close();
      } catch {
        // Ignore close errors
      }
      audioCtxRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      void cleanupResources();
    };
  }, [cleanupResources]);

  const startRecording = useCallback(async () => {
    setError(null);
    chunksRef.current = [];
    setLiveAmplitude([]);
    setRecordingSeconds(0);

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('Browser microphone capture is unavailable in this environment.');
      }
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      sampleRateRef.current = ctx.sampleRate;
      const source = ctx.createMediaStreamSource(stream);
      const processor = ctx.createScriptProcessor(4096, 1, 1);

      processor.onaudioprocess = (event) => {
        const channel = event.inputBuffer.getChannelData(0);
        chunksRef.current.push(new Float32Array(channel));
        let peak = 0;
        for (let i = 0; i < channel.length; i += 64) {
          const abs = Math.abs(channel[i]);
          if (abs > peak) peak = abs;
        }
        setLiveAmplitude((prev) => [...prev.slice(-47), Number(peak.toFixed(3))]);
      };

      source.connect(processor);
      processor.connect(ctx.destination);

      streamRef.current = stream;
      audioCtxRef.current = ctx;
      processorRef.current = processor;
      setIsRecording(true);

      const started = Date.now();
      timerRef.current = window.setInterval(() => {
        setRecordingSeconds((Date.now() - started) / 1000);
      }, 100);
    } catch (err) {
      await cleanupResources();
      setIsRecording(false);
      setError(err instanceof Error ? err.message : 'Unable to start microphone recording');
    }
  }, [cleanupResources]);

  const stopRecording = useCallback(async (): Promise<RecorderResult | null> => {
    await cleanupResources();
    setIsRecording(false);

    const chunks = chunksRef.current;
    chunksRef.current = [];
    if (chunks.length === 0) {
      setError('No audio frames captured from microphone.');
      return null;
    }

    const totalLen = chunks.reduce((sum, c) => sum + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    const wavBlob = encodeFloat32ToWavBlob(merged, sampleRateRef.current);
    const previewUrl = URL.createObjectURL(wavBlob);
    const wavBase64 = await blobToBase64(wavBlob);
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);

    return {
      wavBase64,
      previewUrl,
      fileName: `mic_${stamp}.wav`,
    };
  }, [cleanupResources]);

  return {
    isRecording,
    recordingSeconds,
    liveAmplitude,
    error,
    startRecording,
    stopRecording,
    clearError: () => setError(null),
  };
}
