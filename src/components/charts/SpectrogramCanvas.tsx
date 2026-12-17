import React, { useEffect, useRef } from 'react';
import type { SpectrogramData } from '../../types';

interface SpectrogramCanvasProps {
  spectrogram: SpectrogramData;
  durationSeconds: number;
}

function dbToRgb(t: number): [number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.25) {
    const u = clamped / 0.25;
    return [Math.round(14 + u * 35), Math.round(17 + u * 18), Math.round(32 + u * 85)];
  }
  if (clamped < 0.55) {
    const u = (clamped - 0.25) / 0.3;
    return [Math.round(49 + u * 75), Math.round(35 + u * 25), Math.round(117 + u * 110)];
  }
  if (clamped < 0.82) {
    const u = (clamped - 0.55) / 0.27;
    return [Math.round(124 - u * 68), Math.round(60 + u * 129), Math.round(227 + u * 21)];
  }
  const u = (clamped - 0.82) / 0.18;
  return [Math.round(56 + u * 190), Math.round(189 + u * 55), Math.round(248 - u * 90)];
}

export function SpectrogramCanvas({ spectrogram, durationSeconds }: SpectrogramCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { frames, bins, minDb, maxDb, values } = spectrogram;
    if (frames === 0 || bins === 0) return;

    canvas.width = frames;
    canvas.height = bins;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(frames, bins);
    const span = Math.max(1e-6, maxDb - minDb);

    for (let x = 0; x < frames; x++) {
      const col = values[x];
      for (let b = 0; b < bins; b++) {
        // Flip vertical axis so low frequencies sit at the bottom
        const y = bins - 1 - b;
        const norm = (col[b] - minDb) / span;
        const [r, g, bl] = dbToRgb(norm);
        const offset = (y * frames + x) * 4;
        img.data[offset] = r;
        img.data[offset + 1] = g;
        img.data[offset + 2] = bl;
        img.data[offset + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [spectrogram]);

  return (
    <div className="space-y-2">
      <div className="relative flex gap-2">
        <div className="flex flex-col justify-between py-0.5 font-mono text-[10px] text-slate-500 dark:text-slate-400 tabular-nums shrink-0">
          <span>11.0 kHz</span>
          <span>5.5 kHz</span>
          <span>0 Hz</span>
        </div>
        <div className="flex-1 overflow-hidden rounded-lg border border-slate-200 dark:border-white/[0.08] bg-[#0E111A]">
          <canvas
            ref={canvasRef}
            className="h-36 w-full block"
            style={{ imageRendering: 'auto' }}
            aria-label="Log-Mel audio spectrogram"
          />
        </div>
      </div>
      <div className="flex items-center justify-between font-mono text-[10px] text-slate-500 dark:text-slate-400 tabular-nums">
        <span>0.00s</span>
        <span>
          Dynamic range: {spectrogram.minDb.toFixed(0)} dB to {spectrogram.maxDb.toFixed(0)} dB · {spectrogram.frames} frames × {spectrogram.bins} mel bins
        </span>
        <span>{durationSeconds.toFixed(2)}s</span>
      </div>
    </div>
  );
}
