import React, { useEffect, useRef, useState } from 'react';
import type { MfccHeatmapData } from '../../types';

interface MfccHeatmapCanvasProps {
  heatmap: MfccHeatmapData;
}

function mfccValToRgb(norm: number): [number, number, number] {
  // Diverging cool-blue (negative) -> dark slate (zero) -> warm violet/magenta (positive)
  const clamped = Math.max(-1, Math.min(1, norm));
  if (clamped < 0) {
    const u = -clamped;
    return [Math.round(18 + (1 - u) * 10), Math.round(28 + u * 130), Math.round(48 + u * 195)];
  }
  const u = clamped;
  return [Math.round(28 + u * 140), Math.round(28 + u * 55), Math.round(48 + u * 200)];
}

export function MfccHeatmapCanvas({ heatmap }: MfccHeatmapCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ frame: number; coeff: number; value: number } | null>(
    null
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const { frames, coefficients, minVal, maxVal, values } = heatmap;
    if (frames === 0 || coefficients === 0) return;

    canvas.width = frames;
    canvas.height = coefficients;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const img = ctx.createImageData(frames, coefficients);
    const maxAbs = Math.max(Math.abs(minVal), Math.abs(maxVal), 1);

    for (let x = 0; x < frames; x++) {
      const row = values[x];
      for (let c = 0; c < coefficients; c++) {
        const y = coefficients - 1 - c;
        const norm = row[c] / maxAbs;
        const [r, g, b] = mfccValToRgb(norm);
        const idx = (y * frames + x) * 4;
        img.data[idx] = r;
        img.data[idx + 1] = g;
        img.data[idx + 2] = b;
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [heatmap]);

  return (
    <div className="space-y-2">
      <div className="flex gap-2">
        <div className="flex flex-col justify-between py-0.5 font-mono text-[10px] text-slate-500 dark:text-slate-400 tabular-nums shrink-0">
          <span>C39</span>
          <span>C20</span>
          <span>C0</span>
        </div>
        <div className="flex-1 overflow-hidden rounded-lg border border-slate-200 dark:border-white/[0.08] bg-[#0E111A]">
          <canvas
            ref={canvasRef}
            className="h-36 w-full block cursor-crosshair"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const fx = Math.min(
                heatmap.frames - 1,
                Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * heatmap.frames))
              );
              const cy = Math.min(
                heatmap.coefficients - 1,
                Math.max(
                  0,
                  heatmap.coefficients -
                    1 -
                    Math.floor(((e.clientY - rect.top) / rect.height) * heatmap.coefficients)
                )
              );
              const val = heatmap.values[fx]?.[cy];
              if (typeof val === 'number') {
                setHoverInfo({ frame: fx + 1, coeff: cy, value: val });
              }
            }}
            onMouseLeave={() => setHoverInfo(null)}
            aria-label="40-band MFCC temporal heatmap"
          />
        </div>
      </div>
      <div className="flex items-center justify-between font-mono text-[10px] text-slate-500 dark:text-slate-400 tabular-nums">
        <span>
          {hoverInfo
            ? `Frame ${hoverInfo.frame}/${heatmap.frames} · MFCC[${hoverInfo.coeff}] = ${hoverInfo.value.toFixed(2)}`
            : `Hover matrix to inspect exact MFCC frame value`}
        </span>
        <span>
          Range: {heatmap.minVal.toFixed(1)} to {heatmap.maxVal.toFixed(1)}
        </span>
      </div>
    </div>
  );
}
