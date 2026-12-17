import React, { useMemo, useState } from 'react';
import { ZoomIn, ZoomOut, RotateCcw } from 'lucide-react';

interface WaveformZoomChartProps {
  envelope: number[];
  durationSeconds: number;
  currentTimeSeconds?: number;
  onSeek?: (seconds: number) => void;
  normalizationScale?: number;
  showNormalizedOverlay?: boolean;
}

export function WaveformZoomChart({
  envelope,
  durationSeconds,
  currentTimeSeconds = 0,
  onSeek,
  normalizationScale = 1,
  showNormalizedOverlay = false,
}: WaveformZoomChartProps) {
  const [zoom, setZoom] = useState<number>(1);
  const [panStartRatio, setPanStartRatio] = useState<number>(0);

  const maxPan = Math.max(0, 1 - 1 / zoom);
  const clampedPan = Math.min(maxPan, Math.max(0, panStartRatio));

  const visibleSlice = useMemo(() => {
    if (envelope.length === 0) return [];
    const startIdx = Math.floor(clampedPan * envelope.length);
    const count = Math.max(12, Math.floor(envelope.length / zoom));
    const endIdx = Math.min(envelope.length, startIdx + count);
    return envelope.slice(startIdx, endIdx);
  }, [clampedPan, envelope, zoom]);

  const startSec = clampedPan * durationSeconds;
  const endSec = Math.min(durationSeconds, startSec + durationSeconds / zoom);

  const playheadPct = useMemo(() => {
    if (durationSeconds <= 0) return -1;
    if (currentTimeSeconds < startSec || currentTimeSeconds > endSec) return -1;
    const span = Math.max(1e-6, endSec - startSec);
    return ((currentTimeSeconds - startSec) / span) * 100;
  }, [currentTimeSeconds, durationSeconds, endSec, startSec]);

  if (envelope.length === 0) {
    return (
      <div className="flex h-36 items-center justify-center text-xs text-slate-400">
        No waveform envelope available
      </div>
    );
  }

  const width = 640;
  const height = 148;
  const midY = height / 2;

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
          Window: {startSec.toFixed(2)}s – {endSec.toFixed(2)}s ({zoom}x)
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(1, z / 2))}
            disabled={zoom <= 1}
            aria-label="Zoom out waveform"
            className="rounded-md border border-slate-200 dark:border-white/[0.1] px-2 py-1 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-40"
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(8, z * 2))}
            disabled={zoom >= 8}
            aria-label="Zoom in waveform"
            className="rounded-md border border-slate-200 dark:border-white/[0.1] px-2 py-1 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-40"
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          {zoom > 1 && (
            <button
              type="button"
              onClick={() => {
                setZoom(1);
                setPanStartRatio(0);
              }}
              aria-label="Reset zoom"
              className="rounded-md border border-slate-200 dark:border-white/[0.1] px-2 py-1 text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      <div className="relative rounded-lg border border-slate-200 dark:border-white/[0.07] bg-slate-50 dark:bg-[#0D1017] p-2">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-36 w-full cursor-pointer"
          onClick={(e) => {
            if (!onSeek || durationSeconds <= 0) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
            onSeek(startSec + ratio * (endSec - startSec));
          }}
        >
          <line
            x1="0"
            y1={midY}
            x2={width}
            y2={midY}
            stroke="currentColor"
            className="text-slate-300 dark:text-slate-700"
            strokeWidth="1"
          />

          {visibleSlice.map((val, idx) => {
            const x = (idx / Math.max(1, visibleSlice.length)) * width;
            const barW = Math.max(1.2, width / visibleSlice.length - 0.5);
            const scaled = showNormalizedOverlay
              ? Math.min(1, Math.abs(val) * normalizationScale)
              : Math.abs(val);
            const amp = Math.max(1.5, scaled * (height * 0.44));
            return (
              <rect
                key={idx}
                x={x}
                y={midY - amp}
                width={barW}
                height={amp * 2}
                rx={0.75}
                fill={showNormalizedOverlay ? '#8B5CF6' : '#3B82F6'}
                fillOpacity={0.85}
              />
            );
          })}

          {playheadPct >= 0 && (
            <line
              x1={(playheadPct / 100) * width}
              y1="0"
              x2={(playheadPct / 100) * width}
              y2={height}
              stroke="#A78BFA"
              strokeWidth="2"
            />
          )}
        </svg>
      </div>

      {zoom > 1 && (
        <div className="flex items-center gap-3 text-xs">
          <span className="text-slate-500 dark:text-slate-400">Pan</span>
          <input
            type="range"
            min={0}
            max={maxPan}
            step={0.01}
            value={clampedPan}
            onChange={(e) => setPanStartRatio(Number(e.target.value))}
            aria-label="Pan zoomed waveform"
            className="w-full accent-violet-500"
          />
        </div>
      )}
    </div>
  );
}
