import React from 'react';
import type { EpochMetric } from '../types';

export const WaveformChart: React.FC<{ data: number[] }> = ({ data }) => {
  if (data.length === 0) {
    return (
      <div className="flex h-36 items-center justify-center rounded-lg border border-slate-800 bg-slate-900/50 text-xs text-slate-500">
        No waveform samples available
      </div>
    );
  }

  const width = 640;
  const height = 140;
  const midY = height / 2;
  const maxAbs = Math.max(0.05, ...data.map((v) => Math.abs(v)));

  const points = data
    .map((val, idx) => {
      const x = (idx / Math.max(1, data.length - 1)) * width;
      const y = midY - (val / maxAbs) * (midY - 12);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-36 w-full overflow-visible">
        <line x1="0" y1={midY} x2={width} y2={midY} stroke="#334155" strokeDasharray="4 4" strokeWidth="1" />
        <polyline fill="none" stroke="#38bdf8" strokeWidth="1.75" points={points} />
      </svg>
    </div>
  );
};

export const MfccChart: React.FC<{ mfcc: number[] }> = ({ mfcc }) => {
  if (mfcc.length === 0) {
    return (
      <div className="flex h-40 items-center justify-center rounded-lg border border-slate-800 bg-slate-900/50 text-xs text-slate-500">
        No MFCC features available
      </div>
    );
  }

  const width = 640;
  const height = 156;
  const padX = 26;
  const padY = 16;
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;

  const minVal = Math.min(0, ...mfcc);
  const maxVal = Math.max(1, ...mfcc);
  const range = Math.max(1e-6, maxVal - minVal);
  const zeroY = padY + ((maxVal - 0) / range) * innerH;
  const barW = innerW / mfcc.length;

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
      <svg viewBox={`0 0 ${width} ${height}`} className="h-40 w-full">
        <line x1={padX} y1={zeroY} x2={width - padX} y2={zeroY} stroke="#475569" strokeWidth="1" />
        {mfcc.map((val, idx) => {
          const x = padX + idx * barW + 1;
          const valY = padY + ((maxVal - val) / range) * innerH;
          const barTop = Math.min(zeroY, valY);
          const barHeight = Math.max(2, Math.abs(zeroY - valY));
          const fill = val >= 0 ? '#34d399' : '#f472b6';
          return (
            <rect key={idx} x={x} y={barTop} width={Math.max(3, barW - 2)} height={barHeight} rx={1.5} fill={fill}>
              <title>{`MFCC[${idx}]: ${val.toFixed(3)}`}</title>
            </rect>
          );
        })}
        <text x={padX} y={11} fontSize="10" fill="#94a3b8">
          max {maxVal.toFixed(1)}
        </text>
        <text x={padX} y={height - 3} fontSize="10" fill="#94a3b8">
          min {minVal.toFixed(1)}
        </text>
        <text x={width - padX - 88} y={height - 3} fontSize="10" fill="#94a3b8">
          40 coefficients
        </text>
      </svg>
    </div>
  );
};

export const TrainingCurveChart: React.FC<{
  history: EpochMetric[];
  metric: 'accuracy' | 'loss';
}> = ({ history, metric }) => {
  if (history.length === 0) return null;

  const width = 520;
  const height = 180;
  const padL = 38;
  const padR = 14;
  const padT = 14;
  const padB = 24;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const trainVals = history.map((h) => (metric === 'accuracy' ? h.accuracy : h.loss));
  const valVals = history.map((h) => (metric === 'accuracy' ? h.valAccuracy : h.valLoss));

  const minVal = metric === 'accuracy' ? 0 : 0;
  const maxVal =
    metric === 'accuracy' ? 1 : Math.max(0.5, ...trainVals, ...valVals) * 1.05;
  const range = Math.max(1e-6, maxVal - minVal);

  const toPolyline = (vals: number[]) =>
    vals
      .map((v, i) => {
        const x = padL + (i / Math.max(1, vals.length - 1)) * innerW;
        const y = padT + ((maxVal - v) / range) * innerH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

  return (
    <div className="rounded-lg border border-slate-800 bg-slate-950 p-3">
      <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
        <span className="font-medium text-slate-200">
          {metric === 'accuracy' ? 'Training vs Validation Accuracy' : 'Training vs Validation Loss'}
        </span>
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-full bg-sky-400" /> Train
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rounded-full bg-amber-400" /> Val
          </span>
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="h-44 w-full">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = padT + t * innerH;
          const labelVal = maxVal - t * range;
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#1e293b" strokeWidth="1" />
              <text x={4} y={y + 3} fontSize="10" fill="#64748b">
                {metric === 'accuracy' ? `${Math.round(labelVal * 100)}%` : labelVal.toFixed(2)}
              </text>
            </g>
          );
        })}
        <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={toPolyline(trainVals)} />
        <polyline fill="none" stroke="#fbbf24" strokeWidth="2" points={toPolyline(valVals)} />
        <text x={padL} y={height - 5} fontSize="10" fill="#64748b">
          Epoch 1
        </text>
        <text x={width - padR - 54} y={height - 5} fontSize="10" fill="#64748b">
          Epoch {history.length}
        </text>
      </svg>
    </div>
  );
};
