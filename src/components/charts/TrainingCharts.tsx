import React from 'react';
import type { EpochMetric } from '../../types';

export function MfccMeanBarChart({ mfcc }: { mfcc: number[] }) {
  if (mfcc.length === 0) return null;
  const maxAbs = Math.max(1, ...mfcc.map((v) => Math.abs(v)));
  const width = 460;
  const height = 140;
  const midY = height / 2;
  const barWidth = width / mfcc.length;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="h-36 w-full">
      <line
        x1="0"
        y1={midY}
        x2={width}
        y2={midY}
        stroke="currentColor"
        className="text-slate-300 dark:text-slate-700"
        strokeWidth="1"
      />
      {mfcc.map((val, idx) => {
        const barH = Math.max(2, (Math.abs(val) / maxAbs) * (height * 0.43));
        const y = val >= 0 ? midY - barH : midY;
        return (
          <rect
            key={idx}
            x={idx * barWidth + 1.5}
            y={y}
            width={Math.max(3, barWidth - 3)}
            height={barH}
            rx={1.5}
            fill={val >= 0 ? '#8B5CF6' : '#3B82F6'}
            fillOpacity={0.9}
          >
            <title>{`MFCC[${idx}] = ${val.toFixed(2)}`}</title>
          </rect>
        );
      })}
    </svg>
  );
}

export function TrainingHistorySvgChart({
  history,
  mode,
}: {
  history: EpochMetric[];
  mode: 'accuracy' | 'loss';
}) {
  if (history.length === 0) {
    return (
      <div className="flex h-44 items-center justify-center text-xs text-slate-400">
        Waiting for epoch metrics...
      </div>
    );
  }

  const width = 460;
  const height = 185;
  const padL = 40;
  const padR = 14;
  const padT = 14;
  const padB = 26;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const trainVals = history.map((h) => (mode === 'accuracy' ? h.accuracy : h.loss));
  const valVals = history.map((h) => (mode === 'accuracy' ? h.valAccuracy : h.valLoss));
  const allVals = [...trainVals, ...valVals];
  const minVal = mode === 'accuracy' ? 0 : Math.min(0, ...allVals);
  const maxVal = mode === 'accuracy' ? 1 : Math.max(1.2, ...allVals) * 1.08;
  const span = Math.max(1e-6, maxVal - minVal);

  const toPoints = (vals: number[]) =>
    vals
      .map((v, idx) => {
        const x = padL + (idx / Math.max(1, vals.length - 1)) * innerW;
        const y = padT + (1 - (v - minVal) / span) * innerH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="h-48 w-full">
      {ticks.map((t) => {
        const y = padT + (1 - t) * innerH;
        const label =
          mode === 'accuracy' ? `${Math.round(t * 100)}%` : (minVal + t * span).toFixed(1);
        return (
          <g key={t}>
            <line
              x1={padL}
              y1={y}
              x2={width - padR}
              y2={y}
              stroke="currentColor"
              className="text-slate-200 dark:text-white/[0.07]"
              strokeWidth="1"
            />
            <text
              x={padL - 6}
              y={y + 3}
              textAnchor="end"
              className="fill-slate-400 dark:fill-slate-500 font-mono text-[9px]"
            >
              {label}
            </text>
          </g>
        );
      })}

      <polyline
        fill="none"
        stroke="#3B82F6"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={toPoints(trainVals)}
      />
      <polyline
        fill="none"
        stroke="#8B5CF6"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={toPoints(valVals)}
      />

      <text
        x={padL}
        y={height - 6}
        className="fill-slate-400 dark:fill-slate-500 font-mono text-[9px]"
      >
        Epoch 1
      </text>
      <text
        x={width - padR}
        y={height - 6}
        textAnchor="end"
        className="fill-slate-400 dark:fill-slate-500 font-mono text-[9px]"
      >
        Epoch {history[history.length - 1].epoch}
      </text>
    </svg>
  );
}

export function ClassDistributionBars({
  counts,
}: {
  counts: Array<{ className: string; count: number; percentage?: number }>;
}) {
  const max = Math.max(1, ...counts.map((c) => c.count));
  const total = counts.reduce((sum, c) => sum + c.count, 0);

  return (
    <div className="space-y-3">
      {counts.map((item) => {
        const pct = item.percentage ?? (total > 0 ? Number(((item.count / total) * 100).toFixed(1)) : 0);
        const widthPct = Math.max(4, (item.count / max) * 100);
        return (
          <div key={item.className} className="space-y-1">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-700 dark:text-slate-200">{item.className}</span>
              <span className="font-mono tabular-nums text-slate-500 dark:text-slate-400">
                {item.count} ({pct}%)
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100 dark:bg-white/[0.06]">
              <div
                className="h-full rounded-full bg-gradient-to-r from-violet-600 to-blue-500 transition-all duration-300"
                style={{ width: `${widthPct}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ConfusionMatrixGrid({
  classes,
  matrix,
}: {
  classes: string[];
  matrix: number[][];
}) {
  const maxVal = Math.max(1, ...matrix.flat());

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-xs">
        <thead>
          <tr>
            <th className="p-2 text-left font-mono text-[10px] uppercase tracking-wider text-slate-400">
              True \ Pred
            </th>
            {classes.map((cls) => (
              <th
                key={cls}
                className="p-2 text-center font-medium text-slate-600 dark:text-slate-300 truncate max-w-[90px]"
                title={cls}
              >
                {cls}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {classes.map((rowCls, rIdx) => (
            <tr key={rowCls} className="border-t border-slate-100 dark:border-white/[0.05]">
              <th className="p-2 text-left font-medium text-slate-700 dark:text-slate-200 whitespace-nowrap">
                {rowCls}
              </th>
              {classes.map((colCls, cIdx) => {
                const val = matrix[rIdx]?.[cIdx] ?? 0;
                const intensity = val / maxVal;
                const isDiag = rIdx === cIdx;
                const bg =
                  val === 0
                    ? 'transparent'
                    : isDiag
                      ? `rgba(124, 58, 237, ${0.18 + intensity * 0.58})`
                      : `rgba(239, 68, 68, ${0.15 + intensity * 0.48})`;
                return (
                  <td
                    key={colCls}
                    className="p-2 text-center font-mono tabular-nums font-semibold rounded-xs text-slate-900 dark:text-slate-100"
                    style={{ backgroundColor: bg }}
                  >
                    {val}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
