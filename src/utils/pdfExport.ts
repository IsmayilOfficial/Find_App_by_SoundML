import type {
  DatasetQualityReport,
  DiagnosticReport,
  ExperimentRecord,
  ModelSummary,
  PredictionHistoryEntry,
} from '../types';

function escapePdfText(str: string): string {
  return str
    .replace(/[^\x20-\x7E]/g, '-')
    .replace(/\\/g, '\\\\')
    .replace(/\(/g, '\\(')
    .replace(/\)/g, '\\)');
}

function wrapText(text: string, maxChars: number): string[] {
  const words = text.split(/\s+/);
  const lines: string[] = [];
  let current = '';
  for (const w of words) {
    if (!current) {
      current = w;
    } else if (current.length + 1 + w.length <= maxChars) {
      current += ' ' + w;
    } else {
      lines.push(current);
      current = w;
    }
  }
  if (current) lines.push(current);
  return lines;
}

class PdfPageBuilder {
  cmds: string[] = [];

  setFillRgb(r: number, g: number, b: number) {
    this.cmds.push(`${r.toFixed(3)} ${g.toFixed(3)} ${b.toFixed(3)} rg`);
  }

  setStrokeRgb(r: number, g: number, b: number) {
    this.cmds.push(`${r.toFixed(3)} ${g.toFixed(3)} ${b.toFixed(3)} RG`);
  }

  setLineWidth(w: number) {
    this.cmds.push(`${w.toFixed(2)} w`);
  }

  rectFill(x: number, y: number, w: number, h: number) {
    this.cmds.push(`${x.toFixed(1)} ${y.toFixed(1)} ${w.toFixed(1)} ${h.toFixed(1)} re f`);
  }

  rectStroke(x: number, y: number, w: number, h: number) {
    this.cmds.push(`${x.toFixed(1)} ${y.toFixed(1)} ${w.toFixed(1)} ${h.toFixed(1)} re S`);
  }

  rectFillStroke(x: number, y: number, w: number, h: number) {
    this.cmds.push(`${x.toFixed(1)} ${y.toFixed(1)} ${w.toFixed(1)} ${h.toFixed(1)} re B`);
  }

  line(x1: number, y1: number, x2: number, y2: number) {
    this.cmds.push(`${x1.toFixed(1)} ${y1.toFixed(1)} m ${x2.toFixed(1)} ${y2.toFixed(1)} l S`);
  }

  polyline(points: Array<[number, number]>) {
    if (points.length < 2) return;
    const parts = [`${points[0][0].toFixed(1)} ${points[0][1].toFixed(1)} m`];
    for (let i = 1; i < points.length; i++) {
      parts.push(`${points[i][0].toFixed(1)} ${points[i][1].toFixed(1)} l`);
    }
    parts.push('S');
    this.cmds.push(parts.join(' '));
  }

  text(x: number, y: number, str: string, size = 10, bold = false, rgb: [number, number, number] = [0.1, 0.12, 0.17]) {
    this.setFillRgb(rgb[0], rgb[1], rgb[2]);
    this.cmds.push('BT');
    this.cmds.push(`${bold ? '/F2' : '/F1'} ${size} Tf`);
    this.cmds.push(`1 0 0 1 ${x.toFixed(1)} ${y.toFixed(1)} Tm`);
    this.cmds.push(`(${escapePdfText(str)}) Tj`);
    this.cmds.push('ET');
  }

  sectionHeading(y: number, label: string): number {
    this.setFillRgb(0.49, 0.23, 0.93);
    this.rectFill(36, y - 2, 4, 13);
    this.text(46, y, label, 11, true, [0.08, 0.09, 0.13]);
    this.setStrokeRgb(0.86, 0.88, 0.92);
    this.setLineWidth(0.75);
    this.line(36, y - 6, 576, y - 6);
    return y - 20;
  }

  kpiCard(x: number, y: number, w: number, h: number, label: string, value: string, sub: string, accent: [number, number, number]) {
    this.setFillRgb(0.97, 0.975, 0.99);
    this.setStrokeRgb(0.85, 0.87, 0.92);
    this.setLineWidth(0.8);
    this.rectFillStroke(x, y, w, h);
    this.setFillRgb(accent[0], accent[1], accent[2]);
    this.rectFill(x, y + h - 3.5, w, 3.5);
    this.text(x + 10, y + h - 18, label, 7.5, true, [0.42, 0.45, 0.52]);
    this.text(x + 10, y + h - 37, value, 16, true, [0.07, 0.09, 0.14]);
    this.text(x + 10, y + 9, sub.slice(0, 26), 7, false, [0.45, 0.48, 0.55]);
  }

  lineChart(
    x: number,
    y: number,
    w: number,
    h: number,
    title: string,
    trainSeries: number[],
    valSeries: number[],
    mode: 'accuracy' | 'loss'
  ) {
    this.setFillRgb(0.985, 0.988, 0.996);
    this.setStrokeRgb(0.85, 0.87, 0.92);
    this.setLineWidth(0.75);
    this.rectFillStroke(x, y, w, h);
    this.text(x + 10, y + h - 14, title, 8.5, true, [0.1, 0.12, 0.17]);

    const px = x + 32;
    const py = y + 22;
    const pw = w - 42;
    const ph = h - 46;

    const all = [...trainSeries, ...valSeries];
    const minVal = mode === 'accuracy' ? 0 : Math.min(0, ...(all.length ? all : [0]));
    const maxVal = mode === 'accuracy' ? 1 : Math.max(1.0, ...(all.length ? all : [1])) * 1.08;
    const span = Math.max(1e-6, maxVal - minVal);

    this.setStrokeRgb(0.89, 0.91, 0.94);
    this.setLineWidth(0.5);
    for (let t = 0; t <= 4; t++) {
      const frac = t / 4;
      const gy = py + frac * ph;
      this.line(px, gy, px + pw, gy);
      const lbl = mode === 'accuracy' ? `${Math.round(frac * 100)}%` : (minVal + frac * span).toFixed(1);
      this.text(x + 6, gy - 2.5, lbl, 6.5, false, [0.48, 0.52, 0.58]);
    }

    const toPts = (arr: number[]): Array<[number, number]> =>
      arr.map((v, i) => [
        px + (i / Math.max(1, arr.length - 1)) * pw,
        py + ((v - minVal) / span) * ph,
      ]);

    if (trainSeries.length > 1) {
      this.setStrokeRgb(0.23, 0.51, 0.96);
      this.setLineWidth(1.6);
      this.polyline(toPts(trainSeries));
    }
    if (valSeries.length > 1) {
      this.setStrokeRgb(0.49, 0.23, 0.93);
      this.setLineWidth(1.6);
      this.polyline(toPts(valSeries));
    }

    this.text(px, y + 8, 'Epoch 1', 6.5, false, [0.48, 0.52, 0.58]);
    this.text(px + pw - 34, y + 8, `Ep ${trainSeries.length}`, 6.5, false, [0.48, 0.52, 0.58]);
    this.setFillRgb(0.23, 0.51, 0.96);
    this.rectFill(x + w - 92, y + h - 12, 8, 3);
    this.text(x + w - 81, y + h - 14, 'Train', 6.5, false, [0.35, 0.4, 0.48]);
    this.setFillRgb(0.49, 0.23, 0.93);
    this.rectFill(x + w - 48, y + h - 12, 8, 3);
    this.text(x + w - 37, y + h - 14, 'Val', 6.5, false, [0.35, 0.4, 0.48]);
  }

  footer(pageNum: number, totalPages: number, datasetLabel: string) {
    this.setStrokeRgb(0.86, 0.88, 0.92);
    this.setLineWidth(0.6);
    this.line(36, 36, 576, 36);
    this.text(36, 23, `SoundML Studio · Executive ML Report · ${datasetLabel}`, 7.5, false, [0.45, 0.49, 0.56]);
    this.text(516, 23, `Page ${pageNum} of ${totalPages}`, 7.5, true, [0.35, 0.39, 0.46]);
  }

  toStream(): string {
    return this.cmds.join('\n');
  }
}

/**
 * Generates a comprehensive, visually styled multi-page executive PDF 1.4 report
 * with embedded vector training curves, confusion matrix heatmap, quality audit,
 * experiment comparison, and prediction history (zero external dependencies).
 */
export function generateExperimentPdfBlob(params: {
  datasetLabel: string;
  model: ModelSummary;
  quality?: DatasetQualityReport | null;
  diagnostic: DiagnosticReport | null;
  experiments: ExperimentRecord[];
  predictionHistory?: PredictionHistoryEntry[];
}): Blob {
  const { datasetLabel, model, quality, diagnostic, experiments, predictionHistory = [] } = params;
  const pages: PdfPageBuilder[] = [];
  const generatedLabel = new Date().toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
  const splitLabel =
    model.splitStrategy === 'kfold_cv' && model.cvSummary
      ? `${model.cvSummary.k}-Fold Stratified CV`
      : model.splitStrategy === 'random_80_20'
        ? 'Random 80/20 (Legacy)'
        : 'Deduplicated 80/20';

  // ---------------- PAGE 1: Executive Summary & Training Curves ----------------
  const p1 = new PdfPageBuilder();
  p1.setFillRgb(0.063, 0.075, 0.102);
  p1.rectFill(0, 704, 612, 88);
  p1.setFillRgb(0.49, 0.23, 0.93);
  p1.rectFill(0, 700, 612, 4);
  p1.text(36, 756, 'SOUNDML STUDIO  |  EXECUTIVE ML REPORT', 15, true, [1, 1, 1]);
  p1.text(36, 735, `Corpus: ${datasetLabel} (${model.datasetId})   ·   Protocol: ${splitLabel}`, 9.5, false, [0.78, 0.82, 0.92]);
  p1.text(36, 718, `Generated: ${generatedLabel}   ·   Architecture: ${model.architectureName}`, 8.5, false, [0.6, 0.66, 0.78]);

  const cardW = 128;
  const cardGap = 9.3;
  const valAccStr = model.cvSummary
    ? `${(model.cvSummary.meanValAccuracy * 100).toFixed(1)}%`
    : `${(model.testAccuracy * 100).toFixed(1)}%`;
  const valAccSub = model.cvSummary
    ? `Std +/-${(model.cvSummary.stdValAccuracy * 100).toFixed(1)}% (${model.cvSummary.k}-fold)`
    : `Train ${(model.trainAccuracy * 100).toFixed(1)}% | Best Ep ${model.bestEpoch}`;

  p1.kpiCard(36, 612, cardW, 68, 'VAL ACCURACY', valAccStr, valAccSub, [0.49, 0.23, 0.93]);
  p1.kpiCard(
    36 + (cardW + cardGap),
    612,
    cardW,
    68,
    'MACRO F1-SCORE',
    `${(model.macroF1 * 100).toFixed(1)}%`,
    `Weighted ${(model.weightedF1 * 100).toFixed(1)}%`,
    [0.23, 0.51, 0.96]
  );
  p1.kpiCard(
    36 + 2 * (cardW + cardGap),
    612,
    cardW,
    68,
    'DATASET HEALTH',
    quality ? `${quality.healthScore}/100` : '--',
    quality ? `${quality.validFiles}/${quality.totalRows} valid WAVs` : `${model.uniqueSamples} unique`,
    [0.06, 0.73, 0.51]
  );
  p1.kpiCard(
    36 + 3 * (cardW + cardGap),
    612,
    cardW,
    68,
    'LEAKAGE AUDIT',
    model.leakageCount > 0 ? `${model.leakageCount} Leaked` : '0 Leaked',
    `${model.duplicatesRemoved} duplicate(s) removed`,
    model.leakageCount > 0 ? [0.96, 0.62, 0.04] : [0.06, 0.73, 0.51]
  );

  let y1 = p1.sectionHeading(586, '1. MODEL ARCHITECTURE & REGULARIZATION SUMMARY');
  const specRows: Array<[string, string, string, string]> = [
    ['Architecture', `${model.architectureName}`, 'Parameters', `${model.totalParams.toLocaleString()} trainable`],
    ['Evaluation Split', splitLabel, 'Samples (Tr/Val)', `${model.trainSamples} / ${model.testSamples}`],
    ['Unique Clips', `${model.uniqueSamples} / ${model.totalInputSamples}`, 'Duplicates Removed', `${model.duplicatesRemoved}`],
    ['Batch / LR', `${model.batchSize} / ${model.learningRate}`, 'Epochs / Best', `${model.epochsTrained} / ${model.bestEpoch}`],
    ['Train Loss', model.finalTrainLoss.toFixed(4), 'Validation Loss', model.finalTestLoss.toFixed(4)],
    [
      'Class Weighting',
      model.classWeighted ? 'Enabled (balanced)' : 'Disabled (uniform)',
      'MFCC Augmentation',
      model.augmentJitter ? 'Jitter + 3% Dropout' : 'Disabled',
    ],
  ];

  p1.setFillRgb(0.97, 0.975, 0.99);
  p1.setStrokeRgb(0.86, 0.88, 0.92);
  p1.rectFillStroke(36, y1 - specRows.length * 18 - 4, 540, specRows.length * 18 + 8);
  specRows.forEach(([k1, v1, k2, v2], idx) => {
    const ry = y1 - 12 - idx * 18;
    p1.text(46, ry, k1, 8.2, true, [0.35, 0.39, 0.48]);
    p1.text(140, ry, v1.slice(0, 28), 8.2, false, [0.1, 0.12, 0.17]);
    p1.text(318, ry, k2, 8.2, true, [0.35, 0.39, 0.48]);
    p1.text(422, ry, v2.slice(0, 26), 8.2, false, [0.1, 0.12, 0.17]);
  });

  y1 = y1 - specRows.length * 18 - 26;
  y1 = p1.sectionHeading(y1, '2. TRAINING & VALIDATION LEARNING CURVES');
  const trainAcc = model.history.map((h) => h.accuracy);
  const valAcc = model.history.map((h) => h.valAccuracy);
  const trainLoss = model.history.map((h) => h.loss);
  const valLoss = model.history.map((h) => h.valLoss);

  p1.lineChart(36, y1 - 165, 262, 165, 'Accuracy Progression (Train vs Val)', trainAcc, valAcc, 'accuracy');
  p1.lineChart(314, y1 - 165, 262, 165, 'Cross-Entropy Loss (Train vs Val)', trainLoss, valLoss, 'loss');

  y1 -= 188;
  if (diagnostic) {
    y1 = p1.sectionHeading(y1, '3. EXECUTIVE ASSESSMENT');
    const statusColor: [number, number, number] =
      diagnostic.overallStatus === 'healthy'
        ? [0.06, 0.65, 0.45]
        : diagnostic.overallStatus === 'attention'
          ? [0.85, 0.5, 0.04]
          : [0.86, 0.15, 0.15];
    p1.setFillRgb(statusColor[0], statusColor[1], statusColor[2]);
    p1.rectFill(36, y1 - 10, 74, 15);
    p1.text(44, y1 - 5.5, diagnostic.overallStatus.toUpperCase(), 7.5, true, [1, 1, 1]);
    let hy = y1 - 6;
    for (const line of wrapText(diagnostic.headline, 78).slice(0, 2)) {
      p1.text(118, hy, line, 8.8, true, [0.1, 0.12, 0.17]);
      hy -= 12;
    }
    hy -= 6;
    for (const rec of diagnostic.hyperparameterRecommendations.slice(0, 3)) {
      const wrapped = wrapText(`- ${rec.parameter}: ${rec.suggestedValue} — ${rec.rationale}`, 98);
      for (const wl of wrapped.slice(0, 2)) {
        if (hy < 50) break;
        p1.text(42, hy, wl, 8, false, [0.25, 0.29, 0.36]);
        hy -= 11;
      }
    }
  }
  pages.push(p1);

  // ---------------- PAGE 2: Confusion Matrix, Per-Class Metrics & Quality ----------------
  const p2 = new PdfPageBuilder();
  p2.setFillRgb(0.063, 0.075, 0.102);
  p2.rectFill(0, 748, 612, 44);
  p2.setFillRgb(0.23, 0.51, 0.96);
  p2.rectFill(0, 745, 612, 3);
  p2.text(36, 765, 'CLASS PERFORMANCE, CONFUSION MATRIX & CORPUS AUDIT', 11.5, true, [1, 1, 1]);

  let y2 = p2.sectionHeading(722, '4. VALIDATION CONFUSION MATRIX HEATMAP');
  const numCls = Math.max(1, model.classes.length);
  const cmCellW = Math.min(68, 430 / numCls);
  const cmCellH = Math.min(28, 175 / numCls);
  const cmStartX = 112;
  const maxCmVal = Math.max(1, ...model.confusionMatrix.flat());

  p2.text(40, y2 - 6, 'True \\ Pred', 7.5, true, [0.42, 0.46, 0.54]);
  model.classes.forEach((cls, cIdx) => {
    p2.text(cmStartX + cIdx * cmCellW + 6, y2 - 6, cls.slice(0, 10), 7.5, true, [0.2, 0.24, 0.3]);
  });

  model.classes.forEach((rowCls, rIdx) => {
    const ry = y2 - 14 - (rIdx + 1) * cmCellH;
    p2.text(40, ry + cmCellH / 2 - 2.5, rowCls.slice(0, 12), 7.5, true, [0.15, 0.18, 0.24]);
    model.classes.forEach((_colCls, cIdx) => {
      const val = model.confusionMatrix[rIdx]?.[cIdx] ?? 0;
      const intensity = val / maxCmVal;
      const cx = cmStartX + cIdx * cmCellW;
      if (val === 0) {
        p2.setFillRgb(0.96, 0.97, 0.985);
      } else if (rIdx === cIdx) {
        p2.setFillRgb(1 - intensity * 0.52, 1 - intensity * 0.72, 1 - intensity * 0.08);
      } else {
        p2.setFillRgb(1 - intensity * 0.06, 1 - intensity * 0.65, 1 - intensity * 0.65);
      }
      p2.setStrokeRgb(0.84, 0.87, 0.91);
      p2.setLineWidth(0.5);
      p2.rectFillStroke(cx, ry, cmCellW, cmCellH);
      const darkText = !(val > 0 && intensity > 0.62 && rIdx === cIdx);
      p2.text(
        cx + cmCellW / 2 - 5,
        ry + cmCellH / 2 - 3,
        String(val),
        8.5,
        true,
        darkText ? [0.12, 0.14, 0.19] : [1, 1, 1]
      );
    });
  });

  y2 = y2 - 24 - numCls * cmCellH - 18;
  y2 = p2.sectionHeading(y2, '5. PER-CLASS PRECISION, RECALL & F1-SCORE');

  p2.text(40, y2 - 6, 'CLASS', 7.5, true, [0.42, 0.46, 0.54]);
  p2.text(165, y2 - 6, 'SUPP', 7.5, true, [0.42, 0.46, 0.54]);
  p2.text(215, y2 - 6, 'PREC', 7.5, true, [0.42, 0.46, 0.54]);
  p2.text(268, y2 - 6, 'RECALL', 7.5, true, [0.42, 0.46, 0.54]);
  p2.text(328, y2 - 6, 'F1', 7.5, true, [0.42, 0.46, 0.54]);
  p2.text(385, y2 - 6, 'F1 PROFILE', 7.5, true, [0.42, 0.46, 0.54]);

  model.perClassMetrics.slice(0, 12).forEach((m, idx) => {
    const ry = y2 - 24 - idx * 18;
    p2.setStrokeRgb(0.91, 0.93, 0.96);
    p2.setLineWidth(0.4);
    p2.line(36, ry - 4, 576, ry - 4);
    p2.text(40, ry, m.className.slice(0, 18), 8.2, true, [0.12, 0.14, 0.19]);
    p2.text(165, ry, String(m.support), 8.2, false, [0.3, 0.34, 0.42]);
    p2.text(215, ry, `${(m.precision * 100).toFixed(1)}%`, 8.2, false, [0.2, 0.24, 0.3]);
    p2.text(268, ry, `${(m.recall * 100).toFixed(1)}%`, 8.2, false, [0.2, 0.24, 0.3]);
    p2.text(328, ry, `${(m.f1Score * 100).toFixed(1)}%`, 8.2, true, [0.49, 0.23, 0.93]);
    p2.setFillRgb(0.92, 0.93, 0.96);
    p2.rectFill(385, ry + 0.5, 178, 7);
    p2.setFillRgb(0.49, 0.23, 0.93);
    p2.rectFill(385, ry + 0.5, Math.max(2, m.f1Score * 178), 7);
  });

  y2 = y2 - 28 - Math.min(12, model.perClassMetrics.length) * 18 - 14;

  if (quality && y2 > 140) {
    y2 = p2.sectionHeading(y2, `6. DATASET QUALITY AUDIT (${quality.healthScore}/100)`);
    const bars: Array<[string, number, [number, number, number]]> = [
      ['Completeness', quality.breakdown.completenessScore, [0.06, 0.73, 0.51]],
      ['Uniqueness', quality.breakdown.uniquenessScore, [0.49, 0.23, 0.93]],
      ['Consistency', quality.breakdown.consistencyScore, [0.23, 0.51, 0.96]],
      ['Class Balance', quality.breakdown.balanceScore, [0.96, 0.62, 0.04]],
    ];
    bars.forEach(([label, score, color], idx) => {
      const bx = 36 + idx * 136;
      p2.text(bx, y2 - 4, `${label}: ${score}%`, 7.8, true, [0.2, 0.24, 0.3]);
      p2.setFillRgb(0.92, 0.93, 0.96);
      p2.rectFill(bx, y2 - 15, 122, 7);
      p2.setFillRgb(color[0], color[1], color[2]);
      p2.rectFill(bx, y2 - 15, Math.max(2, (score / 100) * 122), 7);
    });
    y2 -= 32;
    p2.text(
      40,
      y2,
      `Rows: ${quality.totalRows} | Valid WAVs: ${quality.validFiles} | Missing: ${quality.missingFiles.length} | Duplicates: ${quality.duplicateRecordCount} (${quality.duplicateGroups.length} groups) | Outliers: ${quality.outliers.length}`,
      8,
      false,
      [0.25, 0.29, 0.36]
    );
    y2 -= 20;
  }

  if (model.cvSummary && y2 > 110) {
    y2 = p2.sectionHeading(y2, `7. ${model.cvSummary.k}-FOLD CROSS-VALIDATION BREAKDOWN`);
    p2.text(40, y2 - 4, 'FOLD', 7.5, true, [0.42, 0.46, 0.54]);
    p2.text(105, y2 - 4, 'TRAIN', 7.5, true, [0.42, 0.46, 0.54]);
    p2.text(165, y2 - 4, 'VAL', 7.5, true, [0.42, 0.46, 0.54]);
    p2.text(230, y2 - 4, 'VAL ACC', 7.5, true, [0.42, 0.46, 0.54]);
    p2.text(310, y2 - 4, 'MACRO F1', 7.5, true, [0.42, 0.46, 0.54]);
    p2.text(390, y2 - 4, 'VAL LOSS', 7.5, true, [0.42, 0.46, 0.54]);
    model.cvSummary.folds.slice(0, 6).forEach((f, idx) => {
      const fy = y2 - 19 - idx * 14;
      if (fy < 48) return;
      p2.text(40, fy, `Fold ${f.fold}`, 7.8, false, [0.15, 0.18, 0.24]);
      p2.text(105, fy, String(f.trainSamples), 7.8, false, [0.3, 0.34, 0.42]);
      p2.text(165, fy, String(f.valSamples), 7.8, false, [0.3, 0.34, 0.42]);
      p2.text(230, fy, `${(f.valAccuracy * 100).toFixed(1)}%`, 7.8, true, [0.49, 0.23, 0.93]);
      p2.text(310, fy, `${(f.macroF1 * 100).toFixed(1)}%`, 7.8, false, [0.23, 0.51, 0.96]);
      p2.text(390, fy, f.valLoss.toFixed(4), 7.8, false, [0.3, 0.34, 0.42]);
    });
  }
  pages.push(p2);

  // ---------------- PAGE 3: Experiments & Prediction History ----------------
  const p3 = new PdfPageBuilder();
  p3.setFillRgb(0.063, 0.075, 0.102);
  p3.rectFill(0, 748, 612, 44);
  p3.setFillRgb(0.49, 0.23, 0.93);
  p3.rectFill(0, 745, 612, 3);
  p3.text(36, 765, 'EXPERIMENT REGISTRY & INFERENCE HISTORY LOG', 11.5, true, [1, 1, 1]);

  let y3 = p3.sectionHeading(722, `8. SAVED EXPERIMENT RUNS (${experiments.length})`);
  p3.text(40, y3 - 4, 'EXPERIMENT NAME', 7.3, true, [0.42, 0.46, 0.54]);
  p3.text(275, y3 - 4, 'SPLIT', 7.3, true, [0.42, 0.46, 0.54]);
  p3.text(345, y3 - 4, 'LEAK', 7.3, true, [0.42, 0.46, 0.54]);
  p3.text(392, y3 - 4, 'ACC', 7.3, true, [0.42, 0.46, 0.54]);
  p3.text(448, y3 - 4, 'F1', 7.3, true, [0.42, 0.46, 0.54]);
  p3.text(505, y3 - 4, 'REG', 7.3, true, [0.42, 0.46, 0.54]);

  experiments.slice(0, 12).forEach((exp, idx) => {
    const ry = y3 - 20 - idx * 16;
    p3.setStrokeRgb(0.91, 0.93, 0.96);
    p3.setLineWidth(0.35);
    p3.line(36, ry - 4, 576, ry - 4);
    const sp =
      exp.model.splitStrategy === 'kfold_cv'
        ? `${exp.model.cvSummary?.k ?? 5}-fold`
        : exp.model.splitStrategy === 'random_80_20'
          ? 'random'
          : 'dedup';
    const reg = `${exp.model.classWeighted ? 'W' : 'U'}/${exp.model.augmentJitter ? 'J' : '-'}`;
    p3.text(40, ry, exp.name.slice(0, 42), 7.8, false, [0.12, 0.14, 0.19]);
    p3.text(275, ry, sp, 7.6, false, [0.35, 0.39, 0.48]);
    p3.text(
      345,
      ry,
      String(exp.model.leakageCount),
      7.6,
      true,
      exp.model.leakageCount > 0 ? [0.85, 0.45, 0.04] : [0.06, 0.65, 0.45]
    );
    p3.text(392, ry, `${(exp.model.testAccuracy * 100).toFixed(1)}%`, 7.8, true, [0.23, 0.51, 0.96]);
    p3.text(448, ry, `${(exp.model.macroF1 * 100).toFixed(1)}%`, 7.8, true, [0.49, 0.23, 0.93]);
    p3.text(505, ry, reg, 7.6, false, [0.35, 0.39, 0.48]);
  });

  y3 = y3 - 28 - Math.min(12, Math.max(1, experiments.length)) * 16 - 18;
  y3 = p3.sectionHeading(y3, `9. RECENT PREDICTION HISTORY (${predictionHistory.length})`);

  if (predictionHistory.length === 0) {
    p3.text(40, y3 - 10, 'No audio predictions logged in this session yet.', 8.5, false, [0.45, 0.49, 0.56]);
  } else {
    p3.text(40, y3 - 4, 'FILE', 7.3, true, [0.42, 0.46, 0.54]);
    p3.text(225, y3 - 4, 'SOURCE', 7.3, true, [0.42, 0.46, 0.54]);
    p3.text(300, y3 - 4, 'PREDICTED CLASS', 7.3, true, [0.42, 0.46, 0.54]);
    p3.text(425, y3 - 4, 'CONFIDENCE', 7.3, true, [0.42, 0.46, 0.54]);
    p3.text(510, y3 - 4, 'DURATION', 7.3, true, [0.42, 0.46, 0.54]);

    predictionHistory.slice(0, 18).forEach((p, idx) => {
      const ry = y3 - 20 - idx * 15;
      if (ry < 50) return;
      p3.setStrokeRgb(0.92, 0.94, 0.96);
      p3.setLineWidth(0.35);
      p3.line(36, ry - 4, 576, ry - 4);
      p3.text(40, ry, p.fileName.slice(0, 32), 7.6, false, [0.12, 0.14, 0.19]);
      p3.text(225, ry, p.source, 7.6, false, [0.4, 0.44, 0.52]);
      p3.text(300, ry, p.predictedClass.slice(0, 20), 7.8, true, [0.49, 0.23, 0.93]);
      p3.text(425, ry, `${(p.confidence * 100).toFixed(1)}%`, 7.6, false, [0.15, 0.18, 0.24]);
      p3.text(510, ry, `${p.durationSeconds.toFixed(2)}s`, 7.6, false, [0.4, 0.44, 0.52]);
    });
  }
  pages.push(p3);

  // Add footers now that total page count is known
  pages.forEach((pg, idx) => pg.footer(idx + 1, pages.length, datasetLabel));

  // Assemble PDF 1.4 binary string
  const objects: string[] = [];
  const pageObjNumbers: number[] = [];
  objects.push('<< /Type /Catalog /Pages 2 0 R >>');
  objects.push('');
  objects.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>');
  objects.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>');

  for (const pg of pages) {
    const contentStream = pg.toStream();
    const contentObjNum = objects.length + 1;
    objects.push(`<< /Length ${contentStream.length} >>\nstream\n${contentStream}\nendstream`);

    const pageObjNum = objects.length + 1;
    pageObjNumbers.push(pageObjNum);
    objects.push(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents ${contentObjNum} 0 R >>`
    );
  }

  objects[1] = `<< /Type /Pages /Kids [${pageObjNumbers.map((n) => `${n} 0 R`).join(' ')}] /Count ${pageObjNumbers.length} >>`;

  let pdf = '%PDF-1.4\n';
  const offsets: number[] = [0];
  objects.forEach((body, idx) => {
    offsets.push(pdf.length);
    pdf += `${idx + 1} 0 obj\n${body}\nendobj\n`;
  });

  const xrefStart = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += '0000000000 65535 f \n';
  for (let i = 1; i <= objects.length; i++) {
    pdf += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF`;

  return new Blob([pdf], { type: 'application/pdf' });
}
