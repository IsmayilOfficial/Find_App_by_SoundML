import type { DiagnosticReport, ExperimentRecord, ModelSummary } from '../types';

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

/**
 * Generates a valid multi-line single-page or multi-page PDF 1.4 document purely in TypeScript
 * (zero dependencies, avoids iframe-blocked window.open popups).
 */
export function generateExperimentPdfBlob(params: {
  datasetLabel: string;
  model: ModelSummary;
  diagnostic: DiagnosticReport | null;
  experiments: ExperimentRecord[];
}): Blob {
  const { datasetLabel, model, diagnostic, experiments } = params;

  const lines: Array<{ text: string; bold?: boolean; size?: number }> = [
    { text: 'FIND APP BY SOUND ML - TECHNICAL EXPERIMENT REPORT', bold: true, size: 13 },
    { text: `Generated: ${new Date().toISOString()}   Dataset: ${datasetLabel} (${model.datasetId})`, size: 9 },
    { text: '------------------------------------------------------------------------------------', size: 9 },
    { text: '1. MODEL CONFIGURATION & MEASURED METRICS', bold: true, size: 11 },
    { text: `Architecture: ${model.architectureName} (${model.totalParams.toLocaleString()} params)`, size: 10 },
    { text: `Split: ${model.trainSamples} train / ${model.testSamples} validation | Epochs: ${model.epochsTrained} (Best: ${model.bestEpoch})`, size: 10 },
    { text: `Hyperparameters: batch_size=${model.batchSize}, learning_rate=${model.learningRate}, optimizer=Adam`, size: 10 },
    { text: `Train Accuracy: ${(model.trainAccuracy * 100).toFixed(2)}%   Test Accuracy: ${(model.testAccuracy * 100).toFixed(2)}%`, size: 10 },
    { text: `Final Train Loss: ${model.finalTrainLoss.toFixed(4)}   Final Val Loss: ${model.finalTestLoss.toFixed(4)}`, size: 10 },
    { text: `Macro Precision: ${(model.macroPrecision * 100).toFixed(1)}%   Macro Recall: ${(model.macroRecall * 100).toFixed(1)}%   Macro F1: ${(model.macroF1 * 100).toFixed(1)}%`, size: 10 },
    { text: '', size: 8 },
    { text: '2. PER-CLASS EVALUATION METRICS', bold: true, size: 11 },
    ...model.perClassMetrics.map((m) => ({
      text: `  ${m.className.padEnd(16)} Support=${String(m.support).padEnd(4)} P=${(m.precision * 100).toFixed(1)}%  R=${(m.recall * 100).toFixed(1)}%  F1=${(m.f1Score * 100).toFixed(1)}%`,
      size: 9,
    })),
  ];

  if (diagnostic) {
    lines.push({ text: '', size: 8 });
    lines.push({ text: '3. LOCAL STATISTICAL DIAGNOSTICS & RECOMMENDATIONS', bold: true, size: 11 });
    lines.push({ text: `Status: ${diagnostic.overallStatus.toUpperCase()} - ${diagnostic.headline}`, size: 9 });
    for (const alert of diagnostic.dataQualityAlerts) {
      for (const wrapped of wrapText(`* Quality: ${alert}`, 88)) {
        lines.push({ text: wrapped, size: 9 });
      }
    }
    for (const rec of diagnostic.hyperparameterRecommendations) {
      for (const wrapped of wrapText(`* ${rec.parameter}: ${rec.suggestedValue} (${rec.rationale})`, 88)) {
        lines.push({ text: wrapped, size: 9 });
      }
    }
  }

  if (experiments.length > 0) {
    lines.push({ text: '', size: 8 });
    lines.push({ text: '4. RECENT EXPERIMENT SNAPSHOTS', bold: true, size: 11 });
    experiments.slice(0, 6).forEach((exp) => {
      lines.push({
        text: `  - ${exp.name.slice(0, 44).padEnd(46)} Acc=${(exp.model.testAccuracy * 100).toFixed(1)}%  F1=${(exp.model.macroF1 * 100).toFixed(1)}%`,
        size: 9,
      });
    });
  }

  // Paginate lines (~48 lines per page)
  const pages: Array<typeof lines> = [];
  for (let i = 0; i < lines.length; i += 46) {
    pages.push(lines.slice(i, i + 46));
  }

  const objects: string[] = [];
  const pageObjNumbers: number[] = [];

  // Obj 1: Catalog, Obj 2: Pages placeholder, Obj 3: Helvetica, Obj 4: Helvetica-Bold
  objects.push('<< /Type /Catalog /Pages 2 0 R >>');
  objects.push(''); // Filled once pages known
  objects.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>');
  objects.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>');

  for (const pageLines of pages) {
    const streamCmds: string[] = ['BT'];
    let y = 760;
    for (const line of pageLines) {
      const fontRef = line.bold ? '/F2' : '/F1';
      const fontSize = line.size ?? 10;
      streamCmds.push(`${fontRef} ${fontSize} Tf`);
      streamCmds.push(`1 0 0 1 42 ${y} Tm`);
      streamCmds.push(`(${escapePdfText(line.text)}) Tj`);
      y -= fontSize + 5;
    }
    streamCmds.push('ET');
    const contentStream = streamCmds.join('\n');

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
