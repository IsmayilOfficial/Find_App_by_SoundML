import React, { useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  FolderUp,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type { DatasetCatalogEntry } from '../../types';
import { importCustomDatasetRequest } from '../../services/api';
import { blobToBase64, decodeAnyAudioFileToWavBlob } from '../../utils/wavRecorder';

interface WizardSampleDraft {
  id: string;
  fileName: string;
  className: string;
  fold: number | 'auto';
  durationSeconds: number;
  wavBase64: string;
}

interface DatasetImportWizardProps {
  open: boolean;
  onClose: () => void;
  onImported: (dataset: DatasetCatalogEntry) => void;
}

function inferClassFromFileName(fileName: string): string {
  const stem = fileName.replace(/\.[^.]+$/, '').trim();
  const match = stem.match(/^([a-zA-Z][a-zA-Z_-]*?)(?:[_-\s]*\d+)?$/);
  const candidate = match?.[1] || stem.split(/[_-\s]/)[0] || 'class_a';
  return candidate
    .toLowerCase()
    .replace(/[^a-z0-9_-]/g, '_')
    .replace(/^_+|_+$/g, '')
    .slice(0, 24) || 'class_a';
}

function getWavDurationFromBase64(b64: string): number {
  try {
    const raw = b64.includes(',') ? b64.split(',')[1] : b64;
    const bin = atob(raw.slice(0, 120));
    const view = new DataView(Uint8Array.from(bin, (c) => c.charCodeAt(0)).buffer);
    if (view.byteLength < 44) return 0;
    const byteRate = view.getUint32(28, true);
    const dataSize = view.getUint32(40, true);
    return byteRate > 0 ? dataSize / byteRate : 0;
  } catch {
    return 0;
  }
}

export function DatasetImportWizard({ open, onClose, onImported }: DatasetImportWizardProps) {
  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [samples, setSamples] = useState<WizardSampleDraft[]>([]);
  const [bulkClass, setBulkClass] = useState('');
  const [decoding, setDecoding] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const classSummary = useMemo(() => {
    const map = new Map<string, number>();
    for (const s of samples) {
      const cls = s.className.trim() || '(unlabeled)';
      map.set(cls, (map.get(cls) ?? 0) + 1);
    }
    return Array.from(map.entries())
      .map(([className, count]) => ({ className, count }))
      .sort((a, b) => b.count - a.count);
  }, [samples]);

  const distinctLabeledClasses = useMemo(
    () =>
      Array.from(
        new Set(samples.map((s) => s.className.trim()).filter(Boolean))
      ).sort(),
    [samples]
  );

  const generatedCsvPreview = useMemo(() => {
    const classToId = new Map<string, number>();
    distinctLabeledClasses.forEach((c, idx) => classToId.set(c, idx));
    const perClass = new Map<string, number>();
    const lines = ['slice_file_name,fsID,salience,fold,classID,class'];
    samples.slice(0, 12).forEach((s, idx) => {
      const cls = s.className.trim() || 'unlabeled';
      const seen = perClass.get(cls) ?? 0;
      perClass.set(cls, seen + 1);
      const fold = s.fold === 'auto' ? (seen % 5) + 1 : s.fold;
      const cid = classToId.get(cls) ?? 0;
      lines.push(`${s.fileName},${900001 + idx},1,${fold},${cid},${cls}`);
    });
    if (samples.length > 12) {
      lines.push(`... (+${samples.length - 12} more rows)`);
    }
    return lines.join('\n');
  }, [distinctLabeledClasses, samples]);

  if (!open) return null;

  const resetWizard = () => {
    setStep(1);
    setName('');
    setDescription('');
    setSamples([]);
    setBulkClass('');
    setError(null);
  };

  const handleClose = () => {
    if (submitting) return;
    resetWizard();
    onClose();
  };

  const handleFiles = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setError(null);
    setDecoding(true);
    try {
      const supportedExts = ['.wav', '.mp3', '.m4a', '.ogg', '.webm', '.flac'];
      const incoming = Array.from(fileList).slice(0, 150 - samples.length);
      const added: WizardSampleDraft[] = [];

      for (let i = 0; i < incoming.length; i++) {
        const file = incoming[i];
        const lower = file.name.toLowerCase();
        if (!supportedExts.some((ext) => lower.endsWith(ext)) && !file.type.startsWith('audio/')) {
          continue;
        }
        if (file.size > 25 * 1024 * 1024) continue;

        let blob: Blob = file;
        let wavName = file.name;
        if (!lower.endsWith('.wav')) {
          blob = await decodeAnyAudioFileToWavBlob(file);
          wavName = `${file.name.replace(/\.[^.]+$/, '') || `clip_${i + 1}`}.wav`;
        }
        const b64 = await blobToBase64(blob);
        added.push({
          id: `${Date.now()}-${i}-${wavName}`,
          fileName: wavName,
          className: inferClassFromFileName(wavName),
          fold: 'auto',
          durationSeconds: getWavDurationFromBase64(b64),
          wavBase64: b64,
        });
      }

      if (added.length === 0) {
        setError('No supported WAV, MP3, M4A, OGG, WebM, or FLAC clips were decoded.');
        return;
      }
      setSamples((prev) => [...prev, ...added]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to decode uploaded audio clips.');
    } finally {
      setDecoding(false);
    }
  };

  const handleCreate = async () => {
    setError(null);
    if (name.trim().length < 2) {
      setError('Enter a dataset name (at least 2 characters).');
      return;
    }
    if (samples.length < 4) {
      setError('Add at least 4 valid audio clips.');
      return;
    }
    if (distinctLabeledClasses.length < 2) {
      setError('Assign at least 2 distinct class labels.');
      return;
    }

    setSubmitting(true);
    try {
      const res = await importCustomDatasetRequest({
        name: name.trim(),
        description: description.trim() || undefined,
        samples: samples.map((s) => ({
          fileName: s.fileName,
          className: s.className.trim(),
          fold: s.fold === 'auto' ? undefined : s.fold,
          wavBase64: s.wavBase64,
        })),
      });
      resetWizard();
      onImported(res.dataset);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to import custom dataset.');
    } finally {
      setSubmitting(false);
    }
  };

  const canGoStep2 = name.trim().length >= 2 && samples.length >= 4;
  const canGoStep3 =
    distinctLabeledClasses.length >= 2 &&
    samples.every((s) => s.className.trim().length > 0);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-xs p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Custom Dataset Import Wizard"
      data-testid="dataset-import-wizard"
    >
      <div className="w-full max-w-3xl max-h-[90vh] flex flex-col overflow-hidden rounded-2xl border border-slate-200 dark:border-white/[0.12] bg-white dark:bg-[#12151C] shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-200 dark:border-white/[0.08] px-6 py-4">
          <div className="flex items-center gap-2.5">
            <FolderUp className="h-5 w-5 text-violet-500" />
            <div>
              <h2 className="font-display text-base font-bold text-slate-900 dark:text-white">
                Import Custom Audio Dataset
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Upload audio clips, label classes, and auto-generate an UrbanSound-compatible CSV
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleClose}
            aria-label="Close import wizard"
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-100 hover:text-slate-800 dark:hover:bg-white/[0.06] dark:hover:text-white"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Stepper */}
        <div className="flex items-center gap-2 border-b border-slate-100 dark:border-white/[0.06] bg-slate-50 dark:bg-[#0D1017] px-6 py-2.5 text-xs">
          {[
            { num: 1 as const, label: '1. Details & Audio Upload' },
            { num: 2 as const, label: '2. Label Classes & Folds' },
            { num: 3 as const, label: '3. Preview CSV & Create' },
          ].map((s) => (
            <div
              key={s.num}
              className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                step === s.num
                  ? 'bg-violet-600/15 text-violet-700 dark:text-violet-300 font-semibold'
                  : step > s.num
                    ? 'text-emerald-600 dark:text-emerald-400'
                    : 'text-slate-400'
              }`}
            >
              {s.label}
            </div>
          ))}
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-4">
          {error && (
            <div
              role="alert"
              className="flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300"
            >
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {step === 1 && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label
                    htmlFor="wizard-ds-name"
                    className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
                  >
                    Dataset Name *
                  </label>
                  <input
                    id="wizard-ds-name"
                    data-testid="wizard-dataset-name"
                    type="text"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="e.g. Kitchen Appliances"
                    className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-3 py-2 text-xs text-slate-900 dark:text-slate-100"
                  />
                </div>
                <div>
                  <label
                    htmlFor="wizard-ds-desc"
                    className="block text-xs font-medium text-slate-700 dark:text-slate-300 mb-1"
                  >
                    Description (Optional)
                  </label>
                  <input
                    id="wizard-ds-desc"
                    type="text"
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    placeholder="e.g. Kettle, toaster, microwave recordings"
                    className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-3 py-2 text-xs text-slate-900 dark:text-slate-100"
                  />
                </div>
              </div>

              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragActive(false);
                  void handleFiles(e.dataTransfer.files);
                }}
                onClick={() => inputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
                }}
                className={`cursor-pointer rounded-xl border border-dashed p-6 text-center transition-colors ${
                  dragActive
                    ? 'border-violet-500 bg-violet-500/10'
                    : 'border-slate-300 dark:border-white/[0.15] bg-slate-50 dark:bg-[#0D1017] hover:border-violet-500/60'
                }`}
              >
                <input
                  ref={inputRef}
                  type="file"
                  multiple
                  accept=".wav,.mp3,.m4a,.ogg,.webm,.flac,audio/*"
                  data-testid="wizard-file-input"
                  className="hidden"
                  onChange={(e) => {
                    void handleFiles(e.target.files);
                    e.target.value = '';
                  }}
                />
                <Upload className="mx-auto h-6 w-6 text-violet-500 mb-2" />
                <div className="text-xs font-semibold text-slate-800 dark:text-slate-200">
                  {decoding
                    ? 'Decoding audio clips to PCM WAV...'
                    : 'Drop or select 4–150 audio files (WAV, MP3, M4A, OGG, WebM, FLAC)'}
                </div>
                <div className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                  Tip: Prefix filenames with the class label (e.g. tap_01.wav, swipe_02.wav) for auto-labeling
                </div>
              </div>

              {samples.length > 0 && (
                <div className="rounded-lg border border-slate-200 dark:border-white/[0.08] bg-slate-50 dark:bg-[#0D1017] px-3.5 py-2.5 flex items-center justify-between text-xs">
                  <span className="font-medium text-slate-700 dark:text-slate-200">
                    {samples.length} audio clip(s) queued · {distinctLabeledClasses.length} inferred class(es)
                  </span>
                  <button
                    type="button"
                    onClick={() => setSamples([])}
                    className="text-red-500 hover:underline"
                  >
                    Clear All
                  </button>
                </div>
              )}
            </div>
          )}

          {step === 2 && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap gap-1.5">
                  {classSummary.map((c) => (
                    <span
                      key={c.className}
                      className="rounded border border-slate-200 dark:border-white/[0.08] bg-slate-50 dark:bg-[#0D1017] px-2 py-0.5 font-mono text-[11px] text-slate-700 dark:text-slate-300"
                    >
                      {c.className}: {c.count}
                    </span>
                  ))}
                </div>
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={bulkClass}
                    onChange={(e) => setBulkClass(e.target.value)}
                    placeholder="Bulk label..."
                    className="w-28 rounded border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2 py-1 text-[11px]"
                  />
                  <button
                    type="button"
                    disabled={!bulkClass.trim()}
                    onClick={() => {
                      const cls = bulkClass.trim();
                      setSamples((prev) => prev.map((s) => ({ ...s, className: cls })));
                    }}
                    className="rounded border border-slate-200 dark:border-white/[0.1] px-2 py-1 text-[11px] text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06] disabled:opacity-40"
                  >
                    Apply All
                  </button>
                </div>
              </div>

              <div className="overflow-x-auto max-h-72 overflow-y-auto rounded-lg border border-slate-200 dark:border-white/[0.08]">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-50 dark:bg-[#0D1017] sticky top-0">
                    <tr className="border-b border-slate-200 dark:border-white/[0.08] text-slate-500">
                      <th className="py-2 px-3 font-medium">File</th>
                      <th className="py-2 px-3 font-medium">Class Label *</th>
                      <th className="py-2 px-3 font-medium">Fold</th>
                      <th className="py-2 px-3 font-medium text-right">Duration</th>
                      <th className="py-2 px-3 font-medium text-right">Remove</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-white/[0.05]">
                    {samples.map((s) => (
                      <tr key={s.id}>
                        <td className="py-1.5 px-3 font-mono text-[11px] text-slate-700 dark:text-slate-200 truncate max-w-[180px]">
                          {s.fileName}
                        </td>
                        <td className="py-1.5 px-3">
                          <input
                            type="text"
                            value={s.className}
                            onChange={(e) => {
                              const val = e.target.value;
                              setSamples((prev) =>
                                prev.map((item) => (item.id === s.id ? { ...item, className: val } : item))
                              );
                            }}
                            className="w-36 rounded border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#0D1017] px-2 py-1 text-xs"
                          />
                        </td>
                        <td className="py-1.5 px-3">
                          <select
                            value={String(s.fold)}
                            onChange={(e) => {
                              const v = e.target.value;
                              setSamples((prev) =>
                                prev.map((item) =>
                                  item.id === s.id
                                    ? { ...item, fold: v === 'auto' ? 'auto' : Number(v) }
                                    : item
                                )
                              );
                            }}
                            className="rounded border border-slate-200 dark:border-white/[0.1] bg-white dark:bg-[#0D1017] px-2 py-1 font-mono text-[11px]"
                          >
                            <option value="auto">Auto (1-5)</option>
                            {[1, 2, 3, 4, 5].map((f) => (
                              <option key={f} value={String(f)}>
                                Fold {f}
                              </option>
                            ))}
                          </select>
                        </td>
                        <td className="py-1.5 px-3 text-right font-mono tabular-nums text-slate-500">
                          {s.durationSeconds > 0 ? `${s.durationSeconds.toFixed(2)}s` : '--'}
                        </td>
                        <td className="py-1.5 px-3 text-right">
                          <button
                            type="button"
                            onClick={() => setSamples((prev) => prev.filter((item) => item.id !== s.id))}
                            aria-label={`Remove ${s.fileName}`}
                            className="rounded p-1 text-slate-400 hover:bg-red-500/10 hover:text-red-500"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {distinctLabeledClasses.length < 2 && (
                <div className="text-xs text-amber-600 dark:text-amber-400">
                  Assign at least 2 distinct class labels to continue.
                </div>
              )}
            </div>
          )}

          {step === 3 && (
            <div className="space-y-4">
              <div className="grid grid-cols-3 gap-3 text-xs">
                <div className="rounded-lg border border-slate-200 dark:border-white/[0.08] bg-slate-50 dark:bg-[#0D1017] p-3">
                  <div className="text-slate-500">Dataset Name</div>
                  <div className="mt-0.5 font-semibold text-slate-900 dark:text-white truncate">{name}</div>
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-white/[0.08] bg-slate-50 dark:bg-[#0D1017] p-3">
                  <div className="text-slate-500">Total Audio Clips</div>
                  <div className="mt-0.5 font-mono font-bold text-violet-600 dark:text-violet-400">
                    {samples.length} WAVs
                  </div>
                </div>
                <div className="rounded-lg border border-slate-200 dark:border-white/[0.08] bg-slate-50 dark:bg-[#0D1017] p-3">
                  <div className="text-slate-500">Classes</div>
                  <div className="mt-0.5 font-mono font-bold text-blue-600 dark:text-blue-400">
                    {distinctLabeledClasses.length} ({distinctLabeledClasses.join(', ')})
                  </div>
                </div>
              </div>

              <div className="space-y-1.5">
                <div className="text-xs font-semibold text-slate-700 dark:text-slate-300">
                  Generated UrbanSound-Compatible CSV Preview
                </div>
                <pre className="overflow-x-auto rounded-xl border border-slate-200 dark:border-white/[0.08] bg-slate-950 p-3.5 font-mono text-[11px] text-slate-200 leading-relaxed">
                  {generatedCsvPreview}
                </pre>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-slate-200 dark:border-white/[0.08] px-6 py-3.5 bg-slate-50 dark:bg-[#0D1017]">
          <button
            type="button"
            disabled={step === 1 || submitting}
            onClick={() => setStep((s) => (s === 3 ? 2 : 1))}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-200/60 dark:hover:bg-white/[0.06] disabled:opacity-40"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
            <span>Back</span>
          </button>

          {step < 3 ? (
            <button
              type="button"
              disabled={step === 1 ? !canGoStep2 : !canGoStep3}
              onClick={() => setStep((s) => (s === 1 ? 2 : 3))}
              className="inline-flex items-center gap-1 rounded-lg bg-violet-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-40"
            >
              <span>Next</span>
              <ChevronRight className="h-3.5 w-3.5" />
            </button>
          ) : (
            <button
              type="button"
              data-testid="wizard-create-btn"
              disabled={submitting}
              onClick={() => void handleCreate()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>{submitting ? 'Creating Dataset & CSV...' : 'Create Dataset & Generate CSV'}</span>
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
