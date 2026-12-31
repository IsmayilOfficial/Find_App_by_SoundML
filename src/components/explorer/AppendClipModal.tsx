import React, { useRef, useState } from 'react';
import { AlertCircle, Mic, Plus, Square, Upload, X } from 'lucide-react';
import type { DatasetId } from '../../types';
import { useAudioRecorder } from '../../hooks/useAudioRecorder';
import { appendClipToDatasetRequest } from '../../services/api';
import { blobToBase64, decodeAnyAudioFileToWavBlob } from '../../utils/wavRecorder';

interface AppendClipModalProps {
  open: boolean;
  datasetId: DatasetId;
  datasetLabel: string;
  existingClasses: string[];
  onClose: () => void;
  onAppended: () => void;
}

export function AppendClipModal({
  open,
  datasetId,
  datasetLabel,
  existingClasses,
  onClose,
  onAppended,
}: AppendClipModalProps) {
  const [className, setClassName] = useState(existingClasses[0] ?? 'new_class');
  const [customClassMode, setCustomClassMode] = useState(existingClasses.length === 0);
  const [fold, setFold] = useState<number | 'auto'>('auto');
  const [fileName, setFileName] = useState('');
  const [wavBase64, setWavBase64] = useState('');
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [decoding, setDecoding] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fileRef = useRef<HTMLInputElement | null>(null);
  const recorder = useAudioRecorder();

  if (!open) return null;

  const resetForm = () => {
    setFileName('');
    setWavBase64('');
    setPreviewUrl(null);
    setError(null);
  };

  const handleFile = async (file: File) => {
    setError(null);
    setDecoding(true);
    try {
      let targetBlob: Blob = file;
      let targetName = file.name;
      if (!file.name.toLowerCase().endsWith('.wav')) {
        targetBlob = await decodeAnyAudioFileToWavBlob(file);
        targetName = `${file.name.replace(/\.[^.]+$/, '') || 'clip'}.wav`;
      }
      const b64 = await blobToBase64(targetBlob);
      setFileName(targetName);
      setWavBase64(b64);
      setPreviewUrl(URL.createObjectURL(targetBlob));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to decode audio file.');
    } finally {
      setDecoding(false);
    }
  };

  const handleRecordToggle = async () => {
    setError(null);
    if (recorder.isRecording) {
      const captured = await recorder.stopRecording();
      if (captured) {
        setFileName(captured.fileName);
        setWavBase64(captured.wavBase64);
        setPreviewUrl(captured.previewUrl);
      }
    } else {
      await recorder.startRecording();
    }
  };

  const handleSubmit = async () => {
    setError(null);
    if (!wavBase64) {
      setError('Upload an audio file or record via microphone first.');
      return;
    }
    if (!className.trim()) {
      setError('Enter or select a valid class label.');
      return;
    }
    setSubmitting(true);
    try {
      await appendClipToDatasetRequest(datasetId, {
        fileName: fileName || 'appended_clip.wav',
        className: className.trim(),
        fold: fold === 'auto' ? undefined : fold,
        wavBase64,
      });
      resetForm();
      onAppended();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to append clip to dataset.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-xs p-4"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Append labeled clip to dataset"
    >
      <div
        data-testid="append-clip-modal"
        className="w-full max-w-lg rounded-2xl border border-slate-200 dark:border-white/[0.12] bg-white dark:bg-[#12151C] shadow-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-200 dark:border-white/[0.08] px-5 py-4">
          <div>
            <h2 className="font-display text-sm font-bold text-slate-900 dark:text-slate-100">
              Append Labeled Clip to {datasetLabel}
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Upload any audio format or record live via microphone for active learning
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close"
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          {(error || recorder.error) && (
            <div className="flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{error || recorder.error}</span>
            </div>
          )}

          {/* Upload or Mic */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              disabled={decoding || recorder.isRecording}
              className="flex flex-col items-center justify-center gap-1.5 rounded-xl border border-dashed border-slate-300 dark:border-white/[0.14] bg-slate-50 dark:bg-[#0D1017] p-4 text-xs hover:border-violet-500 transition-colors"
            >
              <Upload className="h-5 w-5 text-violet-500" />
              <span className="font-medium text-slate-800 dark:text-slate-200">
                {decoding ? 'Decoding...' : 'Upload Audio File'}
              </span>
              <span className="text-[10px] text-slate-500">WAV, MP3, M4A, OGG, WebM</span>
            </button>

            <input
              ref={fileRef}
              type="file"
              accept=".wav,.mp3,.m4a,.ogg,.webm,.flac,audio/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleFile(f);
                e.target.value = '';
              }}
            />

            <button
              type="button"
              onClick={() => void handleRecordToggle()}
              className={`flex flex-col items-center justify-center gap-1.5 rounded-xl border p-4 text-xs transition-colors ${
                recorder.isRecording
                  ? 'border-red-500 bg-red-500/10 text-red-600 dark:text-red-300'
                  : 'border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] text-slate-800 dark:text-slate-200 hover:border-violet-500'
              }`}
            >
              {recorder.isRecording ? (
                <>
                  <Square className="h-5 w-5 fill-current" />
                  <span className="font-semibold">Stop ({recorder.recordingSeconds.toFixed(1)}s)</span>
                  <span className="text-[10px]">Tap to capture WAV</span>
                </>
              ) : (
                <>
                  <Mic className="h-5 w-5 text-blue-500" />
                  <span className="font-medium">Record Microphone</span>
                  <span className="text-[10px] text-slate-500">Capture live sample</span>
                </>
              )}
            </button>
          </div>

          {previewUrl && (
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/5 p-3 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono font-medium text-emerald-700 dark:text-emerald-300 truncate">
                  Ready: {fileName}
                </span>
                <button
                  type="button"
                  onClick={resetForm}
                  className="text-[11px] text-slate-500 hover:text-red-500"
                >
                  Clear
                </button>
              </div>
              <audio controls src={previewUrl} className="w-full h-8" />
            </div>
          )}

          {/* Label & Fold */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="sm:col-span-2 space-y-1">
              <div className="flex items-center justify-between">
                <label className="text-xs font-medium text-slate-700 dark:text-slate-300">
                  Class Label
                </label>
                {existingClasses.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setCustomClassMode((m) => !m)}
                    className="text-[11px] text-violet-600 dark:text-violet-400 hover:underline"
                  >
                    {customClassMode ? 'Pick existing' : 'New class'}
                  </button>
                )}
              </div>
              {customClassMode ? (
                <input
                  type="text"
                  value={className}
                  onChange={(e) => setClassName(e.target.value)}
                  placeholder="e.g. swipe_up"
                  className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-3 py-1.5 text-xs text-slate-900 dark:text-slate-100"
                />
              ) : (
                <select
                  value={className}
                  onChange={(e) => setClassName(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-3 py-1.5 text-xs text-slate-900 dark:text-slate-100"
                >
                  {existingClasses.map((cls) => (
                    <option key={cls} value={cls}>
                      {cls}
                    </option>
                  ))}
                </select>
              )}
            </div>

            <div className="space-y-1">
              <label className="text-xs font-medium text-slate-700 dark:text-slate-300">
                Fold Assignment
              </label>
              <select
                value={fold === 'auto' ? 'auto' : String(fold)}
                onChange={(e) => setFold(e.target.value === 'auto' ? 'auto' : Number(e.target.value))}
                className="w-full rounded-lg border border-slate-200 dark:border-white/[0.1] bg-slate-50 dark:bg-[#0D1017] px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100"
              >
                <option value="auto">Auto (Balanced)</option>
                {[1, 2, 3, 4, 5].map((f) => (
                  <option key={f} value={String(f)}>
                    Fold {f}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-slate-200 dark:border-white/[0.08] px-5 py-3.5 bg-slate-50/70 dark:bg-[#0D1017]">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-200 dark:border-white/[0.1] px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/[0.06]"
          >
            Cancel
          </button>
          <button
            type="button"
            data-testid="submit-append-clip-btn"
            disabled={submitting || !wavBase64}
            onClick={() => void handleSubmit()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-violet-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-violet-500 disabled:opacity-50"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>{submitting ? 'Appending...' : 'Append to Dataset'}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
