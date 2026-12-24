# Find App by Sound ML — SoundML Studio

An interactive full-stack TypeScript **AI Audio Intelligence & Data Analytics Studio** migrated from `IsmayilOfficial/Find_App_by_SoundML`. It extracts **40-band Mel-Frequency Cepstral Coefficients (MFCCs)**, **Log-Mel spectrograms**, and **frame-level MFCC heatmaps** directly from `.wav` recordings, and trains a **Sequential Multilayer Perceptron (MLP)** neural network to classify mobile touch gestures and application categories by sound.

---

## Walkthrough Video

A recorded end-to-end walkthrough of the running application covering all six workspaces, theme toggling, command palette navigation, real-time audio classification, corpus switching, live model training, dataset auditing, local diagnostics, and report exports.

![SoundML Studio Full Walkthrough Preview](./docs/videos/soundml-walkthrough.gif)

**[Watch / Download Full-Resolution Walkthrough Video (MP4 — 1.9 MB)](./docs/videos/soundml-walkthrough.mp4)**

### Walkthrough Chapters

| Chapter | What It Demonstrates |
|---|---|
| **1. Overview Dashboard & Dark/Light Theme** | Live corpus KPIs, validation accuracy/loss curves, class distribution, latest inference summary, and persistent dark/light theme toggling. |
| **2. Global Search & Command Palette (`⌘K`)** | Keyboard-accessible palette for jumping between workspaces, switching active datasets, and classifying `.wav` clips. |
| **3. Audio Intelligence Studio & DSP** | Selecting `whatsappTest.wav`, inspecting softmax class probabilities, zoomable waveform, Log-Mel spectrogram, 40-band MFCC frame heatmap, and mean MFCC input vector. |
| **4. Switch Corpus to App Categories** | Switching live between **Touch Gestures (`datasetM2`)** and **App Categories (`dataset`)** with automatic re-classification and model reloading. |
| **5. ML Laboratory — Live Training & Metrics** | Starting an asynchronous epoch-by-epoch training job, stopping early while keeping the best validation checkpoint, and reviewing the confusion matrix and per-class Precision/Recall/F1. |
| **6. Dataset Explorer & Quality Audit** | Viewing the composite Dataset Health Score (`Completeness`, `Uniqueness`, `Consistency`, `Balance`), duplicate groups, statistical outliers, and CSV/JSON export controls. |
| **7. AI Data Analyst Diagnostics** | Reviewing local deterministic statistical diagnostics over measured validation curves, class imbalance, confusion pairs, and hyperparameter recommendations. |
| **8. Reports, Comparisons & PDF Export** | Comparing saved experiment runs side by side, reviewing inference logs, and exporting structured PDF/CSV/Markdown reports. |

---

## Screenshots & Workspace Explanations

### 1. Overview Dashboard (Dark & Light Themes)
Displays real-time metrics sourced from the active dataset and trained MLP model: total audio samples, target classes, composite dataset health score, validation accuracy and loss, training status, class distribution bars, latest prediction probabilities, recent experiments, and the live activity feed.

**Dark Theme (Default)**
![Overview Dashboard Dark Theme](./docs/screenshots/01-dashboard-dark.png)

**Light Theme (Persistent via `localStorage`)**
![Overview Dashboard Light Theme](./docs/screenshots/02-dashboard-light.png)

### 2. Global Search & Command Palette (`⌘K` / `Ctrl+K`)
Quickly jump to any workspace, toggle between `datasetM2` and `dataset`, or search and classify standalone test clips and indexed corpus rows using the keyboard.

![Global Search and Command Palette](./docs/screenshots/03-command-palette.png)

### 3. Audio Intelligence Studio
Classify standalone `.wav` clips from `dataset/audio/`, drag-and-drop uploaded `.wav` files (up to `25 MB`), or live microphone recordings. Inspect WAV header metadata (sample rate, channels, bit depth, RMS energy, raw vs. normalized bounds), softmax class probabilities, interactive playback, and deep DSP visualizations.

**Audio Input, Playback & Softmax Classification**
![Audio Intelligence Studio Overview](./docs/screenshots/04-audio-studio.png)

**Zoomable Waveform, Log-Mel Spectrogram, 40-Band MFCC Heatmap & Feature Vector**
Every chart visualizes the exact DSP tensors computed server-side by `server/audio.ts` — including peak-normalized waveform gain overlay, dB-scaled Log-Mel spectrogram (`128` Mel bins grouped to `48` display bands), hover-inspectable frame-by-frame MFCC heatmap, and the mean `40`-MFCC vector fed into the neural network.

![Audio Intelligence Studio DSP Visualizations](./docs/screenshots/05-audio-studio-dsp.png)

### 4. Machine Learning Laboratory
Configure training hyperparameters (`epochs`, `batchSize`, `learningRate`, optional experiment label) and select between the preserved default **Sequential MLP (`40 → 256 → 256 → N`)** or optional **Compact MLP (`40 → 128 → 64 → N`)** and **Deep MLP (`40 → 512 → 256 → 128 → N`)** architectures. Supports non-blocking async training with live progress, early **Stop** (retaining the best validation-loss checkpoint), **Reset Default**, and snapshot saving.

**Training Controls, Live Accuracy/Loss Curves & Summary Metrics**
![ML Laboratory Training Controls and Curves](./docs/screenshots/06-ml-lab.png)

**Confusion Matrix, Per-Class Precision/Recall/F1, Network Topology & Run History**
![ML Laboratory Confusion Matrix and Topology](./docs/screenshots/07-ml-lab-matrix.png)

### 5. Dataset Explorer & Quality Audit
Browse, search, sort, and paginate every row in `datasetM2.csv` and `dataset.csv`. Automatically audits:
- **Missing audio files** referenced in the CSV.
- **Duplicate records** sharing the same fold and filename (`142` duplicate entries across `62` groups in `datasetM2.csv`).
- **Statistical outliers** flagged beyond `±2.7σ` in duration or MFCC norm, or near-silent RMS energy (`< 0.0001`).

Includes inline audio preview, one-click inspection in the Audio Studio, and filtered **CSV / JSON** export.

![Dataset Explorer and Quality Audit](./docs/screenshots/08-dataset-explorer.png)

### 6. AI Data Analyst (Local Statistical Diagnostics)
A transparent, deterministic diagnostic engine computed strictly over **measured** model weights, confusion matrices, epoch curves, and acoustic quality statistics (no external generative AI call required). Surfaces generalization gaps, class imbalance ratios, confusion pairs, actionable hyperparameter guidance, latest prediction margin explanations, and exportable Markdown summaries.

![AI Data Analyst Diagnostics](./docs/screenshots/09-ai-analyst.png)

### 7. Experiments & Reports
Compare any two saved training runs side by side with metric deltas (`Test Accuracy`, `Macro F1`, `Validation Loss`, `Epochs / Best Epoch`), manage saved experiment logs, review session inference history, export dataset CSVs or prediction logs, print reports, or download a pure-TypeScript generated **PDF 1.4 technical report**.

![Experiments and Reports](./docs/screenshots/10-reports.png)

### 8. Responsive Mobile Layout (`390 × 844`)
Adapts cleanly to tablet and mobile screens with compact top-bar dataset labels and a slide-out navigation drawer.

![Mobile Dashboard Layout](./docs/screenshots/11-mobile-dashboard.png)

---

## How the Pipeline Works

### 1. Audio DSP & Feature Extraction (`server/audio.ts`)
Pure TypeScript implementation replicating `WavFileHelper` and Librosa preprocessing:
- **RIFF/WAVE Header Parsing & Validation**: Verifies RIFF/WAVE signature, max `25 MB` upload size, channel count, sample rate, bit depth (`8`/`16`/`24`/`32`-bit PCM or IEEE float), duration, RMS energy, zero-crossing rate, and raw min/max bounds.
- **Channel Merging & Normalization**: Averages multi-channel audio into mono and normalizes amplitude to `[-1, 1]`.
- **Resampling**: Linearly resamples incoming audio to `22,050 Hz`.
- **40-Band MFCC & Spectral Extraction**: Applies a `2048`-sample Hann window (`512` hop), Cooley-Tukey radix-2 FFT power spectrum, `128`-band Mel filterbank, log-power dB scaling (`top_db = 80`), and orthonormal Type-II DCT to produce:
  - Mean-pooled `40`-dimensional MFCC vector (model input)
  - Frame-by-frame `40`-band MFCC heatmap (up to `64` frames)
  - Log-Mel spectrogram (`64 × 48` display matrix)
  - Standard preview (`160` pts) & zoomable envelope (`720` pts) waveforms

### 2. Neural Network Engine (`server/mlp.ts`)
- **Default Architecture (`basic_mlp`)**: Preserves the original `40 → Dense(256, relu) → Dropout(0.5) → Dense(256, relu) → Dropout(0.5) → Dense(numClasses, softmax)` network (`77,573` trainable parameters for 5 classes).
- **Optional Architectures**: `compact_mlp` (`40 → 128 → 64 → N`) and `deep_mlp` (`40 → 512 → 256 → 128 → N`).
- **Training & Evaluation**: Deterministic `80/20` split (`seed = 42`), training-only feature standardization, Glorot uniform initialization, Adam optimizer, categorical cross-entropy loss, best validation-loss checkpoint restoration, async chunked epoch yielding with early cancellation, confusion matrix, and per-class/macro/weighted Precision, Recall, and F1-score.

### 3. Supported Datasets
- **Touch Gestures (`dataset/datasetM2.csv`)**: `207` labeled audio records across `5` classes (`double_tap`, `long_tap`, `swipe`, `tap`, `zoom`).
- **App Categories (`dataset/dataset.csv`)**: `127` indexed audio records (`123` available `.wav` files, `4` missing entries skipped gracefully) across `5` classes (`Education`, `Shopping`, `game`, `social media`, `travel`).

---

## API Endpoints (`server.ts`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Server health check |
| `GET` | `/api/datasets/:datasetId` | Returns CSV rows, class counts, quality audit, trained model summary, and architecture specs |
| `GET` | `/api/datasets/:datasetId/quality` | Returns detailed missing, duplicate, outlier, and health score breakdown |
| `GET` | `/api/datasets/:datasetId/export` | Downloads filtered dataset rows as `csv` or `json` |
| `GET` | `/api/test-files` | Lists standalone `.wav` clips in `dataset/audio/` |
| `GET` | `/api/audio?path=...` | Streams `.wav` audio with HTTP byte-range support |
| `GET` | `/api/inspect?path=...` | Returns WAV properties, waveform envelope, 40-MFCC vector, heatmap, and spectrogram |
| `POST` | `/api/predict` | Runs MLP inference on a dataset file path or base64 `.wav` upload/recording |
| `POST` | `/api/train` | Synchronously retrains the MLP model with custom options |
| `POST` | `/api/train/start` | Starts a non-blocking async training job and returns its `jobId` |
| `GET` | `/api/train/status/:jobId` | Polls live epoch metrics and completion state for a training job |
| `POST` | `/api/train/stop/:jobId` | Signals early stop (retains best validation checkpoint) |
| `POST` | `/api/train/reset` | Resets the active dataset model to default Sequential MLP baseline |
| `GET` / `POST` / `DELETE` | `/api/experiments`, `/api/experiments/:id` | List, save custom snapshots, or delete experiment records |
| `GET` | `/api/predictions/history` | Returns logged real inference history |
| `GET` | `/api/activity` | Returns recent training, prediction, export, and experiment events |
| `POST` | `/api/analyst` | Generates deterministic local statistical diagnostic report |

---

## Project Structure

```text
├── docs/
│   ├── screenshots/       # Real captured UI screenshots across desktop & mobile
│   └── videos/            # Recorded walkthrough video (MP4) & inline preview (GIF)
├── dataset/               # Touch Gestures (datasetM2.csv), App Categories (dataset.csv) & WAV audio
├── server/
│   ├── audio.ts           # RIFF/WAVE parser, resampling, STFT/Mel spectrogram & 40-MFCC extractor
│   ├── mlp.ts             # Multi-architecture MLP trainer (sync & async) + Precision/Recall/F1
│   ├── analytics.ts       # Dataset quality audit & deterministic local diagnostic report engine
│   ├── datasetService.ts  # Caching, job management, experiment/history stores & CSV/JSON export
│   └── *.test.ts          # Unit tests (node:test)
├── src/
│   ├── components/
│   │   ├── charts/        # Zoomable waveform, spectrogram canvas, MFCC heatmap & SVG training charts
│   │   └── layout/        # Collapsible Sidebar, TopBar & Cmd+K CommandPalette
│   ├── hooks/             # Persistent theme hook & microphone WAV recorder hook
│   ├── services/api.ts    # Typed frontend API client
│   ├── utils/             # WAV encoder, file download helper & pure-TS PDF 1.4 generator
│   └── views/             # Dashboard, AudioStudio, MlLab, DatasetExplorer, AiAnalyst & Reports
└── server.ts              # Express server + Vite middleware (with WebSocket-free dev client handler)
```

---

## Getting Started & Tests

```bash
npm install
npm run dev
```

Run backend DSP, ML, and analytics unit tests:

```bash
npx --yes tsx --test server/*.test.ts
```

Type-check and build for production:

```bash
npm run lint
npm run build
NODE_ENV=production npm start
```