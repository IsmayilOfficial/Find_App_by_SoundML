# Find App by Sound ML

An interactive full-stack TypeScript web application migrated from the `IsmayilOfficial/Find_App_by_SoundML` audio classification pipeline. It extracts **40-band Mel-Frequency Cepstral Coefficients (MFCCs)** directly from `.wav` audio recordings and trains a **Sequential Multilayer Perceptron (MLP)** neural network to classify mobile touch gestures and application categories by sound.

---

## Screenshots

### Sound Predictor
Classify standalone `.wav` clips from `dataset/audio/`, uploaded `.wav` files, or live microphone recordings, and inspect `WavFileHelper` audio properties, normalized mono waveforms, and 40-MFCC feature vectors.

![Sound Predictor](./src/assets/images/sound_predictor_ui_1797029351001.jpg)

### MLP Architecture & Training
Inspect the `40 → 256 → 256 → 5` Sequential MLP layer summary (`77,573` trainable parameters), view epoch-by-epoch training/validation accuracy and loss curves, analyze the test-split confusion matrix, and retrain with custom hyperparameters.

![MLP Architecture and Training](./src/assets/images/mlp_training_ui_1797029352554.jpg)

### Dataset & Preprocessing Explorer
Browse the indexed metadata rows from `datasetM2.csv` and `dataset.csv`, filter by class or fold, check file availability, and jump directly into inspection and prediction for any sample.

![Dataset and Preprocessing Explorer](./src/assets/images/dataset_explorer_ui_1797029352941.jpg)

---

## How the Pipeline Works

### 1. Audio Preprocessing (`server/audio.ts`)
Replicates `WavFileHelper` and Librosa preprocessing in pure TypeScript:
- **RIFF/WAVE Header Parsing**: Reads channel count, sample rate, bit depth (`8`/`16`/`24`/`32`-bit PCM or IEEE float), duration, and raw PCM min/max bounds.
- **Channel Merging & Normalization**: Averages multi-channel audio into mono and normalizes amplitude to `[-1, 1]`.
- **Resampling**: Resamples incoming audio to `22,050 Hz`.
- **40-Band MFCC Extraction**: Applies a `2048`-sample Hann window with `512`-sample hop length, Cooley-Tukey radix-2 FFT power spectrum, a `128`-band Mel filterbank, log-power dB scaling (`top_db = 80`), orthonormal Type-II DCT, and mean pooling across time frames to produce a `40`-dimensional feature vector.

### 2. Sequential MLP Classifier (`server/mlp.ts`)
Replicates the Keras Sequential neural network architecture:
- **Input**: `40` standardized MFCC features (per-feature mean and standard deviation computed on the training split only).
- **Hidden Layer 1**: `Dense(256)` + `ReLU` + `Dropout(0.5)` (`10,496` params)
- **Hidden Layer 2**: `Dense(256)` + `ReLU` + `Dropout(0.5)` (`65,792` params)
- **Output Layer**: `Dense(5)` + `Softmax` (`1,285` params — `77,573` total trainable params)
- **Training**: Deterministic `80/20` train/test split (`seed = 42`), Glorot uniform weight initialization, Adam optimizer, categorical cross-entropy loss, and best validation-loss checkpoint restoration.

### 3. Supported Datasets
Switch between the two repository datasets directly in the header:
- **Touch Gestures (`dataset/datasetM2.csv`)**: `207` labeled audio records across `5` classes (`double_tap`, `long_tap`, `swipe`, `tap`, `zoom`).
- **App Categories (`dataset/dataset.csv`)**: `127` indexed audio records (`123` available `.wav` files, `4` missing entries skipped gracefully) across `5` classes (`Education`, `Shopping`, `game`, `social media`, `travel`).

---

## API Endpoints (`server.ts`)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check endpoint |
| `GET` | `/api/datasets/:datasetId` | Returns CSV metadata, class distribution, and trained MLP summary (`datasetM2` or `dataset`) |
| `GET` | `/api/test-files` | Lists standalone `.wav` clips in `dataset/audio/` |
| `GET` | `/api/audio?path=...` | Streams `.wav` audio with HTTP byte-range support |
| `GET` | `/api/inspect?path=...` | Returns `WavProperties`, waveform preview, and 40-MFCC vector |
| `POST` | `/api/predict` | Runs MLP inference on a dataset file path or base64 `.wav` upload/recording |
| `POST` | `/api/train` | Retrains the MLP classifier with custom `epochs`, `batchSize`, and `learningRate` |

---

## Tech Stack & Project Structure

- **Frontend**: React 19, Vite 6, Tailwind CSS v4, Lucide icons, custom SVG charts (`src/App.tsx`, `src/components/Charts.tsx`, `src/utils/wavRecorder.ts`)
- **Backend**: Node.js 22, Express (`server.ts`, `server/audio.ts`, `server/mlp.ts`, `server/datasetService.ts`)

## Getting Started

```bash
npm install
npm run dev
```

For production builds:

```bash
npm run build
NODE_ENV=production npm start
```