# Find App by Sound ML

Web application migrated from the `IsmayilOfficial/Find_App_by_SoundML` Jupyter Notebook / Keras audio classification pipeline to TypeScript, React, Vite, and Express.

## Features

- **WAV Audio Preprocessing (`WavFileHelper` equivalent)**: Parses RIFF/WAVE headers (channel count, sample rate, bit depth, PCM min/max), merges channels to mono normalized in `[-1, 1]`, resamples to `22,050 Hz`, and extracts 40-band MFCC mean feature vectors.
- **Sequential MLP Neural Network**: Implements the `40 → 256 (ReLU + Dropout 0.5) → 256 (ReLU + Dropout 0.5) → 5 (Softmax)` MLP (`77,573` parameters) with Adam optimization, `80/20` train/test split, best validation-loss checkpointing, and live retraining controls.
- **Dual Dataset Support**:
  - `dataset/datasetM2.csv` — Touch Gesture Classifier (`double_tap`, `long_tap`, `swipe`, `tap`, `zoom`)
  - `dataset/dataset.csv` — App Category Classifier (`Education`, `Shopping`, `game`, `social media`, `travel`)
- **Live Sound Predictor**: Play and classify standalone `.wav` clips from `dataset/audio/`, inspect dataset fold samples, upload custom `.wav` files, or record live microphone audio.

## Running

```bash
npm install
npm run dev
```