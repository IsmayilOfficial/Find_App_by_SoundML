import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  decodeAndExtractWav,
  parseWavHeadersAndMono,
  resampleLinear,
} from './audio.ts';

function buildSyntheticPcmWav(options: {
  sampleRate: number;
  numChannels: number;
  durationSec: number;
  freqHz: number;
}): Buffer {
  const { sampleRate, numChannels, durationSec, freqHz } = options;
  const frameCount = Math.floor(sampleRate * durationSec);
  const bytesPerSample = 2;
  const blockAlign = numChannels * bytesPerSample;
  const dataSize = frameCount * blockAlign;
  const buffer = Buffer.alloc(44 + dataSize);

  buffer.write('RIFF', 0, 'ascii');
  buffer.writeUInt32LE(36 + dataSize, 4);
  buffer.write('WAVE', 8, 'ascii');
  buffer.write('fmt ', 12, 'ascii');
  buffer.writeUInt32LE(16, 16);
  buffer.writeUInt16LE(1, 20); // PCM
  buffer.writeUInt16LE(numChannels, 22);
  buffer.writeUInt32LE(sampleRate, 24);
  buffer.writeUInt32LE(sampleRate * blockAlign, 28);
  buffer.writeUInt16LE(blockAlign, 32);
  buffer.writeUInt16LE(16, 34);
  buffer.write('data', 36, 'ascii');
  buffer.writeUInt32LE(dataSize, 40);

  for (let i = 0; i < frameCount; i++) {
    const val = Math.sin((2 * Math.PI * freqHz * i) / sampleRate) * 0.6;
    const pcm = Math.round(val * 32767);
    for (let ch = 0; ch < numChannels; ch++) {
      buffer.writeInt16LE(pcm, 44 + i * blockAlign + ch * 2);
    }
  }
  return buffer;
}

describe('audio DSP pipeline', () => {
  it('parses stereo 44.1kHz PCM WAV headers and normalizes mono samples', () => {
    const wav = buildSyntheticPcmWav({
      sampleRate: 44100,
      numChannels: 2,
      durationSec: 0.4,
      freqHz: 440,
    });

    const { properties, mono } = parseWavHeadersAndMono(wav);
    assert.equal(properties.numChannels, 2);
    assert.equal(properties.sampleRate, 44100);
    assert.equal(properties.bitDepth, 16);
    assert.ok(Math.abs(properties.durationSeconds - 0.4) < 0.01);
    assert.ok(properties.normalizedMax <= 1 && properties.normalizedMin >= -1);
    assert.ok(properties.rmsEnergy > 0.3);
    assert.equal(mono.length, properties.sampleCount);
  });

  it('resamples to 22.05kHz and produces 40 MFCCs, heatmap, and spectrogram without NaNs', () => {
    const wav = buildSyntheticPcmWav({
      sampleRate: 44100,
      numChannels: 1,
      durationSec: 0.6,
      freqHz: 880,
    });

    const decoded = decodeAndExtractWav(wav);
    assert.equal(decoded.mfcc.length, 40);
    assert.ok(decoded.mfcc.every((v) => Number.isFinite(v)));
    assert.ok(decoded.waveformEnvelope.length >= 100);
    assert.ok(decoded.mfccHeatmap.frames > 0);
    assert.equal(decoded.mfccHeatmap.coefficients, 40);
    assert.equal(decoded.mfccHeatmap.values[0].length, 40);
    assert.ok(decoded.spectrogram.frames > 0);
    assert.equal(decoded.spectrogram.bins, 48);
    assert.ok(decoded.spectrogram.values[0].every((v) => Number.isFinite(v)));

    const resampled = resampleLinear(new Float32Array(4410), 44100, 22050);
    assert.equal(resampled.length, 2205);
  });

  it('rejects non-RIFF payloads cleanly', () => {
    assert.throws(() => parseWavHeadersAndMono(Buffer.from('not a wav file at all')), /too small|RIFF/i);
  });
});
