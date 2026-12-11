import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import {
  getDatasetOverview,
  inspectAudio,
  listStandaloneTestFiles,
  predictFromDatasetFile,
  predictFromWavBuffer,
  resolveSafeAudioPath,
  retrainModel,
  type DatasetId,
} from './server/datasetService.ts';

const PORT = Number(process.env.PORT || 3000);
const HOST = '0.0.0.0';
const isProd = process.env.NODE_ENV === 'production';

function parseDatasetId(raw: unknown): DatasetId {
  return raw === 'dataset' ? 'dataset' : 'datasetM2';
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok' });
  });

  app.get('/api/datasets/:datasetId', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      const overview = getDatasetOverview(datasetId);
      res.json(overview);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Failed to load dataset' });
    }
  });

  app.get('/api/test-files', (_req, res) => {
    try {
      res.json({ files: listStandaloneTestFiles() });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Failed to list test files' });
    }
  });

  app.get('/api/audio', (req, res) => {
    try {
      const rel = typeof req.query.path === 'string' ? req.query.path : '';
      if (!rel) {
        return res.status(400).json({ error: 'Missing path query parameter' });
      }
      const fullPath = resolveSafeAudioPath(rel);
      if (!fs.existsSync(fullPath)) {
        return res.status(404).json({ error: 'Audio file not found' });
      }
      const stat = fs.statSync(fullPath);
      const range = req.headers.range;

      if (range) {
        const parts = range.replace(/bytes=/, '').split('-');
        const start = Number.parseInt(parts[0], 10);
        const end = parts[1] ? Number.parseInt(parts[1], 10) : stat.size - 1;
        const chunkSize = end - start + 1;
        res.writeHead(206, {
          'Content-Range': `bytes ${start}-${end}/${stat.size}`,
          'Accept-Ranges': 'bytes',
          'Content-Length': chunkSize,
          'Content-Type': 'audio/wav',
        });
        fs.createReadStream(fullPath, { start, end }).pipe(res);
      } else {
        res.writeHead(200, {
          'Content-Length': stat.size,
          'Content-Type': 'audio/wav',
          'Accept-Ranges': 'bytes',
        });
        fs.createReadStream(fullPath).pipe(res);
      }
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Invalid audio request' });
    }
  });

  app.get('/api/inspect', (req, res) => {
    try {
      const rel = typeof req.query.path === 'string' ? req.query.path : '';
      if (!rel) {
        return res.status(400).json({ error: 'Missing path query parameter' });
      }
      const result = inspectAudio(rel);
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to inspect audio' });
    }
  });

  app.post('/api/predict', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const filePath = typeof req.body?.filePath === 'string' ? req.body.filePath : '';
      const wavBase64 = typeof req.body?.wavBase64 === 'string' ? req.body.wavBase64 : '';
      const fileName = typeof req.body?.fileName === 'string' ? req.body.fileName : 'recording.wav';

      if (wavBase64) {
        const stripped = wavBase64.includes(',') ? wavBase64.split(',')[1] : wavBase64;
        const buffer = Buffer.from(stripped, 'base64');
        const result = predictFromWavBuffer(datasetId, fileName, buffer);
        return res.json(result);
      }

      if (filePath) {
        const result = predictFromDatasetFile(datasetId, filePath);
        return res.json(result);
      }

      return res.status(400).json({ error: 'Provide either filePath or wavBase64' });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Prediction failed' });
    }
  });

  app.post('/api/train', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const epochs = typeof req.body?.epochs === 'number' ? req.body.epochs : undefined;
      const batchSize = typeof req.body?.batchSize === 'number' ? req.body.batchSize : undefined;
      const learningRate = typeof req.body?.learningRate === 'number' ? req.body.learningRate : undefined;
      const summary = retrainModel(datasetId, { epochs, batchSize, learningRate });
      res.json({ model: summary });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Training failed' });
    }
  });

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, HOST, () => {
    console.log(`Find App by Sound ML server listening on http://${HOST}:${PORT}`);
  });
}

startServer();
