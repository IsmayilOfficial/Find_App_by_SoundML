import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import {
  appendClipToDataset,
  buildDiagnosticAnalysis,
  computeDatasetPca,
  deleteCustomDataset,
  deleteExperiment,
  excludeAllOutliers,
  exportFilteredDataset,
  exportTrainedModelJson,
  getDatasetOverview,
  getDatasetQuality,
  getGridSearchStatus,
  getLatestGridSearchForDataset,
  getTrainingJobStatus,
  importCustomDataset,
  inspectAudio,
  isValidDatasetId,
  listActivityFeed,
  listAvailableDatasets,
  listExperiments,
  listPredictionHistory,
  listStandaloneTestFiles,
  predictBatchAudio,
  predictFromDatasetFile,
  predictFromWavBuffer,
  promoteGridSearchResult,
  relabelDatasetRow,
  resetDatasetCuration,
  resetModelToBaseline,
  resolveSafeAudioPath,
  retrainModel,
  saveCustomExperiment,
  setRowExcluded,
  startAsyncTraining,
  startGridSearch,
  stopGridSearch,
  stopTrainingJob,
  type DatasetId,
} from './server/datasetService.ts';
import type { ModelArchitectureId, SplitStrategy } from './server/mlp.ts';

const PORT = Number(process.env.PORT || 3000);
const HOST = '0.0.0.0';
const isProd = process.env.NODE_ENV === 'production';

function parseDatasetId(raw: unknown): DatasetId {
  if (typeof raw === 'string' && isValidDatasetId(raw)) {
    return raw;
  }
  return 'datasetM2';
}

function parseArchitectureId(raw: unknown): ModelArchitectureId {
  if (raw === 'compact_mlp' || raw === 'deep_mlp') return raw;
  return 'basic_mlp';
}

function parseSplitStrategy(raw: unknown): SplitStrategy {
  if (raw === 'random_80_20' || raw === 'kfold_cv' || raw === 'deduplicated_80_20') {
    return raw;
  }
  return 'deduplicated_80_20';
}

function parseCvFolds(raw: unknown): number | undefined {
  if (typeof raw !== 'number' || !Number.isFinite(raw)) return undefined;
  return Math.max(2, Math.min(10, Math.round(raw)));
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '60mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok' });
  });

  app.get('/api/datasets', (_req, res) => {
    try {
      res.json({ datasets: listAvailableDatasets() });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Failed to list datasets' });
    }
  });

  app.post('/api/datasets/import', (req, res) => {
    try {
      const name = typeof req.body?.name === 'string' ? req.body.name : '';
      const description = typeof req.body?.description === 'string' ? req.body.description : undefined;
      const samples = Array.isArray(req.body?.samples) ? req.body.samples : [];
      const result = importCustomDataset({ name, description, samples });
      res.status(201).json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Dataset import failed' });
    }
  });

  app.delete('/api/datasets/:datasetId', (req, res) => {
    try {
      const removed = deleteCustomDataset(req.params.datasetId);
      if (!removed) {
        return res.status(404).json({ error: 'Custom dataset not found' });
      }
      res.json({ deleted: true });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to delete dataset' });
    }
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

  app.get('/api/datasets/:datasetId/quality', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      res.json(getDatasetQuality(datasetId));
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Failed to inspect dataset quality' });
    }
  });

  app.get('/api/datasets/:datasetId/pca', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      const activeClipPath = typeof req.query.activeClipPath === 'string' ? req.query.activeClipPath : undefined;
      res.json(computeDatasetPca(datasetId, activeClipPath));
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Failed to compute PCA projection' });
    }
  });

  app.post('/api/datasets/:datasetId/curation/relabel', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      const relativePath = typeof req.body?.relativePath === 'string' ? req.body.relativePath : '';
      const newClassName = typeof req.body?.newClassName === 'string' ? req.body.newClassName : '';
      res.json(relabelDatasetRow(datasetId, relativePath, newClassName));
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to relabel clip' });
    }
  });

  app.post('/api/datasets/:datasetId/curation/exclude', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      const relativePath = typeof req.body?.relativePath === 'string' ? req.body.relativePath : '';
      const excluded = Boolean(req.body?.excluded);
      res.json(setRowExcluded(datasetId, relativePath, excluded));
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to update clip exclusion' });
    }
  });

  app.post('/api/datasets/:datasetId/curation/exclude-outliers', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      res.json(excludeAllOutliers(datasetId));
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to exclude outliers' });
    }
  });

  app.post('/api/datasets/:datasetId/curation/append', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      const fileName = typeof req.body?.fileName === 'string' ? req.body.fileName : 'clip.wav';
      const className = typeof req.body?.className === 'string' ? req.body.className : '';
      const fold = typeof req.body?.fold === 'number' ? req.body.fold : undefined;
      const wavBase64 = typeof req.body?.wavBase64 === 'string' ? req.body.wavBase64 : '';
      res.status(201).json(appendClipToDataset(datasetId, { fileName, className, fold, wavBase64 }));
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to append clip' });
    }
  });

  app.post('/api/datasets/:datasetId/curation/reset', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      res.json(resetDatasetCuration(datasetId));
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to reset curation' });
    }
  });

  app.get('/api/datasets/:datasetId/export', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      const format = req.query.format === 'json' ? 'json' : 'csv';
      const exported = exportFilteredDataset(datasetId, {
        format,
        className: typeof req.query.className === 'string' ? req.query.className : undefined,
        fold: typeof req.query.fold === 'string' ? req.query.fold : undefined,
        search: typeof req.query.search === 'string' ? req.query.search : undefined,
        onlyMissing: req.query.onlyMissing === 'true',
        onlyOutliers: req.query.onlyOutliers === 'true',
        onlyDuplicates: req.query.onlyDuplicates === 'true',
      });
      res.setHeader('Content-Type', exported.contentType);
      res.setHeader('Content-Disposition', `attachment; filename="${exported.fileName}"`);
      res.send(exported.body);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to export dataset' });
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
        if (Number.isNaN(start) || Number.isNaN(end) || start < 0 || end >= stat.size || start > end) {
          return res.status(416).json({ error: 'Invalid byte range' });
        }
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
      const source = req.body?.source === 'microphone' ? 'microphone' : 'upload';

      if (wavBase64) {
        const stripped = wavBase64.includes(',') ? wavBase64.split(',')[1] : wavBase64;
        const buffer = Buffer.from(stripped, 'base64');
        if (buffer.length === 0) {
          return res.status(400).json({ error: 'Uploaded WAV payload is empty' });
        }
        const result = predictFromWavBuffer(datasetId, fileName, buffer, source);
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

  app.post('/api/predict/batch', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const items = Array.isArray(req.body?.items) ? req.body.items : [];
      const result = predictBatchAudio(datasetId, items);
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Batch evaluation failed' });
    }
  });

  app.get('/api/models/:datasetId/export', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.params.datasetId);
      const exported = exportTrainedModelJson(datasetId);
      res.setHeader('Content-Type', exported.contentType);
      res.setHeader('Content-Disposition', `attachment; filename="${exported.fileName}"`);
      res.send(exported.body);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Failed to export trained model' });
    }
  });

  app.post('/api/train', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const epochs = typeof req.body?.epochs === 'number' ? req.body.epochs : undefined;
      const batchSize = typeof req.body?.batchSize === 'number' ? req.body.batchSize : undefined;
      const learningRate = typeof req.body?.learningRate === 'number' ? req.body.learningRate : undefined;
      const architectureId = parseArchitectureId(req.body?.architectureId);
      const splitStrategy = parseSplitStrategy(req.body?.splitStrategy);
      const cvFolds = parseCvFolds(req.body?.cvFolds);
      const classWeighted = typeof req.body?.classWeighted === 'boolean' ? req.body.classWeighted : undefined;
      const augmentJitter = typeof req.body?.augmentJitter === 'boolean' ? req.body.augmentJitter : undefined;
      const experimentName = typeof req.body?.experimentName === 'string' ? req.body.experimentName : undefined;
      const { model, experiment } = retrainModel(datasetId, {
        epochs,
        batchSize,
        learningRate,
        architectureId,
        splitStrategy,
        cvFolds,
        classWeighted,
        augmentJitter,
        experimentName,
      });
      res.json({ model, experiment });
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Training failed' });
    }
  });

  app.post('/api/train/start', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const epochs = typeof req.body?.epochs === 'number' ? req.body.epochs : undefined;
      const batchSize = typeof req.body?.batchSize === 'number' ? req.body.batchSize : undefined;
      const learningRate = typeof req.body?.learningRate === 'number' ? req.body.learningRate : undefined;
      const architectureId = parseArchitectureId(req.body?.architectureId);
      const splitStrategy = parseSplitStrategy(req.body?.splitStrategy);
      const cvFolds = parseCvFolds(req.body?.cvFolds);
      const classWeighted = typeof req.body?.classWeighted === 'boolean' ? req.body.classWeighted : undefined;
      const augmentJitter = typeof req.body?.augmentJitter === 'boolean' ? req.body.augmentJitter : undefined;
      const experimentName = typeof req.body?.experimentName === 'string' ? req.body.experimentName : undefined;
      const job = startAsyncTraining(datasetId, {
        epochs,
        batchSize,
        learningRate,
        architectureId,
        splitStrategy,
        cvFolds,
        classWeighted,
        augmentJitter,
        experimentName,
      });
      res.json(job);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Failed to start training job' });
    }
  });

  app.get('/api/train/status/:jobId', (req, res) => {
    const status = getTrainingJobStatus(req.params.jobId);
    if (!status) {
      return res.status(404).json({ error: 'Training job not found' });
    }
    res.json(status);
  });

  app.post('/api/train/stop/:jobId', (req, res) => {
    const status = stopTrainingJob(req.params.jobId);
    if (!status) {
      return res.status(404).json({ error: 'Training job not found' });
    }
    res.json(status);
  });

  app.post('/api/train/reset', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const result = resetModelToBaseline(datasetId);
      res.json(result);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Failed to reset model' });
    }
  });

  app.post('/api/train/grid-search', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const architectures = Array.isArray(req.body?.architectures) ? req.body.architectures : undefined;
      const learningRates = Array.isArray(req.body?.learningRates) ? req.body.learningRates : undefined;
      const batchSizes = Array.isArray(req.body?.batchSizes) ? req.body.batchSizes : undefined;
      const epochs = typeof req.body?.epochs === 'number' ? req.body.epochs : undefined;
      const splitStrategy = parseSplitStrategy(req.body?.splitStrategy);
      const cvFolds = parseCvFolds(req.body?.cvFolds);
      const classWeighted = typeof req.body?.classWeighted === 'boolean' ? req.body.classWeighted : undefined;
      const augmentJitter = typeof req.body?.augmentJitter === 'boolean' ? req.body.augmentJitter : undefined;
      const job = startGridSearch(datasetId, {
        architectures,
        learningRates,
        batchSizes,
        epochs,
        splitStrategy,
        cvFolds,
        classWeighted,
        augmentJitter,
      });
      res.json(job);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to start grid search' });
    }
  });

  app.get('/api/train/grid-search/latest/:datasetId', (req, res) => {
    const datasetId = parseDatasetId(req.params.datasetId);
    const status = getLatestGridSearchForDataset(datasetId);
    res.json({ job: status });
  });

  app.get('/api/train/grid-search/:jobId', (req, res) => {
    const status = getGridSearchStatus(req.params.jobId);
    if (!status) {
      return res.status(404).json({ error: 'Grid search job not found' });
    }
    res.json(status);
  });

  app.post('/api/train/grid-search/:jobId/stop', (req, res) => {
    const status = stopGridSearch(req.params.jobId);
    if (!status) {
      return res.status(404).json({ error: 'Grid search job not found' });
    }
    res.json(status);
  });

  app.post('/api/train/grid-search/:jobId/promote', (req, res) => {
    try {
      const configId = typeof req.body?.configId === 'string' ? req.body.configId : '';
      const result = promoteGridSearchResult(req.params.jobId, configId);
      res.json(result);
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to promote grid winner' });
    }
  });

  app.get('/api/experiments', (req, res) => {
    const datasetId = req.query.datasetId ? parseDatasetId(req.query.datasetId) : undefined;
    res.json({ experiments: listExperiments(datasetId) });
  });

  app.post('/api/experiments', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const name = typeof req.body?.name === 'string' ? req.body.name : '';
      const experiment = saveCustomExperiment(datasetId, name);
      res.json({ experiment });
    } catch (error) {
      res.status(400).json({ error: error instanceof Error ? error.message : 'Failed to save experiment' });
    }
  });

  app.delete('/api/experiments/:id', (req, res) => {
    const removed = deleteExperiment(req.params.id);
    if (!removed) {
      return res.status(404).json({ error: 'Experiment not found' });
    }
    res.json({ deleted: true });
  });

  app.get('/api/predictions/history', (req, res) => {
    const datasetId = req.query.datasetId ? parseDatasetId(req.query.datasetId) : undefined;
    res.json({ history: listPredictionHistory(datasetId) });
  });

  app.get('/api/activity', (_req, res) => {
    res.json({ events: listActivityFeed() });
  });

  app.post('/api/analyst', (req, res) => {
    try {
      const datasetId = parseDatasetId(req.body?.datasetId);
      const experimentId = typeof req.body?.experimentId === 'string' ? req.body.experimentId : undefined;
      const latestSample = req.body?.latestSample ?? null;
      const latestPrediction = req.body?.latestPrediction ?? null;
      const report = buildDiagnosticAnalysis({
        datasetId,
        experimentId,
        latestSample,
        latestPrediction,
      });
      res.json(report);
    } catch (error) {
      res.status(500).json({ error: error instanceof Error ? error.message : 'Diagnostic analysis failed' });
    }
  });

  if (!isProd) {
    app.get('/@vite/client', (_req, res) => {
      res.setHeader('Content-Type', 'application/javascript; charset=utf-8');
      res.send(`
const sheetsMap = new Map();
if ("document" in globalThis) {
  document.querySelectorAll("style[data-vite-dev-id]").forEach((el) => {
    sheetsMap.set(el.getAttribute("data-vite-dev-id"), el);
  });
}
const cspNonce = "document" in globalThis ? document.querySelector("meta[property=csp-nonce]")?.nonce : void 0;
let lastInsertedStyle;
export function updateStyle(id, content) {
  let style = sheetsMap.get(id);
  if (!style) {
    style = document.createElement("style");
    style.setAttribute("type", "text/css");
    style.setAttribute("data-vite-dev-id", id);
    style.textContent = content;
    if (cspNonce) {
      style.setAttribute("nonce", cspNonce);
    }
    if (!lastInsertedStyle) {
      document.head.appendChild(style);
      setTimeout(() => { lastInsertedStyle = void 0; }, 0);
    } else {
      lastInsertedStyle.insertAdjacentElement("afterend", style);
    }
    lastInsertedStyle = style;
  } else {
    style.textContent = content;
  }
  sheetsMap.set(id, style);
}
export function removeStyle(id) {
  const style = sheetsMap.get(id);
  if (style) {
    document.head.removeChild(style);
    sheetsMap.delete(id);
  }
}
export function injectQuery(url, queryToInject) {
  if (url[0] !== "." && url[0] !== "/") return url;
  const pathname = url.replace(/[?#].*$/, "");
  const { search, hash } = new URL(url, "http://vite.dev");
  return \`\${pathname}?\${queryToInject}\${search ? "&" + search.slice(1) : ""}\${hash || ""}\`;
}
const noop = () => {};
export function createHotContext() {
  return {
    data: {},
    accept: noop,
    acceptExports: noop,
    dispose: noop,
    prune: noop,
    decline: noop,
    invalidate: noop,
    on: noop,
    off: noop,
    send: noop,
  };
}
export class ErrorOverlay {}
`);
    });

    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false, ws: false },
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
