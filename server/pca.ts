export interface PcaAxisLoading {
  bandIndex: number;
  loading: number;
  absLoading: number;
}

export interface PcaBasis {
  dim: number;
  mean: number[];
  std: number[];
  pc1Vector: number[];
  pc2Vector: number[];
  explainedVarianceRatio: [number, number];
  totalExplainedVariance: number;
  topPc1Bands: PcaAxisLoading[];
  topPc2Bands: PcaAxisLoading[];
}

export interface PcaFitResult {
  basis: PcaBasis;
  coords: Array<[number, number]>;
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function normalize(v: number[]): number[] {
  let normSq = 0;
  for (let i = 0; i < v.length; i++) normSq += v[i] * v[i];
  const norm = Math.sqrt(normSq);
  if (norm < 1e-12) {
    const out = new Array<number>(v.length).fill(0);
    if (out.length > 0) out[0] = 1;
    return out;
  }
  return v.map((x) => x / norm);
}

function matVec(mat: number[][], v: number[]): number[] {
  const d = v.length;
  const out = new Array<number>(d).fill(0);
  for (let i = 0; i < d; i++) {
    let sum = 0;
    const row = mat[i];
    for (let j = 0; j < d; j++) {
      sum += row[j] * v[j];
    }
    out[i] = sum;
  }
  return out;
}

function canonicalizeSign(v: number[]): number[] {
  let maxIdx = 0;
  let maxAbs = -1;
  for (let i = 0; i < v.length; i++) {
    const a = Math.abs(v[i]);
    if (a > maxAbs) {
      maxAbs = a;
      maxIdx = i;
    }
  }
  return v[maxIdx] < 0 ? v.map((x) => -x) : v;
}

function powerIteration(
  cov: number[][],
  orthogonalTo: number[] | null = null,
  seedPhase = 0
): { eigenvalue: number; eigenvector: number[] } {
  const d = cov.length;
  let v = new Array<number>(d);
  for (let i = 0; i < d; i++) {
    // Deterministic non-uniform seed avoids cancellation on symmetric matrices
    v[i] = Math.sin((i + 1) * 1.6180339 + seedPhase) + 0.25;
  }
  if (orthogonalTo) {
    const proj = dot(v, orthogonalTo);
    for (let i = 0; i < d; i++) v[i] -= proj * orthogonalTo[i];
  }
  v = normalize(v);

  for (let iter = 0; iter < 120; iter++) {
    let next = matVec(cov, v);
    if (orthogonalTo) {
      const proj = dot(next, orthogonalTo);
      for (let i = 0; i < d; i++) next[i] -= proj * orthogonalTo[i];
    }
    const nextNorm = Math.sqrt(dot(next, next));
    if (nextNorm < 1e-12) break;
    next = next.map((x) => x / nextNorm);

    let diffSq = 0;
    for (let i = 0; i < d; i++) {
      const delta = next[i] - v[i];
      diffSq += delta * delta;
    }
    v = next;
    if (diffSq < 1e-12) break;
  }

  v = canonicalizeSign(normalize(v));
  const cv = matVec(cov, v);
  const eigenvalue = Math.max(0, dot(v, cv));
  return { eigenvalue, eigenvector: v };
}

function extractTopLoadings(vec: number[], limit = 6): PcaAxisLoading[] {
  return vec
    .map((loading, bandIndex) => ({
      bandIndex,
      loading: Number(loading.toFixed(4)) || 0,
      absLoading: Math.abs(loading),
    }))
    .sort((a, b) => b.absLoading - a.absLoading)
    .slice(0, limit)
    .map((item) => ({ ...item, absLoading: Number(item.absLoading.toFixed(4)) || 0 }));
}

export function projectVectorToPca(basis: PcaBasis, vector: number[]): [number, number] {
  const z = new Array<number>(basis.dim);
  for (let j = 0; j < basis.dim; j++) {
    const raw = vector[j] ?? basis.mean[j] ?? 0;
    z[j] = (raw - basis.mean[j]) / basis.std[j];
  }
  const pc1 = Number(dot(z, basis.pc1Vector).toFixed(4)) || 0;
  const pc2 = Number(dot(z, basis.pc2Vector).toFixed(4)) || 0;
  return [pc1, pc2];
}

export function computePca2D(vectors: number[][]): PcaFitResult {
  if (vectors.length === 0 || vectors[0].length === 0) {
    return {
      basis: {
        dim: 0,
        mean: [],
        std: [],
        pc1Vector: [],
        pc2Vector: [],
        explainedVarianceRatio: [0, 0],
        totalExplainedVariance: 0,
        topPc1Bands: [],
        topPc2Bands: [],
      },
      coords: [],
    };
  }

  const n = vectors.length;
  const d = vectors[0].length;
  const mean = new Array<number>(d).fill(0);
  const std = new Array<number>(d).fill(0);

  for (let i = 0; i < n; i++) {
    const row = vectors[i];
    for (let j = 0; j < d; j++) mean[j] += row[j] ?? 0;
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  for (let i = 0; i < n; i++) {
    const row = vectors[i];
    for (let j = 0; j < d; j++) {
      const diff = (row[j] ?? 0) - mean[j];
      std[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    const s = Math.sqrt(std[j] / Math.max(1, n));
    std[j] = s > 1e-8 ? s : 1;
  }

  // Standardized data matrix Z (n x d)
  const z: number[][] = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Array<number>(d);
    const src = vectors[i];
    for (let j = 0; j < d; j++) {
      row[j] = ((src[j] ?? mean[j]) - mean[j]) / std[j];
    }
    z[i] = row;
  }

  // Sample covariance matrix C = (1 / (n-1)) * Z^T Z
  const denom = Math.max(1, n - 1);
  const cov: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  for (let i = 0; i < n; i++) {
    const row = z[i];
    for (let j = 0; j < d; j++) {
      const rj = row[j];
      for (let k = j; k < d; k++) {
        cov[j][k] += rj * row[k];
      }
    }
  }
  let trace = 0;
  for (let j = 0; j < d; j++) {
    for (let k = j; k < d; k++) {
      const val = cov[j][k] / denom;
      cov[j][k] = val;
      cov[k][j] = val;
    }
    trace += cov[j][j];
  }

  const pc1 = powerIteration(cov, null, 0.3);

  // Hotelling deflation: C2 = C - lambda1 * v1 * v1^T
  const cov2: number[][] = cov.map((row, r) =>
    row.map((val, c) => val - pc1.eigenvalue * pc1.eigenvector[r] * pc1.eigenvector[c])
  );
  const pc2 = powerIteration(cov2, pc1.eigenvector, 1.9);

  const safeTrace = trace > 1e-12 ? trace : 1;
  const r1 = Math.max(0, Math.min(1, Number((pc1.eigenvalue / safeTrace).toFixed(4)) || 0));
  const r2 = Math.max(0, Math.min(1, Number((pc2.eigenvalue / safeTrace).toFixed(4)) || 0));

  const basis: PcaBasis = {
    dim: d,
    mean,
    std,
    pc1Vector: pc1.eigenvector,
    pc2Vector: pc2.eigenvector,
    explainedVarianceRatio: [r1, r2],
    totalExplainedVariance: Math.min(1, Number((r1 + r2).toFixed(4)) || 0),
    topPc1Bands: extractTopLoadings(pc1.eigenvector, 6),
    topPc2Bands: extractTopLoadings(pc2.eigenvector, 6),
  };

  const coords: Array<[number, number]> = z.map((row) => [
    Number(dot(row, pc1.eigenvector).toFixed(4)) || 0,
    Number(dot(row, pc2.eigenvector).toFixed(4)) || 0,
  ]);

  return { basis, coords };
}
