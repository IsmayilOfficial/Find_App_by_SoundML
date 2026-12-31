import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { computePca2D, projectVectorToPca } from './pca.ts';

describe('2D PCA feature projection', () => {
  it('separates distinct synthetic clusters and computes orthogonal components', () => {
    const vectors: number[][] = [];
    // Cluster A near (+5, +2, 0, ...)
    for (let i = 0; i < 10; i++) {
      vectors.push([5 + (i % 3) * 0.1, 2 + (i % 2) * 0.2, 0.1 * i, -0.05 * i, 1, 0]);
    }
    // Cluster B near (-5, -2, 0, ...)
    for (let i = 0; i < 10; i++) {
      vectors.push([-5 + (i % 3) * 0.1, -2 - (i % 2) * 0.2, 0.1 * i, 0.05 * i, -1, 0]);
    }

    const { basis, coords } = computePca2D(vectors);
    assert.equal(coords.length, 20);
    assert.equal(basis.dim, 6);
    assert.ok(basis.explainedVarianceRatio[0] > 0.4, 'PC1 should explain substantial variance');
    assert.ok(basis.totalExplainedVariance <= 1, 'Total explained variance cannot exceed 100%');

    // Check orthogonality between PC1 and PC2
    let dot = 0;
    for (let i = 0; i < basis.dim; i++) {
      dot += basis.pc1Vector[i] * basis.pc2Vector[i];
    }
    assert.ok(Math.abs(dot) < 1e-6, `PC1 and PC2 must be orthogonal, got dot=${dot}`);

    // Verify clusters lie on opposite sides of PC1
    const meanA = coords.slice(0, 10).reduce((s, c) => s + c[0], 0) / 10;
    const meanB = coords.slice(10).reduce((s, c) => s + c[0], 0) / 10;
    assert.ok(Math.abs(meanA - meanB) > 2, 'Distinct clusters should separate along PC1');

    // Projecting an existing vector reproduces its coordinates
    const projected = projectVectorToPca(basis, vectors[0]);
    assert.ok(Math.abs(projected[0] - coords[0][0]) < 1e-3);
    assert.ok(Math.abs(projected[1] - coords[0][1]) < 1e-3);
  });

  it('handles empty input gracefully', () => {
    const res = computePca2D([]);
    assert.deepEqual(res.coords, []);
    assert.equal(res.basis.dim, 0);
  });
});
