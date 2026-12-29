import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { gzipSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';

const ROOT = resolve(import.meta.dirname, '..');

describe('Bundle Size Budget (< 450 KB Gzipped) & Pure Apache-2.0 / Clean-Room Dependency Audit', () => {
  it('verifies minified + gzipped core viewer bundle is strictly under the 450 KB budget', () => {
    // Ensure dist/ is built, then minify with esbuild in memory to measure real production transfer size
    const esbuildBin = resolve(ROOT, 'node_modules/.bin/esbuild');
    const minifiedCore = execFileSync(
      esbuildBin,
      [
        resolve(ROOT, 'src/index.ts'),
        '--bundle',
        '--minify',
        '--format=esm',
        '--target=es2022',
        '--external:three',
      ],
      { encoding: 'buffer', maxBuffer: 20 * 1024 * 1024 }
    );

    const gzippedCore = gzipSync(minifiedCore, { level: 9 });
    const budgetBytes = 450 * 1024; // 450 KB ceiling

    expect(gzippedCore.byteLength).toBeGreaterThan(5 * 1024); // sanity check non-empty bundle
    expect(gzippedCore.byteLength).toBeLessThan(budgetBytes);
    // In practice our zero-dependency WebGPU + WebGL2 engine is < 60 KB gzipped!
    expect(gzippedCore.byteLength).toBeLessThan(120 * 1024);
  });

  it('enforces Apache-2.0 license, zero runtime dependencies, and zero GPL/AGPL/commercial packages', () => {
    const pkgRaw = readFileSync(resolve(ROOT, 'package.json'), 'utf8');
    const pkg = JSON.parse(pkgRaw) as {
      license: string;
      dependencies?: Record<string, string>;
      peerDependencies?: Record<string, string>;
      devDependencies?: Record<string, string>;
    };

    expect(pkg.license).toBe('Apache-2.0');
    expect(Object.keys(pkg.dependencies ?? {})).toHaveLength(0);

    // Optional peer dependency is strictly MIT `three` for the optional `.glb` bridge
    const peers = Object.keys(pkg.peerDependencies ?? {});
    expect(peers).toEqual(['three']);

    const allowedDevDeps = new Set([
      '@types/node',
      '@types/three',
      '@webgpu/types',
      'three',
      'tsup',
      'typescript',
      'vitest',
    ]);
    for (const dep of Object.keys(pkg.devDependencies ?? {})) {
      expect(allowedDevDeps.has(dep)).toBe(true);
    }
  });
});
