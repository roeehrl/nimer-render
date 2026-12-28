import type {
  Batch3D,
  BoundingBox3,
  SectionPlane,
  SolarConfig,
  SolarPosition,
  Vec3Tuple,
  Vec4Tuple,
} from '../types.js';
import { Bvh3D } from '../math/bvh.js';
import { clamp, lerp, Mat4, Vec3 } from '../math/linalg.js';
import {
  computeSolarPosition,
  ISRAEL_DEFAULT_LATITUDE,
  ISRAEL_DEFAULT_LONGITUDE,
} from './noaa.js';

/**
 * Fits a tight orthographic directional light view-projection matrix around `bounds`
 * along `-solarPos.directionToSun` for crisp architectural shadow mapping.
 */
export function buildSolarShadowViewProj(
  bounds: BoundingBox3,
  solarPos: SolarPosition,
  zeroToOneDepth: boolean
): Float32Array {
  const center: Vec3Tuple = [
    (bounds.min[0] + bounds.max[0]) * 0.5,
    (bounds.min[1] + bounds.max[1]) * 0.5,
    (bounds.min[2] + bounds.max[2]) * 0.5,
  ];
  const ext = Vec3.sub(bounds.max, bounds.min);
  const radius = Math.max(1.0, Vec3.len(ext) * 0.55);

  const sunDir = solarPos.isAboveHorizon
    ? Vec3.normalize(solarPos.directionToSun)
    : Vec3.normalize([0.3, -0.5, 0.8]);
  const lightEye = Vec3.add(center, Vec3.scale(sunDir, radius * 2.5));
  const up: Vec3Tuple = Math.abs(sunDir[2]) > 0.98 ? [0, 1, 0] : [0, 0, 1];

  const lightView = Mat4.lookAt(lightEye, center, up);
  const lightProj = zeroToOneDepth
    ? Mat4.orthoZO(-radius, radius, -radius, radius, 0.1, radius * 6.0)
    : Mat4.orthoNO(-radius, radius, -radius, radius, 0.1, radius * 6.0);
  return Mat4.multiply(lightProj, lightView);
}

export interface SunHoursOptions {
  latitude?: number;
  longitude?: number;
  year: number;
  month: number;
  day: number;
  timezoneOffsetHours?: number;
  /** Start local hour (default 6.0 = 06:00). */
  startHour?: number;
  /** End local hour (default 19.0 = 19:00). */
  endHour?: number;
  /** Sampling step in minutes (default 15 minutes). */
  stepMinutes?: number;
  /** Active section planes if evaluating sun exposure inside a section cut. */
  sectionPlanes?: readonly SectionPlane[];
}

export interface BatchSunHoursResult {
  batchIndex: number;
  storeyId: string;
  materialId: string;
  /** Direct unobstructed sun hours per triangle in this batch. */
  faceSunHours: Float32Array;
  /** Per-triangle RGBA heatmap color (4 floats per triangle). */
  faceHeatmapRgba: Float32Array;
}

export interface SunHoursAnalysisResult {
  totalPossibleDaylightHours: number;
  minSunHours: number;
  maxSunHours: number;
  meanSunHours: number;
  sampleSteps: number;
  batches: BatchSunHoursResult[];
}

/**
 * Perceptual 5-stop solar exposure heatmap (`deep navy -> teal -> yellow -> amber -> crimson`).
 */
export function sunHoursToHeatmapColor(hours: number, maxScaleHours: number): Vec4Tuple {
  const t = clamp(hours / Math.max(0.5, maxScaleHours), 0, 1);
  const stops: Vec4Tuple[] = [
    [0.11, 0.18, 0.42, 1.0], // 0% shaded blue
    [0.12, 0.56, 0.62, 1.0], // 25% teal
    [0.95, 0.87, 0.24, 1.0], // 50% warm yellow
    [0.96, 0.52, 0.12, 1.0], // 75% orange
    [0.78, 0.12, 0.18, 1.0], // 100% full sun crimson
  ];
  const scaled = t * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(scaled));
  const frac = scaled - idx;
  const a = stops[idx]!;
  const b = stops[idx + 1]!;
  return [
    lerp(a[0], b[0], frac),
    lerp(a[1], b[1], frac),
    lerp(a[2], b[2], frac),
    1.0,
  ];
}

/**
 * Cumulative Sun-Hours Analysis per 3D face (DESIGN.md §3 "sun-hours analysis"):
 * Integrates direct unobstructed solar insolation hours across `[startHour, endHour]`
 * using NOAA solar positions and fast 3D BVH shadow ray occlusion.
 */
export function computeSunHoursHeatmap(
  batches3D: readonly Batch3D[],
  options: SunHoursOptions
): SunHoursAnalysisResult {
  const startHour = options.startHour ?? 5.0;
  const endHour = options.endHour ?? 20.0;
  const stepMinutes = Math.max(1, options.stepMinutes ?? 15);
  const stepHours = stepMinutes / 60.0;

  // Precompute above-horizon sun vectors across the day
  const sunVectors: Vec3Tuple[] = [];
  for (let h = startHour; h <= endHour + 1e-7; h += stepHours) {
    const pos = computeSolarPosition({
      latitude: options.latitude ?? ISRAEL_DEFAULT_LATITUDE,
      longitude: options.longitude ?? ISRAEL_DEFAULT_LONGITUDE,
      year: options.year,
      month: options.month,
      day: options.day,
      hour: h,
      timezoneOffsetHours: options.timezoneOffsetHours ?? 2,
    });
    if (pos.altitudeDeg > 0.5) {
      sunVectors.push(Vec3.normalize(pos.directionToSun));
    }
  }

  const totalPossibleDaylightHours = sunVectors.length * stepHours;
  const bvh = new Bvh3D(batches3D);

  let minSunHours = Infinity;
  let maxSunHours = 0;
  let sumSunHours = 0;
  let totalFaces = 0;

  const batchResults: BatchSunHoursResult[] = [];

  for (let bIdx = 0; bIdx < batches3D.length; bIdx++) {
    const batch = batches3D[bIdx]!;
    const triCount = Math.floor(batch.indices_u32.length / 3);
    const faceSunHours = new Float32Array(triCount);
    const pos = batch.positions_f32;
    const idx = batch.indices_u32;

    for (let t = 0; t < triCount; t++) {
      const i0 = idx[t * 3]!;
      const i1 = idx[t * 3 + 1]!;
      const i2 = idx[t * 3 + 2]!;

      const v0: Vec3Tuple = [pos[i0 * 3]!, pos[i0 * 3 + 1]!, pos[i0 * 3 + 2]!];
      const v1: Vec3Tuple = [pos[i1 * 3]!, pos[i1 * 3 + 1]!, pos[i1 * 3 + 2]!];
      const v2: Vec3Tuple = [pos[i2 * 3]!, pos[i2 * 3 + 1]!, pos[i2 * 3 + 2]!];

      const e1 = Vec3.sub(v1, v0);
      const e2 = Vec3.sub(v2, v0);
      const normal = Vec3.normalize(Vec3.cross(e1, e2));

      // Centroid offset slightly along outward normal to avoid self-intersection
      const centroid: Vec3Tuple = [
        (v0[0] + v1[0] + v2[0]) / 3 + normal[0] * 1e-3,
        (v0[1] + v1[1] + v2[1]) / 3 + normal[1] * 1e-3,
        (v0[2] + v1[2] + v2[2]) / 3 + normal[2] * 1e-3,
      ];

      let litSteps = 0;
      for (let s = 0; s < sunVectors.length; s++) {
        const sunDir = sunVectors[s]!;
        if (Vec3.dot(normal, sunDir) <= 1e-4) continue;
        const occluded = bvh.anyHit(
          { origin: centroid, direction: sunDir },
          Infinity,
          options.sectionPlanes,
          bIdx,
          t
        );
        if (!occluded) litSteps++;
      }

      const hours = litSteps * stepHours;
      faceSunHours[t] = hours;
      if (hours < minSunHours) minSunHours = hours;
      if (hours > maxSunHours) maxSunHours = hours;
      sumSunHours += hours;
      totalFaces++;
    }

    batchResults.push({
      batchIndex: bIdx,
      storeyId: batch.storey_id,
      materialId: batch.material_id,
      faceSunHours,
      faceHeatmapRgba: new Float32Array(triCount * 4),
    });
  }

  if (totalFaces === 0) minSunHours = 0;
  const scaleMax = Math.max(maxSunHours, totalPossibleDaylightHours, 1.0);

  for (const res of batchResults) {
    for (let t = 0; t < res.faceSunHours.length; t++) {
      const col = sunHoursToHeatmapColor(res.faceSunHours[t]!, scaleMax);
      res.faceHeatmapRgba[t * 4] = col[0];
      res.faceHeatmapRgba[t * 4 + 1] = col[1];
      res.faceHeatmapRgba[t * 4 + 2] = col[2];
      res.faceHeatmapRgba[t * 4 + 3] = col[3];
    }
  }

  return {
    totalPossibleDaylightHours,
    minSunHours,
    maxSunHours,
    meanSunHours: totalFaces > 0 ? sumSunHours / totalFaces : 0,
    sampleSteps: sunVectors.length,
    batches: batchResults,
  };
}

/**
 * Animated Sun-Study Controller sweeping solar hour over real-time duration,
 * strictly advancing on demand without background timers when stopped.
 */
export class SunStudyPlayer {
  private playing = false;
  private startHour = 6.0;
  private endHour = 19.0;
  private durationMs = 6000;
  private currentHour = 6.0;
  private lastTickMs: number | null = null;
  private loop = false;

  configure(opts: {
    startHour: number;
    endHour: number;
    durationMs?: number;
    loop?: boolean;
  }): void {
    this.startHour = opts.startHour;
    this.endHour = opts.endHour;
    this.durationMs = Math.max(200, opts.durationMs ?? 6000);
    this.loop = opts.loop ?? false;
    this.currentHour = opts.startHour;
  }

  get isPlaying(): boolean {
    return this.playing;
  }

  get hour(): number {
    return this.currentHour;
  }

  play(fromStart = false): void {
    if (fromStart) this.currentHour = this.startHour;
    this.playing = true;
    this.lastTickMs = null;
  }

  pause(): void {
    this.playing = false;
    this.lastTickMs = null;
  }

  /**
   * Advances sun-study time at frame `timestampMs`, returning updated `SolarConfig` and `SolarPosition`.
   */
  step(baseConfig: SolarConfig, timestampMs: number): {
    config: SolarConfig;
    position: SolarPosition;
    finished: boolean;
  } {
    if (this.playing) {
      if (this.lastTickMs !== null) {
        const dt = Math.max(0, timestampMs - this.lastTickMs);
        const span = this.endHour - this.startHour;
        this.currentHour += (dt / this.durationMs) * span;
        if (this.currentHour >= this.endHour) {
          if (this.loop) {
            this.currentHour = this.startHour + ((this.currentHour - this.startHour) % Math.max(0.01, span));
          } else {
            this.currentHour = this.endHour;
            this.playing = false;
          }
        }
      }
      this.lastTickMs = timestampMs;
    }

    const nextConfig: SolarConfig = { ...baseConfig, hour: this.currentHour };
    const position = computeSolarPosition(nextConfig);
    return { config: nextConfig, position, finished: !this.playing };
  }
}
