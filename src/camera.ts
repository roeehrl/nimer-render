import type { BoundingBox3, Vec2Tuple, Vec3Tuple } from './types.js';
import {
  clamp,
  DEG_TO_RAD,
  Mat4,
  projectWorldToScreen,
  type Ray3,
  unprojectScreenToRay,
  Vec3,
} from './math/linalg.js';

export type ProjectionMode = 'perspective' | 'orthographic';
export type ViewDimensionMode = '2d' | '3d';

export interface CameraState {
  mode: ViewDimensionMode;
  projection: ProjectionMode;
  /** Eye position in Z-up world coordinates (metres or drawing units). */
  position: Vec3Tuple;
  /** Look-at target in Z-up world coordinates. */
  target: Vec3Tuple;
  /** Up vector (default `[0, 0, 1]` for 3D Z-up, `[0, 1, 0]` for 2D plan top-down). */
  up: Vec3Tuple;
  /** Vertical field of view in degrees for 3D perspective mode. */
  fovYDeg: number;
  /** Full vertical world height visible in orthographic / 2D plan mode. */
  orthoHeight: number;
  near: number;
  far: number;
}

/**
 * Un-mirrored 2D & 3D Z-up Camera Controller.
 *
 * CRITICAL RULE:
 * "Nothing in the drawing or the model is mirrored. Only the panels follow the language."
 * Regardless of RTL/LTR UI direction, +X in 2D plan is always physical screen right and +Y is up;
 * 3D view/projection matrices always remain right-handed (determinant > 0).
 */
export class CameraController {
  private state: CameraState;
  private viewportWidth = 800;
  private viewportHeight = 600;
  private linkedPeers = new Set<CameraController>();
  private syncingPeers = false;
  private listeners = new Set<(state: Readonly<CameraState>) => void>();

  constructor(initial?: Partial<CameraState>) {
    const mode = initial?.mode ?? '3d';
    this.state = {
      mode,
      projection: initial?.projection ?? (mode === '2d' ? 'orthographic' : 'perspective'),
      position: initial?.position ? [...initial.position] : mode === '2d' ? [0, 0, 100] : [18, -18, 14],
      target: initial?.target ? [...initial.target] : [0, 0, 0],
      up: initial?.up ? [...initial.up] : mode === '2d' ? [0, 1, 0] : [0, 0, 1],
      fovYDeg: initial?.fovYDeg ?? 45,
      orthoHeight: initial?.orthoHeight ?? 30,
      near: initial?.near ?? 0.05,
      far: initial?.far ?? 5000,
    };
  }

  getState(): CameraState {
    return {
      ...this.state,
      position: [...this.state.position],
      target: [...this.state.target],
      up: [...this.state.up],
    };
  }

  setState(patch: Partial<CameraState>, propagateToLinked = true): void {
    if (patch.mode !== undefined) {
      this.state.mode = patch.mode;
      if (patch.mode === '2d') {
        this.state.projection = 'orthographic';
        this.state.up = [0, 1, 0];
        this.state.position = [this.state.target[0], this.state.target[1], 100];
      } else if (patch.up === undefined && this.state.up[2] === 0 && this.state.up[1] === 1) {
        this.state.up = [0, 0, 1];
      }
    }
    if (patch.projection !== undefined) {
      this.state.projection = this.state.mode === '2d' ? 'orthographic' : patch.projection;
    }
    if (patch.position !== undefined) this.state.position = [...patch.position];
    if (patch.target !== undefined) this.state.target = [...patch.target];
    if (patch.up !== undefined) this.state.up = [...patch.up];
    if (patch.fovYDeg !== undefined) this.state.fovYDeg = clamp(patch.fovYDeg, 5, 120);
    if (patch.orthoHeight !== undefined) this.state.orthoHeight = Math.max(1e-5, patch.orthoHeight);
    if (patch.near !== undefined) this.state.near = Math.max(1e-4, patch.near);
    if (patch.far !== undefined) this.state.far = Math.max(this.state.near + 1, patch.far);

    this.notify(propagateToLinked);
  }

  setViewport(width: number, height: number): void {
    this.viewportWidth = Math.max(1, width);
    this.viewportHeight = Math.max(1, height);
  }

  getViewport(): { width: number; height: number; aspect: number } {
    return {
      width: this.viewportWidth,
      height: this.viewportHeight,
      aspect: this.viewportWidth / this.viewportHeight,
    };
  }

  onChange(fn: (state: Readonly<CameraState>) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  /**
   * Bidirectional camera linking for side-by-side compare views.
   */
  linkWith(peer: CameraController): () => void {
    if (peer === this) return () => {};
    this.linkedPeers.add(peer);
    peer.linkedPeers.add(this);
    peer.setState(this.getState(), false);
    return () => {
      this.linkedPeers.delete(peer);
      peer.linkedPeers.delete(this);
    };
  }

  private notify(propagateToLinked: boolean): void {
    const snap = this.getState();
    for (const fn of this.listeners) fn(snap);
    if (propagateToLinked && !this.syncingPeers && this.linkedPeers.size > 0) {
      this.syncingPeers = true;
      try {
        for (const peer of this.linkedPeers) {
          peer.setState(snap, false);
        }
      } finally {
        this.syncingPeers = false;
      }
    }
  }

  getViewMatrix(): Float32Array {
    return Mat4.lookAt(this.state.position, this.state.target, this.state.up);
  }

  getProjectionMatrix(zeroToOneDepth: boolean): Float32Array {
    const aspect = this.viewportWidth / this.viewportHeight;
    if (this.state.projection === 'orthographic' || this.state.mode === '2d') {
      const halfH = this.state.orthoHeight * 0.5;
      const halfW = halfH * aspect;
      const near = this.state.mode === '2d' ? -1000 : this.state.near;
      const far = this.state.mode === '2d' ? 1000 : this.state.far;
      return zeroToOneDepth
        ? Mat4.orthoZO(-halfW, halfW, -halfH, halfH, near, far)
        : Mat4.orthoNO(-halfW, halfW, -halfH, halfH, near, far);
    }
    const fovRad = this.state.fovYDeg * DEG_TO_RAD;
    return zeroToOneDepth
      ? Mat4.perspectiveZO(fovRad, aspect, this.state.near, this.state.far)
      : Mat4.perspectiveNO(fovRad, aspect, this.state.near, this.state.far);
  }

  getViewProjectionMatrix(zeroToOneDepth: boolean): Float32Array {
    return Mat4.multiply(this.getProjectionMatrix(zeroToOneDepth), this.getViewMatrix());
  }

  /**
   * World units per CSS pixel at the camera target plane.
   */
  getWorldUnitsPerPixel(): number {
    if (this.state.projection === 'orthographic' || this.state.mode === '2d') {
      return this.state.orthoHeight / this.viewportHeight;
    }
    const dist = Math.max(1e-4, Vec3.dist(this.state.position, this.state.target));
    const visibleHeight = 2 * dist * Math.tan(this.state.fovYDeg * DEG_TO_RAD * 0.5);
    return visibleHeight / this.viewportHeight;
  }

  /**
   * Converts CSS pixel `(screenX, screenY)` directly to 2D world coordinates `(x, y)`.
   */
  screenToWorld2D(screenX: number, screenY: number): Vec2Tuple {
    const aspect = this.viewportWidth / this.viewportHeight;
    const nx = screenX / this.viewportWidth - 0.5;
    const ny = 0.5 - screenY / this.viewportHeight;
    const wx = this.state.target[0] + nx * this.state.orthoHeight * aspect;
    const wy = this.state.target[1] + ny * this.state.orthoHeight;
    return [wx, wy];
  }

  worldToScreen(world: Vec3Tuple, zeroToOneDepth = false) {
    return projectWorldToScreen(
      world,
      this.getViewProjectionMatrix(zeroToOneDepth),
      this.viewportWidth,
      this.viewportHeight
    );
  }

  screenToRay(screenX: number, screenY: number, zeroToOneDepth = false): Ray3 {
    const vp = this.getViewProjectionMatrix(zeroToOneDepth);
    const inv = Mat4.invert(vp) ?? Mat4.identity();
    return unprojectScreenToRay(
      screenX,
      screenY,
      inv,
      this.viewportWidth,
      this.viewportHeight,
      zeroToOneDepth
    );
  }

  /**
   * Pans camera parallel to screen plane by `(deltaPixelsX, deltaPixelsY)`.
   */
  panByPixels(deltaPixelsX: number, deltaPixelsY: number): void {
    const scale = this.getWorldUnitsPerPixel();
    if (this.state.mode === '2d') {
      const dx = -deltaPixelsX * scale;
      const dy = deltaPixelsY * scale;
      this.state.position = [this.state.position[0] + dx, this.state.position[1] + dy, this.state.position[2]];
      this.state.target = [this.state.target[0] + dx, this.state.target[1] + dy, this.state.target[2]];
      this.notify(true);
      return;
    }

    const forward = Vec3.normalize(Vec3.sub(this.state.target, this.state.position));
    const right = Vec3.normalize(Vec3.cross(forward, this.state.up));
    const up = Vec3.normalize(Vec3.cross(right, forward));
    const offset = Vec3.add(
      Vec3.scale(right, -deltaPixelsX * scale),
      Vec3.scale(up, deltaPixelsY * scale)
    );
    this.state.position = Vec3.add(this.state.position, offset);
    this.state.target = Vec3.add(this.state.target, offset);
    this.notify(true);
  }

  /**
   * Orbits 3D camera around Z-up azimuth (`deltaAzimuthRad`) and elevation (`deltaPolarRad`).
   * Ignored in 2D mode so 2D sheets remain axis-aligned and un-mirrored.
   */
  orbit(deltaAzimuthRad: number, deltaPolarRad: number): void {
    if (this.state.mode === '2d') return;
    const offset = Vec3.sub(this.state.position, this.state.target);
    const radius = Math.max(0.05, Vec3.len(offset));
    // Spherical coordinates with Z as zenith axis:
    let theta = Math.atan2(offset[1], offset[0]); // azimuth in XY plane
    let phi = Math.acos(clamp(offset[2] / radius, -1, 1)); // polar angle from +Z [0..PI]

    theta -= deltaAzimuthRad;
    phi = clamp(phi - deltaPolarRad, 0.03, Math.PI * 0.68);

    const sinPhi = Math.sin(phi);
    this.state.position = [
      this.state.target[0] + radius * sinPhi * Math.cos(theta),
      this.state.target[1] + radius * sinPhi * Math.sin(theta),
      this.state.target[2] + radius * Math.cos(phi),
    ];
    this.state.up = [0, 0, 1];
    this.notify(true);
  }

  /**
   * Zooms toward `(anchorScreenX, anchorScreenY)` by factor (`factor > 1` zooms in, `< 1` zooms out).
   */
  zoomAtScreenPoint(factor: number, anchorScreenX?: number, anchorScreenY?: number): void {
    const safeFactor = clamp(factor, 0.05, 20);
    const sx = anchorScreenX ?? this.viewportWidth * 0.5;
    const sy = anchorScreenY ?? this.viewportHeight * 0.5;

    if (this.state.mode === '2d') {
      const before = this.screenToWorld2D(sx, sy);
      this.state.orthoHeight = clamp(this.state.orthoHeight / safeFactor, 1e-4, 1e7);
      const after = this.screenToWorld2D(sx, sy);
      const dx = before[0] - after[0];
      const dy = before[1] - after[1];
      this.state.target = [this.state.target[0] + dx, this.state.target[1] + dy, this.state.target[2]];
      this.state.position = [this.state.target[0], this.state.target[1], this.state.position[2]];
      this.notify(true);
      return;
    }

    const forward = Vec3.normalize(Vec3.sub(this.state.target, this.state.position));
    const intersectTargetPlane = (px: number, py: number): Vec3Tuple | null => {
      const ray = this.screenToRay(px, py, false);
      const denom = Vec3.dot(ray.direction, forward);
      if (Math.abs(denom) <= 1e-4) return null;
      const t = Vec3.dot(Vec3.sub(this.state.target, ray.origin), forward) / denom;
      if (!Number.isFinite(t) || t <= 0) return null;
      return Vec3.add(ray.origin, Vec3.scale(ray.direction, t));
    };

    if (this.state.projection === 'orthographic') {
      const beforeHit = intersectTargetPlane(sx, sy);
      this.state.orthoHeight = clamp(this.state.orthoHeight / safeFactor, 0.2, 1e5);
      const afterHit = intersectTargetPlane(sx, sy);
      if (beforeHit && afterHit) {
        const shift = Vec3.sub(beforeHit, afterHit);
        this.state.target = Vec3.add(this.state.target, shift);
        this.state.position = Vec3.add(this.state.position, shift);
      }
      this.notify(true);
      return;
    }

    const offset = Vec3.sub(this.state.position, this.state.target);
    const curDist = Math.max(0.1, Vec3.len(offset));
    const maxDist = Math.max(2500, this.state.far * 0.8);
    const nextDist = clamp(curDist / safeFactor, 0.25, maxDist);
    const actualRatio = nextDist / curDist;
    const hit = intersectTargetPlane(sx, sy);
    if (hit) {
      let deltaTarget = Vec3.scale(Vec3.sub(hit, this.state.target), 1 - actualRatio);
      const dtLen = Vec3.len(deltaTarget);
      const maxShift = curDist * 1.5;
      if (dtLen > maxShift && dtLen > 1e-6) {
        deltaTarget = Vec3.scale(deltaTarget, maxShift / dtLen);
      }
      this.state.target = Vec3.add(this.state.target, deltaTarget);
    }
    const dir = Vec3.normalize(offset);
    this.state.position = Vec3.add(this.state.target, Vec3.scale(dir, nextDist));
    this.notify(true);
  }

  /**
   * Fits camera cleanly around a 3D bounding box with padding.
   */
  fitBounds(bounds: BoundingBox3, padding = 1.18): void {
    const cx = (bounds.min[0] + bounds.max[0]) * 0.5;
    const cy = (bounds.min[1] + bounds.max[1]) * 0.5;
    const cz = (bounds.min[2] + bounds.max[2]) * 0.5;
    const dx = Math.max(0.1, bounds.max[0] - bounds.min[0]);
    const dy = Math.max(0.1, bounds.max[1] - bounds.min[1]);
    const dz = Math.max(0.1, bounds.max[2] - bounds.min[2]);
    const aspect = this.viewportWidth / this.viewportHeight;

    if (this.state.mode === '2d') {
      const neededHeight = Math.max(dy, dx / Math.max(0.1, aspect)) * padding;
      this.state.target = [cx, cy, 0];
      this.state.position = [cx, cy, 100];
      this.state.orthoHeight = neededHeight;
      this.notify(true);
      return;
    }

    const radius = Math.hypot(dx, dy, dz) * 0.5 * padding;
    this.state.target = [cx, cy, cz];
    this.state.orthoHeight = radius * 2;
    const fovRad = this.state.fovYDeg * DEG_TO_RAD;
    const dist = radius / Math.sin(Math.max(0.1, fovRad * 0.5));
    const viewDir = Vec3.normalize(Vec3.sub(this.state.position, this.state.target));
    const safeDir: Vec3Tuple =
      Vec3.lenSq(viewDir) > 0.1 ? viewDir : Vec3.normalize([1, -1, 0.75]);
    this.state.position = Vec3.add(this.state.target, Vec3.scale(safeDir, dist));
    this.state.far = Math.max(1000, dist * 8);
    this.notify(true);
  }
}
