import type { BoundingBox2, BoundingBox3, Vec2Tuple, Vec3Tuple, Vec4Tuple } from '../types.js';

export const EPSILON = 1e-7;
export const DEG_TO_RAD = Math.PI / 180;
export const RAD_TO_DEG = 180 / Math.PI;

export function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

export function cubicEaseInOut(t: number): number {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

export const Vec2 = {
  add(a: Vec2Tuple, b: Vec2Tuple): Vec2Tuple {
    return [a[0] + b[0], a[1] + b[1]];
  },
  sub(a: Vec2Tuple, b: Vec2Tuple): Vec2Tuple {
    return [a[0] - b[0], a[1] - b[1]];
  },
  scale(a: Vec2Tuple, s: number): Vec2Tuple {
    return [a[0] * s, a[1] * s];
  },
  dot(a: Vec2Tuple, b: Vec2Tuple): number {
    return a[0] * b[0] + a[1] * b[1];
  },
  cross(a: Vec2Tuple, b: Vec2Tuple): number {
    return a[0] * b[1] - a[1] * b[0];
  },
  lenSq(a: Vec2Tuple): number {
    return a[0] * a[0] + a[1] * a[1];
  },
  len(a: Vec2Tuple): number {
    return Math.hypot(a[0], a[1]);
  },
  dist(a: Vec2Tuple, b: Vec2Tuple): number {
    return Math.hypot(a[0] - b[0], a[1] - b[1]);
  },
  normalize(a: Vec2Tuple): Vec2Tuple {
    const l = Math.hypot(a[0], a[1]);
    return l > EPSILON ? [a[0] / l, a[1] / l] : [0, 0];
  },
  lerp(a: Vec2Tuple, b: Vec2Tuple, t: number): Vec2Tuple {
    return [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];
  },
};

export const Vec3 = {
  add(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  },
  sub(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  },
  scale(a: Vec3Tuple, s: number): Vec3Tuple {
    return [a[0] * s, a[1] * s, a[2] * s];
  },
  dot(a: Vec3Tuple, b: Vec3Tuple): number {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  },
  cross(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  },
  lenSq(a: Vec3Tuple): number {
    return a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  },
  len(a: Vec3Tuple): number {
    return Math.hypot(a[0], a[1], a[2]);
  },
  dist(a: Vec3Tuple, b: Vec3Tuple): number {
    return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  },
  normalize(a: Vec3Tuple): Vec3Tuple {
    const l = Math.hypot(a[0], a[1], a[2]);
    return l > EPSILON ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0];
  },
  lerp(a: Vec3Tuple, b: Vec3Tuple, t: number): Vec3Tuple {
    return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
  },
};

/**
 * Column-major 4x4 Float32Array matrix library for WebGPU ([0,1] Z) and WebGL2 ([-1,1] Z).
 * Explicitly right-handed and un-mirrored (positive determinant for pure rotations).
 */
export const Mat4 = {
  identity(): Float32Array {
    const m = new Float32Array(16);
    m[0] = 1;
    m[5] = 1;
    m[10] = 1;
    m[15] = 1;
    return m;
  },

  multiply(a: Float32Array, b: Float32Array, out = new Float32Array(16)): Float32Array {
    const a00 = a[0]!, a01 = a[1]!, a02 = a[2]!, a03 = a[3]!;
    const a10 = a[4]!, a11 = a[5]!, a12 = a[6]!, a13 = a[7]!;
    const a20 = a[8]!, a21 = a[9]!, a22 = a[10]!, a23 = a[11]!;
    const a30 = a[12]!, a31 = a[13]!, a32 = a[14]!, a33 = a[15]!;

    for (let col = 0; col < 4; col++) {
      const i = col * 4;
      const b0 = b[i]!, b1 = b[i + 1]!, b2 = b[i + 2]!, b3 = b[i + 3]!;
      out[i] = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
      out[i + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
      out[i + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
      out[i + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
    }
    return out;
  },

  /**
   * Right-handed lookAt matrix (Z-up world safe: handles collinear eye-target-up gracefully).
   */
  lookAt(eye: Vec3Tuple, target: Vec3Tuple, up: Vec3Tuple): Float32Array {
    let forward = Vec3.sub(target, eye);
    const fLen = Vec3.len(forward);
    forward = fLen > EPSILON ? Vec3.scale(forward, 1 / fLen) : [0, 1, 0];

    let upVec = Vec3.normalize(up);
    if (Math.abs(Vec3.dot(forward, upVec)) > 0.9995) {
      upVec = Math.abs(forward[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    }

    const side = Vec3.normalize(Vec3.cross(forward, upVec));
    const trueUp = Vec3.cross(side, forward);

    const out = new Float32Array(16);
    out[0] = side[0];
    out[1] = trueUp[0];
    out[2] = -forward[0];
    out[3] = 0;

    out[4] = side[1];
    out[5] = trueUp[1];
    out[6] = -forward[1];
    out[7] = 0;

    out[8] = side[2];
    out[9] = trueUp[2];
    out[10] = -forward[2];
    out[11] = 0;

    out[12] = -Vec3.dot(side, eye);
    out[13] = -Vec3.dot(trueUp, eye);
    out[14] = Vec3.dot(forward, eye);
    out[15] = 1;
    return out;
  },

  /**
   * Perspective projection for WebGPU clip space (Z in [0, 1]).
   */
  perspectiveZO(fovYRad: number, aspect: number, near: number, far: number): Float32Array {
    const f = 1.0 / Math.tan(fovYRad * 0.5);
    const nf = 1 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / Math.max(aspect, 1e-4);
    out[5] = f;
    out[10] = far * nf;
    out[11] = -1;
    out[14] = far * near * nf;
    return out;
  },

  /**
   * Perspective projection for WebGL2 clip space (Z in [-1, 1]).
   */
  perspectiveNO(fovYRad: number, aspect: number, near: number, far: number): Float32Array {
    const f = 1.0 / Math.tan(fovYRad * 0.5);
    const nf = 1 / (near - far);
    const out = new Float32Array(16);
    out[0] = f / Math.max(aspect, 1e-4);
    out[5] = f;
    out[10] = (far + near) * nf;
    out[11] = -1;
    out[14] = 2 * far * near * nf;
    return out;
  },

  /**
   * Orthographic projection for WebGPU clip space (Z in [0, 1]).
   * Left is always -X / minX and Right is +X / maxX (never mirrored!).
   */
  orthoZO(
    left: number,
    right: number,
    bottom: number,
    top: number,
    near: number,
    far: number
  ): Float32Array {
    const lr = 1 / (left - right);
    const bt = 1 / (bottom - top);
    const nf = 1 / (near - far);
    const out = new Float32Array(16);
    out[0] = -2 * lr;
    out[5] = -2 * bt;
    out[10] = nf;
    out[12] = (left + right) * lr;
    out[13] = (top + bottom) * bt;
    out[14] = near * nf;
    out[15] = 1;
    return out;
  },

  /**
   * Orthographic projection for WebGL2 clip space (Z in [-1, 1]).
   */
  orthoNO(
    left: number,
    right: number,
    bottom: number,
    top: number,
    near: number,
    far: number
  ): Float32Array {
    const lr = 1 / (left - right);
    const bt = 1 / (bottom - top);
    const nf = 1 / (near - far);
    const out = new Float32Array(16);
    out[0] = -2 * lr;
    out[5] = -2 * bt;
    out[10] = 2 * nf;
    out[12] = (left + right) * lr;
    out[13] = (top + bottom) * bt;
    out[14] = (far + near) * nf;
    out[15] = 1;
    return out;
  },

  invert(m: Float32Array): Float32Array | null {
    const a00 = m[0]!, a01 = m[1]!, a02 = m[2]!, a03 = m[3]!;
    const a10 = m[4]!, a11 = m[5]!, a12 = m[6]!, a13 = m[7]!;
    const a20 = m[8]!, a21 = m[9]!, a22 = m[10]!, a23 = m[11]!;
    const a30 = m[12]!, a31 = m[13]!, a32 = m[14]!, a33 = m[15]!;

    const b00 = a00 * a11 - a01 * a10;
    const b01 = a00 * a12 - a02 * a10;
    const b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11;
    const b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30;
    const b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31;
    const b10 = a21 * a33 - a23 * a31;
    const b11 = a22 * a33 - a23 * a32;

    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (Math.abs(det) < 1e-12) return null;
    det = 1.0 / det;

    const out = new Float32Array(16);
    out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
    out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
    out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
    out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
    out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
    out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
    out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
    out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
    out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return out;
  },

  transformVec4(m: Float32Array, v: Vec4Tuple): Vec4Tuple {
    const x = v[0], y = v[1], z = v[2], w = v[3];
    return [
      m[0]! * x + m[4]! * y + m[8]! * z + m[12]! * w,
      m[1]! * x + m[5]! * y + m[9]! * z + m[13]! * w,
      m[2]! * x + m[6]! * y + m[10]! * z + m[14]! * w,
      m[3]! * x + m[7]! * y + m[11]! * z + m[15]! * w,
    ];
  },

  determinant3x3(m: Float32Array): number {
    const a00 = m[0]!, a01 = m[1]!, a02 = m[2]!;
    const a10 = m[4]!, a11 = m[5]!, a12 = m[6]!;
    const a20 = m[8]!, a21 = m[9]!, a22 = m[10]!;
    return (
      a00 * (a11 * a22 - a12 * a21) -
      a01 * (a10 * a22 - a12 * a20) +
      a02 * (a10 * a21 - a11 * a20)
    );
  },
};

export interface Ray3 {
  origin: Vec3Tuple;
  direction: Vec3Tuple;
}

/**
 * Projects a 3D world point to viewport CSS pixels `(x, y)` (top-left origin, X right, Y down).
 * Invariant to RTL DOM direction: X=0 is always the physical left edge of the canvas.
 */
export function projectWorldToScreen(
  world: Vec3Tuple,
  viewProj: Float32Array,
  viewportWidth: number,
  viewportHeight: number
): { x: number; y: number; ndcZ: number; visible: boolean } {
  const clip = Mat4.transformVec4(viewProj, [world[0], world[1], world[2], 1]);
  if (Math.abs(clip[3]) < 1e-9) {
    return { x: 0, y: 0, ndcZ: 2, visible: false };
  }
  const invW = 1 / clip[3];
  const ndcX = clip[0] * invW;
  const ndcY = clip[1] * invW;
  const ndcZ = clip[2] * invW;
  const x = (ndcX * 0.5 + 0.5) * viewportWidth;
  const y = (0.5 - ndcY * 0.5) * viewportHeight;
  const visible = clip[3] > 0 && ndcX >= -1.2 && ndcX <= 1.2 && ndcY >= -1.2 && ndcY <= 1.2;
  return { x, y, ndcZ, visible };
}

/**
 * Unprojects a viewport CSS pixel coordinate `(screenX, screenY)` into a 3D world-space ray.
 */
export function unprojectScreenToRay(
  screenX: number,
  screenY: number,
  invViewProj: Float32Array,
  viewportWidth: number,
  viewportHeight: number,
  zeroToOneDepth = false
): Ray3 {
  const ndcX = (screenX / Math.max(1, viewportWidth)) * 2 - 1;
  const ndcY = 1 - (screenY / Math.max(1, viewportHeight)) * 2;
  const nearZ = zeroToOneDepth ? 0 : -1;
  const farZ = 1;

  const nearClip = Mat4.transformVec4(invViewProj, [ndcX, ndcY, nearZ, 1]);
  const farClip = Mat4.transformVec4(invViewProj, [ndcX, ndcY, farZ, 1]);

  const nw = Math.abs(nearClip[3]) > 1e-12 ? 1 / nearClip[3] : 1;
  const fw = Math.abs(farClip[3]) > 1e-12 ? 1 / farClip[3] : 1;

  const nearPt: Vec3Tuple = [nearClip[0] * nw, nearClip[1] * nw, nearClip[2] * nw];
  const farPt: Vec3Tuple = [farClip[0] * fw, farClip[1] * fw, farClip[2] * fw];
  return {
    origin: nearPt,
    direction: Vec3.normalize(Vec3.sub(farPt, nearPt)),
  };
}

export function boxesOverlap2D(a: BoundingBox2, b: BoundingBox2): boolean {
  return a.min[0] <= b.max[0] && a.max[0] >= b.min[0] && a.min[1] <= b.max[1] && a.max[1] >= b.min[1];
}

export function boxContainsBox2D(outer: BoundingBox2, inner: BoundingBox2): boolean {
  return (
    inner.min[0] >= outer.min[0] &&
    inner.max[0] <= outer.max[0] &&
    inner.min[1] >= outer.min[1] &&
    inner.max[1] <= outer.max[1]
  );
}

export function boxesOverlap3D(a: BoundingBox3, b: BoundingBox3): boolean {
  return (
    a.min[0] <= b.max[0] &&
    a.max[0] >= b.min[0] &&
    a.min[1] <= b.max[1] &&
    a.max[1] >= b.min[1] &&
    a.min[2] <= b.max[2] &&
    a.max[2] >= b.min[2]
  );
}

/**
 * Slab method ray-AABB intersection returning entry distance `t >= 0` or `null`.
 */
export function intersectRayAABB3(
  ray: Ray3,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number,
  maxT = Infinity
): number | null {
  let tmin = 0;
  let tmax = maxT;

  for (let axis = 0; axis < 3; axis++) {
    const o = ray.origin[axis]!;
    const d = ray.direction[axis]!;
    const bmin = axis === 0 ? minX : axis === 1 ? minY : minZ;
    const bmax = axis === 0 ? maxX : axis === 1 ? maxY : maxZ;

    if (Math.abs(d) < 1e-12) {
      if (o < bmin || o > bmax) return null;
    } else {
      const invD = 1 / d;
      let t1 = (bmin - o) * invD;
      let t2 = (bmax - o) * invD;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      if (t1 > tmin) tmin = t1;
      if (t2 < tmax) tmax = t2;
      if (tmin > tmax) return null;
    }
  }
  return tmin <= maxT && tmax >= 0 ? Math.max(0, tmin) : null;
}

/**
 * Möller–Trumbore ray-triangle intersection.
 */
export function intersectRayTriangle(
  ray: Ray3,
  v0: Vec3Tuple,
  v1: Vec3Tuple,
  v2: Vec3Tuple,
  maxT = Infinity
): { t: number; point: Vec3Tuple } | null {
  const e1x = v1[0] - v0[0];
  const e1y = v1[1] - v0[1];
  const e1z = v1[2] - v0[2];
  const e2x = v2[0] - v0[0];
  const e2y = v2[1] - v0[1];
  const e2z = v2[2] - v0[2];

  const dx = ray.direction[0];
  const dy = ray.direction[1];
  const dz = ray.direction[2];

  const hx = dy * e2z - dz * e2y;
  const hy = dz * e2x - dx * e2z;
  const hz = dx * e2y - dy * e2x;

  const a = e1x * hx + e1y * hy + e1z * hz;
  if (a > -1e-9 && a < 1e-9) return null;

  const f = 1.0 / a;
  const sx = ray.origin[0] - v0[0];
  const sy = ray.origin[1] - v0[1];
  const sz = ray.origin[2] - v0[2];

  const u = f * (sx * hx + sy * hy + sz * hz);
  if (u < 0.0 || u > 1.0) return null;

  const qx = sy * e1z - sz * e1y;
  const qy = sz * e1x - sx * e1z;
  const qz = sx * e1y - sy * e1x;

  const v = f * (dx * qx + dy * qy + dz * qz);
  if (v < 0.0 || u + v > 1.0) return null;

  const t = f * (e2x * qx + e2y * qy + e2z * qz);
  if (t > 1e-6 && t <= maxT) {
    return {
      t,
      point: [ray.origin[0] + dx * t, ray.origin[1] + dy * t, ray.origin[2] + dz * t],
    };
  }
  return null;
}

/**
 * Minimum distance from 2D point `p` to segment `a -> b`, returning closest point as well.
 */
export function pointToSegmentDistance2D(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number
): { distance: number; closestX: number; closestY: number; t: number } {
  const abx = bx - ax;
  const aby = by - ay;
  const lenSq = abx * abx + aby * aby;
  let t = 0;
  if (lenSq > 1e-12) {
    t = clamp(((px - ax) * abx + (py - ay) * aby) / lenSq, 0, 1);
  }
  const cx = ax + abx * t;
  const cy = ay + aby * t;
  return {
    distance: Math.hypot(px - cx, py - cy),
    closestX: cx,
    closestY: cy,
    t,
  };
}

export function pointInTriangle2D(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number
): boolean {
  const d1 = (px - bx) * (ay - by) - (ax - bx) * (py - by);
  const d2 = (px - cx) * (by - cy) - (bx - cx) * (py - cy);
  const d3 = (px - ax) * (cy - ay) - (cx - ax) * (py - ay);
  const hasNeg = d1 < -1e-9 || d2 < -1e-9 || d3 < -1e-9;
  const hasPos = d1 > 1e-9 || d2 > 1e-9 || d3 > 1e-9;
  return !(hasNeg && hasPos);
}
