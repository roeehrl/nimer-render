import type {
  Batch3D,
  BoundingBox3,
  HatchPatternKind,
  SectionBox,
  SectionPlane,
  Vec3Tuple,
  Vec4Tuple,
} from '../types.js';
import { Vec3 } from '../math/linalg.js';

export const MAX_ACTIVE_SECTION_PLANES = 6;

/**
 * Converts a 3D `SectionBox` (with optional Z-axis rotation) into 6 inward-facing `SectionPlane`s
 * (`dot(normal, p) + constant >= 0` keeps points inside the box).
 */
export function sectionBoxToPlanes(box: SectionBox): SectionPlane[] {
  if (!box.enabled) return [];

  const cx = (box.bounds.min[0] + box.bounds.max[0]) * 0.5;
  const cy = (box.bounds.min[1] + box.bounds.max[1]) * 0.5;
  const cz = (box.bounds.min[2] + box.bounds.max[2]) * 0.5;
  const hx = (box.bounds.max[0] - box.bounds.min[0]) * 0.5;
  const hy = (box.bounds.max[1] - box.bounds.min[1]) * 0.5;
  const hz = (box.bounds.max[2] - box.bounds.min[2]) * 0.5;

  const rot = box.rotationZRad ?? 0;
  const c = Math.cos(rot);
  const s = Math.sin(rot);

  const axisX: Vec3Tuple = [c, s, 0];
  const axisY: Vec3Tuple = [-s, c, 0];
  const axisZ: Vec3Tuple = [0, 0, 1];
  const center: Vec3Tuple = [cx, cy, cz];

  const makePlane = (idSuffix: string, inwardNormal: Vec3Tuple, halfExtent: number): SectionPlane => {
    // Boundary point on face has outward normal = -inwardNormal, so pointOnFace = center - inwardNormal * halfExtent
    // Plane eq: dot(inwardNormal, p - pointOnFace) >= 0 => dot(inwardNormal, p) - dot(inwardNormal, center) + halfExtent >= 0
    const constant = halfExtent - Vec3.dot(inwardNormal, center);
    return {
      id: `${box.id}:${idSuffix}`,
      normal: inwardNormal,
      constant,
      enabled: true,
      showCapFill: box.showCapFill,
    };
  };

  return [
    makePlane('minX', axisX, hx),
    makePlane('maxX', Vec3.scale(axisX, -1), hx),
    makePlane('minY', axisY, hy),
    makePlane('maxY', Vec3.scale(axisY, -1), hy),
    makePlane('minZ', axisZ, hz),
    makePlane('maxZ', Vec3.scale(axisZ, -1), hz),
  ];
}

export interface SectionCutSegment3D {
  p0: Vec3Tuple;
  p1: Vec3Tuple;
  pickId: number;
  storeyId: string;
  materialId: string;
  hatch: HatchPatternKind;
  hatchSpacing: number;
  color: Vec4Tuple;
}

/**
 * Analytically slices 3D triangle batches against a `SectionPlane` (`dot(normal, p) + constant = 0`)
 * producing exact 3D cut contour segments tagged with each cut element's `cut_hatch` material hatch,
 * plus an oriented section-cap quad covering the scene bounds for GPU stencil-capped hatched cut fills!
 */
export function computeSectionCutContours(
  batches: readonly Batch3D[],
  plane: SectionPlane,
  otherClipPlanes: readonly SectionPlane[] = []
): SectionCutSegment3D[] {
  if (!plane.enabled) return [];
  const n = Vec3.normalize(plane.normal);
  const nLen = Vec3.len(plane.normal) || 1;
  const c = plane.constant / nLen;
  const segments: SectionCutSegment3D[] = [];

  const isClippedByOthers = (pt: Vec3Tuple, storeyId: string): boolean => {
    for (const other of otherClipPlanes) {
      if (!other.enabled || other.id === plane.id) continue;
      if (other.storeyId && other.storeyId !== storeyId) continue;
      if (Vec3.dot(other.normal, pt) + other.constant < -1e-5) return true;
    }
    return false;
  };

  for (const batch of batches) {
    if (plane.storeyId && plane.storeyId !== batch.storey_id) continue;
    const pos = batch.positions_f32;
    const idx = batch.indices_u32;
    const triCount = Math.floor(idx.length / 3);
    const perTriPick = batch.pick_ids_u32.length === triCount;
    const hatch: HatchPatternKind = batch.cut_hatch ?? inferMaterialCutHatch(batch.material_id);
    const spacing = batch.cut_hatch_spacing ?? 0.12;
    const color: Vec4Tuple = plane.capColor ?? batch.material_color ?? [0.22, 0.24, 0.28, 1.0];

    for (let t = 0; t < triCount; t++) {
      const i0 = idx[t * 3]!;
      const i1 = idx[t * 3 + 1]!;
      const i2 = idx[t * 3 + 2]!;

      const v0: Vec3Tuple = [pos[i0 * 3]!, pos[i0 * 3 + 1]!, pos[i0 * 3 + 2]!];
      const v1: Vec3Tuple = [pos[i1 * 3]!, pos[i1 * 3 + 1]!, pos[i1 * 3 + 2]!];
      const v2: Vec3Tuple = [pos[i2 * 3]!, pos[i2 * 3 + 1]!, pos[i2 * 3 + 2]!];

      const d0 = Vec3.dot(n, v0) + c;
      const d1 = Vec3.dot(n, v1) + c;
      const d2 = Vec3.dot(n, v2) + c;

      if ((d0 > 0 && d1 > 0 && d2 > 0) || (d0 < 0 && d1 < 0 && d2 < 0)) continue;

      const hits: Vec3Tuple[] = [];
      const checkEdge = (a: Vec3Tuple, b: Vec3Tuple, da: number, db: number) => {
        if (Math.abs(da) <= 1e-7 && Math.abs(db) <= 1e-7) return;
        if ((da >= 0 && db < 0) || (da < 0 && db >= 0)) {
          const alpha = da / (da - db);
          hits.push(Vec3.lerp(a, b, alpha));
        }
      };

      checkEdge(v0, v1, d0, d1);
      checkEdge(v1, v2, d1, d2);
      checkEdge(v2, v0, d2, d0);

      if (hits.length >= 2) {
        const p0 = hits[0]!;
        const p1 = hits[1]!;
        if (Vec3.dist(p0, p1) > 1e-5) {
          const mid = Vec3.lerp(p0, p1, 0.5);
          if (!isClippedByOthers(mid, batch.storey_id)) {
            const pickId = perTriPick
              ? (batch.pick_ids_u32[t] ?? 0)
              : (batch.pick_ids_u32[i0] ?? 0);
            segments.push({
              p0,
              p1,
              pickId,
              storeyId: batch.storey_id,
              materialId: batch.material_id,
              hatch,
              hatchSpacing: spacing,
              color,
            });
          }
        }
      }
    }
  }

  return segments;
}

export function inferMaterialCutHatch(materialId: string): HatchPatternKind {
  const m = materialId.toLowerCase();
  if (m.includes('concrete') || m.includes('beton') || m.includes('mamad')) return 'concrete';
  if (m.includes('brick') || m.includes('masonry') || m.includes('block')) return 'masonry';
  if (m.includes('steel') || m.includes('metal')) return 'steel';
  if (m.includes('wood') || m.includes('timber')) return 'timber';
  if (m.includes('insul')) return 'insulation';
  if (m.includes('partition') || m.includes('gypsum')) return 'partition';
  return 'diagonal_45';
}

/**
 * Builds a world-space 3D quad (2 triangles = 18 floats XYZ + 12 floats local plane UV)
 * lying on `SectionPlane` covering `bounds`, used by WebGPU & WebGL2 stencil-capping passes
 * (`stencil != 0` where back-faces exceed front-faces) to draw hatched solid section fills!
 */
export function buildSectionCapQuad3D(
  plane: SectionPlane,
  bounds: BoundingBox3
): {
  positionsF32: Float32Array;
  planeUvsF32: Float32Array;
  tangentU: Vec3Tuple;
  tangentV: Vec3Tuple;
} {
  const n = Vec3.normalize(plane.normal);
  const nLen = Vec3.len(plane.normal) || 1;
  const c = plane.constant / nLen;

  const center: Vec3Tuple = [
    (bounds.min[0] + bounds.max[0]) * 0.5,
    (bounds.min[1] + bounds.max[1]) * 0.5,
    (bounds.min[2] + bounds.max[2]) * 0.5,
  ];
  const distToPlane = Vec3.dot(n, center) + c;
  const originOnPlane = Vec3.sub(center, Vec3.scale(n, distToPlane));

  const refAxis: Vec3Tuple = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const tangentU = Vec3.normalize(Vec3.cross(refAxis, n));
  const tangentV = Vec3.normalize(Vec3.cross(n, tangentU));

  const radius = Math.max(2.0, Vec3.len(Vec3.sub(bounds.max, bounds.min)));
  const corners: [number, number][] = [
    [-radius, -radius],
    [radius, -radius],
    [radius, radius],
    [-radius, -radius],
    [radius, radius],
    [-radius, radius],
  ];

  const positionsF32 = new Float32Array(18);
  const planeUvsF32 = new Float32Array(12);
  for (let i = 0; i < 6; i++) {
    const [u, v] = corners[i]!;
    const p = Vec3.add(
      originOnPlane,
      Vec3.add(Vec3.scale(tangentU, u), Vec3.scale(tangentV, v))
    );
    positionsF32[i * 3] = p[0];
    positionsF32[i * 3 + 1] = p[1];
    positionsF32[i * 3 + 2] = p[2];
    planeUvsF32[i * 2] = u;
    planeUvsF32[i * 2 + 1] = v;
  }

  return { positionsF32, planeUvsF32, tangentU, tangentV };
}

export const SECTION_CAP_3D_WGSL = /* wgsl */ `
struct SectionCapUniforms {
  viewProj: mat4x4<f32>,
  hatchParams: vec4<f32>, // x=patternId, y=spacing, z=lineWidth, w=unused
  strokeColor: vec4<f32>,
  fillBgColor: vec4<f32>,
};

@group(0) @binding(0) var<uniform> uCap: SectionCapUniforms;

struct CapVertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) planeUv: vec2<f32>,
};

struct CapVertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) planeUv: vec2<f32>,
};

@vertex
fn vs_main(in: CapVertexIn) -> CapVertexOut {
  var out: CapVertexOut;
  out.clipPos = uCap.viewProj * vec4<f32>(in.pos, 1.0);
  out.planeUv = in.planeUv;
  return out;
}

@fragment
fn fs_main(in: CapVertexOut) -> @location(0) vec4<f32> {
  let pat = i32(round(uCap.hatchParams.x));
  let pitch = max(uCap.hatchParams.y, 0.02);
  let halfW = max(uCap.hatchParams.z, 0.004) * 0.5;
  let diag = (in.planeUv.x + in.planeUv.y) * 0.70710678;
  let wrapped = abs((diag - floor(diag / pitch) * pitch) - pitch * 0.5);
  let onLine = select(0.0, 1.0, (pitch * 0.5 - wrapped) <= halfW);

  if (pat == 0) {
    return uCap.strokeColor;
  }
  return mix(uCap.fillBgColor, uCap.strokeColor, onLine);
}
`;

export const SECTION_CAP_3D_GLSL_VERT = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform mat4 u_viewProj;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec2 a_planeUv;

out vec2 v_planeUv;

void main() {
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
  v_planeUv = a_planeUv;
}
`;

export const SECTION_CAP_3D_GLSL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform vec4 u_hatchParams;
uniform vec4 u_strokeColor;
uniform vec4 u_fillBgColor;

in vec2 v_planeUv;
layout(location = 0) out vec4 fragColor;

void main() {
  int pat = int(floor(u_hatchParams.x + 0.5));
  if (pat == 0) {
    fragColor = u_strokeColor;
    return;
  }
  float pitch = max(u_hatchParams.y, 0.02);
  float halfW = max(u_hatchParams.z, 0.004) * 0.5;
  float diag = (v_planeUv.x + v_planeUv.y) * 0.70710678;
  float wrapped = abs((diag - floor(diag / pitch) * pitch) - pitch * 0.5);
  float onLine = (pitch * 0.5 - wrapped) <= halfW ? 1.0 : 0.0;
  fragColor = mix(u_fillBgColor, u_strokeColor, onLine);
}
`;
