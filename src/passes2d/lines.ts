import type { Batch2D, LinetypeMarker2D, Vec2Tuple, Vec4Tuple } from '../types.js';

export type JoinStyle2D = 'miter' | 'bevel';

export interface PolylineJoinOptions {
  closed?: boolean;
  strokeWidth: number;
  joinStyle?: JoinStyle2D;
  /** Maximum ratio of miter length to half stroke width before falling back to bevel (default 4.0). */
  miterLimit?: number;
  color: Vec4Tuple;
  pickId: number;
}

/**
 * Expands a 2D polyline with true world-space thickness into exact mitered / beveled triangle mesh
 * geometry (`triangles_xy`, `triangle_colors`, `triangle_pick_ids`) for crisp thick architectural walls & polylines.
 */
export function tessellateThickPolyline2D(
  points: readonly Vec2Tuple[],
  options: PolylineJoinOptions
): {
  trianglesXY: Float32Array;
  triangleColors: Float32Array;
  pickIds: Uint32Array;
} {
  const n = points.length;
  if (n < 2 || options.strokeWidth <= 0) {
    return {
      trianglesXY: new Float32Array(0),
      triangleColors: new Float32Array(0),
      pickIds: new Uint32Array(0),
    };
  }

  const halfW = options.strokeWidth * 0.5;
  const miterLimit = options.miterLimit ?? 4.0;
  const forceBevel = options.joinStyle === 'bevel';
  const closed = Boolean(options.closed && n >= 3);

  const verts: number[] = [];
  const pushTri = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number) => {
    verts.push(ax, ay, bx, by, cx, cy);
  };

  const segCount = closed ? n : n - 1;
  const dirs: Vec2Tuple[] = [];
  const normals: Vec2Tuple[] = [];

  for (let i = 0; i < segCount; i++) {
    const p0 = points[i]!;
    const p1 = points[(i + 1) % n]!;
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    dirs.push([ux, uy]);
    normals.push([-uy, ux]);
  }

  // Segment quads
  for (let i = 0; i < segCount; i++) {
    const p0 = points[i]!;
    const p1 = points[(i + 1) % n]!;
    const nrm = normals[i]!;
    const ox = nrm[0] * halfW;
    const oy = nrm[1] * halfW;

    const l0x = p0[0] + ox, l0y = p0[1] + oy;
    const r0x = p0[0] - ox, r0y = p0[1] - oy;
    const l1x = p1[0] + ox, l1y = p1[1] + oy;
    const r1x = p1[0] - ox, r1y = p1[1] - oy;

    pushTri(l0x, l0y, r0x, r0y, l1x, l1y);
    pushTri(r0x, r0y, r1x, r1y, l1x, l1y);
  }

  // Interior joins (miter or bevel)
  const joinStart = closed ? 0 : 1;
  const joinEnd = closed ? n : n - 1;
  for (let idx = joinStart; idx < joinEnd; idx++) {
    const prevSeg = (idx - 1 + segCount) % segCount;
    const nextSeg = idx % segCount;
    const p = points[idx]!;
    const d0 = dirs[prevSeg]!;
    const d1 = dirs[nextSeg]!;
    const n0 = normals[prevSeg]!;
    const n1 = normals[nextSeg]!;

    const cross = d0[0] * d1[1] - d0[1] * d1[0];
    if (Math.abs(cross) < 1e-6) continue;

    // Outer side of turn: if cross < 0 (right turn), +normal is outer; if cross > 0 (left turn), -normal is outer
    const sign = cross < 0 ? 1 : -1;
    const out0x = p[0] + n0[0] * halfW * sign;
    const out0y = p[1] + n0[1] * halfW * sign;
    const out1x = p[0] + n1[0] * halfW * sign;
    const out1y = p[1] + n1[1] * halfW * sign;

    // Bevel base wedge
    pushTri(p[0], p[1], out0x, out0y, out1x, out1y);

    if (!forceBevel) {
      // Compute miter intersection of outer offset lines
      const mx = n0[0] * sign + n1[0] * sign;
      const my = n0[1] * sign + n1[1] * sign;
      const mLenSq = mx * mx + my * my;
      if (mLenSq > 1e-6) {
        const mUnitX = mx / Math.sqrt(mLenSq);
        const mUnitY = my / Math.sqrt(mLenSq);
        const denom = mUnitX * n0[0] * sign + mUnitY * n0[1] * sign;
        if (denom > 1e-4) {
          const miterRatio = 1 / denom;
          if (miterRatio <= miterLimit) {
            const tipX = p[0] + mUnitX * halfW * miterRatio;
            const tipY = p[1] + mUnitY * halfW * miterRatio;
            pushTri(out0x, out0y, tipX, tipY, out1x, out1y);
          }
        }
      }
    }
  }

  const triCount = verts.length / 6;
  const trianglesXY = new Float32Array(verts);
  const triangleColors = new Float32Array(triCount * 4);
  const pickIds = new Uint32Array(triCount);
  for (let i = 0; i < triCount; i++) {
    triangleColors[i * 4] = options.color[0];
    triangleColors[i * 4 + 1] = options.color[1];
    triangleColors[i * 4 + 2] = options.color[2];
    triangleColors[i * 4 + 3] = options.color[3];
    pickIds[i] = options.pickId;
  }

  return { trianglesXY, triangleColors, pickIds };
}

/**
 * Generates periodic inline text/shape markers along polyline segments for complex CAD linetypes
 * (e.g. `---- GAS ---- GAS ----` or `---- ביוב ----`).
 */
export function expandComplexLinetypeMarkers(
  points: readonly Vec2Tuple[],
  options: {
    periodWorld: number;
    textCodepoints: readonly number[];
    glyphAdvanceWorld: number;
    glyphSizeWorld: number;
    color: Vec4Tuple;
    pickId: number;
  }
): LinetypeMarker2D[] {
  const markers: LinetypeMarker2D[] = [];
  if (points.length < 2 || options.periodWorld <= 1e-6 || options.textCodepoints.length === 0) {
    return markers;
  }

  let distCarry = options.periodWorld * 0.5;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i]!;
    const p1 = points[i + 1]!;
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const segLen = Math.hypot(dx, dy);
    if (segLen < 1e-6) continue;

    const ux = dx / segLen;
    const uy = dy / segLen;
    let angle = Math.atan2(dy, dx);
    // Keep inline linetype text upright so Hebrew/Latin labels never appear upside-down
    if (angle > Math.PI * 0.5 || angle < -Math.PI * 0.5) {
      angle += Math.PI;
    }

    let cursor = distCarry;
    while (cursor < segLen) {
      const totalRun = (options.textCodepoints.length - 1) * options.glyphAdvanceWorld;
      for (let c = 0; c < options.textCodepoints.length; c++) {
        const offset = (c * options.glyphAdvanceWorld - totalRun * 0.5) * (ux >= 0 ? 1 : -1);
        markers.push({
          position: [p0[0] + ux * (cursor + offset), p0[1] + uy * (cursor + offset)],
          angle_rad: angle,
          glyph_codepoint: options.textCodepoints[c]!,
          size: options.glyphSizeWorld,
          color_rgba: options.color,
          pick_id: options.pickId,
        });
      }
      cursor += options.periodWorld;
    }
    distCarry = cursor - segLen;
  }

  return markers;
}

/**
 * Packs a `Batch2D`'s instanced line segments into a contiguous GPU-ready `Float32Array`
 * (14 floats = 56 bytes per segment instance):
 * `[x0, y0, x1, y1, r, g, b, a, width, worldSpaceFlag, dashLen, gapLen, dashPhase, pickIdAsFloatBits]`.
 */
export const LINE_INSTANCE_STRIDE_FLOATS = 14;
export const LINE_INSTANCE_STRIDE_BYTES = 56;

export function packLineInstances2D(batch: Batch2D): Float32Array {
  const segCount = Math.floor(batch.lines_xy.length / 4);
  const buf = new ArrayBuffer(segCount * LINE_INSTANCE_STRIDE_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  const worldSpace = batch.world_space_widths ? 1.0 : 0.0;

  for (let i = 0; i < segCount; i++) {
    const base = i * LINE_INSTANCE_STRIDE_FLOATS;
    const lo = i * 4;
    f32[base] = batch.lines_xy[lo] ?? 0;
    f32[base + 1] = batch.lines_xy[lo + 1] ?? 0;
    f32[base + 2] = batch.lines_xy[lo + 2] ?? 0;
    f32[base + 3] = batch.lines_xy[lo + 3] ?? 0;

    f32[base + 4] = batch.line_colors[lo] ?? 1;
    f32[base + 5] = batch.line_colors[lo + 1] ?? 1;
    f32[base + 6] = batch.line_colors[lo + 2] ?? 1;
    f32[base + 7] = batch.line_colors[lo + 3] ?? 1;

    f32[base + 8] = Math.max(0.5, batch.line_widths[i] ?? 1);
    f32[base + 9] = worldSpace;

    f32[base + 10] = batch.dash_params[lo] ?? 0;
    f32[base + 11] = batch.dash_params[lo + 1] ?? 0;
    f32[base + 12] = batch.dash_params[lo + 2] ?? 0;
    u32[base + 13] = batch.pick_ids[i] ?? 0;
  }

  return f32;
}

export const LINE_2D_WGSL = /* wgsl */ `
struct ViewUniforms2D {
  viewProj: mat4x4<f32>,
  viewportSize: vec2<f32>,
  worldUnitsPerPixel: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> uView: ViewUniforms2D;

struct LineInstance {
  @location(0) endpoints: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) widthAndSpace: vec2<f32>,
  @location(3) dashAndPick: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) alongAndEdge: vec2<f32>,
  @location(2) dashParams: vec3<f32>,
  @location(3) @interpolate(flat) pickId: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: LineInstance) -> VertexOut {
  var quad = array<vec2<f32>, 6>(
    vec2<f32>(0.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0,  1.0),
    vec2<f32>(0.0, -1.0),
    vec2<f32>(1.0,  1.0),
    vec2<f32>(0.0,  1.0)
  );
  let q = quad[vid];
  let p0 = inst.endpoints.xy;
  let p1 = inst.endpoints.zw;
  let delta = p1 - p0;
  let segLen = max(length(delta), 1e-6);
  let dir = delta / segLen;
  let normal = vec2<f32>(-dir.y, dir.x);

  let pxWidth = select(inst.widthAndSpace.x, inst.widthAndSpace.x / max(uView.worldUnitsPerPixel, 1e-7), inst.widthAndSpace.y > 0.5);
  let halfWorld = max(pxWidth, 1.0) * 0.5 * uView.worldUnitsPerPixel;

  let worldPos = mix(p0, p1, q.x) + normal * (q.y * halfWorld);
  var out: VertexOut;
  out.clipPos = uView.viewProj * vec4<f32>(worldPos, 0.0, 1.0);
  out.color = inst.color;
  out.alongAndEdge = vec2<f32>(q.x * segLen, q.y);
  out.dashParams = inst.dashAndPick.xyz;
  out.pickId = bitcast<u32>(inst.dashAndPick.w);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let dashLen = in.dashParams.x;
  let gapLen = in.dashParams.y;
  let period = dashLen + gapLen;
  if (dashLen > 0.0 && gapLen > 0.0) {
    let d = fract((in.alongAndEdge.x + in.dashParams.z) / period) * period;
    if (d > dashLen) {
      discard;
    }
  }
  let edgeAlpha = 1.0 - smoothstep(0.75, 1.0, abs(in.alongAndEdge.y));
  return vec4<f32>(in.color.rgb, in.color.a * edgeAlpha);
}
`;

export const LINE_2D_GLSL_VERT = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform mat4 u_viewProj;
uniform vec2 u_viewportSize;
uniform float u_worldUnitsPerPixel;

layout(location = 0) in vec4 a_endpoints;
layout(location = 1) in vec4 a_color;
layout(location = 2) in vec2 a_widthAndSpace;
layout(location = 3) in vec3 a_dashParams;
layout(location = 4) in uint a_pickId;

out vec4 v_color;
out vec2 v_alongAndEdge;
out vec3 v_dashParams;
flat out uint v_pickId;

void main() {
  vec2 quad[6] = vec2[6](
    vec2(0.0, -1.0),
    vec2(1.0, -1.0),
    vec2(1.0,  1.0),
    vec2(0.0, -1.0),
    vec2(1.0,  1.0),
    vec2(0.0,  1.0)
  );
  vec2 q = quad[gl_VertexID];
  vec2 p0 = a_endpoints.xy;
  vec2 p1 = a_endpoints.zw;
  vec2 delta = p1 - p0;
  float segLen = max(length(delta), 1e-6);
  vec2 dir = delta / segLen;
  vec2 normal = vec2(-dir.y, dir.x);

  float pxWidth = a_widthAndSpace.y > 0.5
    ? (a_widthAndSpace.x / max(u_worldUnitsPerPixel, 1e-7))
    : a_widthAndSpace.x;
  float halfWorld = max(pxWidth, 1.0) * 0.5 * u_worldUnitsPerPixel;

  vec2 worldPos = mix(p0, p1, q.x) + normal * (q.y * halfWorld);
  gl_Position = u_viewProj * vec4(worldPos, 0.0, 1.0);
  v_color = a_color;
  v_alongAndEdge = vec2(q.x * segLen, q.y);
  v_dashParams = a_dashParams;
  v_pickId = a_pickId;
}
`;

export const LINE_2D_GLSL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

in vec4 v_color;
in vec2 v_alongAndEdge;
in vec3 v_dashParams;
flat in uint v_pickId;

layout(location = 0) out vec4 fragColor;

void main() {
  float dashLen = v_dashParams.x;
  float gapLen = v_dashParams.y;
  float period = dashLen + gapLen;
  if (dashLen > 0.0 && gapLen > 0.0) {
    float d = fract((v_alongAndEdge.x + v_dashParams.z) / period) * period;
    if (d > dashLen) discard;
  }
  float edgeAlpha = 1.0 - smoothstep(0.75, 1.0, abs(v_alongAndEdge.y));
  fragColor = vec4(v_color.rgb, v_color.a * edgeAlpha);
}
`;
