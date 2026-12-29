import type { ArcPrimitive2D, Batch2D } from '../types.js';
import { distanceToArcPrimitive2D } from '../math/bvh.js';
import { clamp } from '../math/linalg.js';

export const ARC_INSTANCE_STRIDE_FLOATS = 16;
export const ARC_INSTANCE_STRIDE_BYTES = 64;

/**
 * Packs analytical GPU arc/circle/ellipse primitives into a 16-float (64-byte) instance buffer:
 * `[cx, cy, rx, ry, rotation, startAngle, endAngle, strokeWidth, worldWidthFlag, dashLen, gapLen, pickIdBits, r, g, b, a]`
 */
export function packArcInstances2D(batch: Batch2D): Float32Array {
  const count = batch.arcs.length;
  const buf = new ArrayBuffer(count * ARC_INSTANCE_STRIDE_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  for (let i = 0; i < count; i++) {
    const arc = batch.arcs[i]!;
    const base = i * ARC_INSTANCE_STRIDE_FLOATS;
    f32[base] = arc.center[0];
    f32[base + 1] = arc.center[1];
    f32[base + 2] = Math.max(1e-6, arc.radius_x);
    f32[base + 3] = Math.max(1e-6, arc.radius_y);
    f32[base + 4] = arc.rotation_rad;
    f32[base + 5] = arc.start_angle_rad;
    f32[base + 6] = arc.end_angle_rad;
    f32[base + 7] = Math.max(0.5, arc.stroke_width);
    f32[base + 8] = arc.world_space_width ? 1.0 : 0.0;
    f32[base + 9] = arc.dash_length ?? 0;
    f32[base + 10] = arc.gap_length ?? 0;
    u32[base + 11] = arc.pick_id;
    f32[base + 12] = arc.color_rgba[0];
    f32[base + 13] = arc.color_rgba[1];
    f32[base + 14] = arc.color_rgba[2];
    f32[base + 15] = arc.color_rgba[3];
  }

  return f32;
}

/**
 * Exact CPU reference evaluator matching the analytical GPU fragment shader,
 * returning anti-aliased coverage alpha `[0..1]` at any arbitrary zoom level (`worldUnitsPerPixel`).
 */
export function evaluateArcCoverage2D(
  worldX: number,
  worldY: number,
  arc: ArcPrimitive2D,
  worldUnitsPerPixel: number
): number {
  const { distance } = distanceToArcPrimitive2D(worldX, worldY, arc);
  const strokeWorld = arc.world_space_width
    ? Math.max(arc.stroke_width, worldUnitsPerPixel)
    : Math.max(arc.stroke_width, 1.0) * worldUnitsPerPixel;
  const halfStroke = strokeWorld * 0.5;
  const aaWidth = Math.max(worldUnitsPerPixel * 0.75, 1e-12);
  const signed = distance - halfStroke;
  return clamp(0.5 - signed / aaWidth, 0, 1);
}

export const ARC_2D_WGSL = /* wgsl */ `
struct ViewUniforms2D {
  viewProj: mat4x4<f32>,
  viewportSize: vec2<f32>,
  worldUnitsPerPixel: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> uView: ViewUniforms2D;

struct ArcInstance {
  @location(0) centerAndRadii: vec4<f32>,   // cx, cy, rx, ry
  @location(1) anglesAndWidth: vec4<f32>,   // rot, startAngle, endAngle, strokeWidth
  @location(2) flagsAndDash: vec4<f32>,     // worldFlag, dashLen, gapLen, pickIdBits
  @location(3) color: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) localPos: vec2<f32>,
  @location(1) radii: vec2<f32>,
  @location(2) anglesAndStrokeWorld: vec3<f32>,
  @location(3) dash: vec2<f32>,
  @location(4) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: ArcInstance) -> VertexOut {
  var quad = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0)
  );
  let q = quad[vid];
  let strokeWorld = select(
    max(inst.anglesAndWidth.w, 1.0) * uView.worldUnitsPerPixel,
    max(inst.anglesAndWidth.w, uView.worldUnitsPerPixel),
    inst.flagsAndDash.x > 0.5
  );
  let pad = strokeWorld + 2.0 * uView.worldUnitsPerPixel;
  let local = q * (inst.centerAndRadii.zw + vec2<f32>(pad, pad));

  let c = cos(inst.anglesAndWidth.x);
  let s = sin(inst.anglesAndWidth.x);
  let rotated = vec2<f32>(local.x * c - local.y * s, local.x * s + local.y * c);
  let worldPos = inst.centerAndRadii.xy + rotated;

  var out: VertexOut;
  out.clipPos = uView.viewProj * vec4<f32>(worldPos, 0.0, 1.0);
  out.localPos = local;
  out.radii = inst.centerAndRadii.zw;
  out.anglesAndStrokeWorld = vec3<f32>(inst.anglesAndWidth.y, inst.anglesAndWidth.z, strokeWorld);
  out.dash = inst.flagsAndDash.yz;
  out.color = inst.color;
  return out;
}

fn normAngle(a: f32) -> f32 {
  let twoPi = 6.28318530718;
  let r = a - floor(a / twoPi) * twoPi;
  return r;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let rx = max(in.radii.x, 1e-6);
  let ry = max(in.radii.y, 1e-6);
  // First-order exact implicit gradient distance to ellipse (p.x/rx)^2 + (p.y/ry)^2 = 1
  let nx = in.localPos.x / rx;
  let ny = in.localPos.y / ry;
  let implicitVal = sqrt(nx * nx + ny * ny) - 1.0;
  let grad = vec2<f32>(in.localPos.x / (rx * rx), in.localPos.y / (ry * ry));
  let gradLen = max(length(grad), 1e-6);
  var dist = abs(implicitVal) / gradLen;

  let startA = in.anglesAndStrokeWorld.x;
  let endA = in.anglesAndStrokeWorld.y;
  let fullCircle = abs(endA - startA) >= 6.28317;
  let theta = atan2(ny, nx);

  if (!fullCircle) {
    let s = normAngle(startA);
    let e = normAngle(endA);
    let t = normAngle(theta);
    let inside = select(t >= s || t <= e, t >= s && t <= e, s <= e);
    if (!inside) {
      let ps = vec2<f32>(rx * cos(startA), ry * sin(startA));
      let pe = vec2<f32>(rx * cos(endA), ry * sin(endA));
      dist = min(distance(in.localPos, ps), distance(in.localPos, pe));
    }
  }

  let halfW = in.anglesAndStrokeWorld.z * 0.5;
  let aa = max(fwidth(dist), uView.worldUnitsPerPixel * 0.75);
  let alpha = clamp(0.5 - (dist - halfW) / aa, 0.0, 1.0);
  if (alpha <= 0.002) {
    discard;
  }

  if (in.dash.x > 0.0 && in.dash.y > 0.0) {
    let arcLen = normAngle(theta - startA) * 0.5 * (rx + ry);
    let period = in.dash.x + in.dash.y;
    if (fract(arcLen / period) * period > in.dash.x) {
      discard;
    }
  }

  return vec4<f32>(in.color.rgb, in.color.a * alpha);
}
`;

export const ARC_2D_GLSL_VERT = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform mat4 u_viewProj;
uniform float u_worldUnitsPerPixel;

layout(location = 0) in vec4 a_centerAndRadii;
layout(location = 1) in vec4 a_anglesAndWidth;
layout(location = 2) in vec3 a_flagsAndDash;
layout(location = 3) in uint a_pickId;
layout(location = 4) in vec4 a_color;

out vec2 v_localPos;
out vec2 v_radii;
out vec3 v_anglesAndStrokeWorld;
out vec2 v_dash;
out vec4 v_color;
flat out uint v_pickId;

void main() {
  vec2 quad[6] = vec2[6](
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2( 1.0,  1.0),
    vec2(-1.0, -1.0),
    vec2( 1.0,  1.0),
    vec2(-1.0,  1.0)
  );
  vec2 q = quad[gl_VertexID];
  float strokeWorld = a_flagsAndDash.x > 0.5
    ? max(a_anglesAndWidth.w, u_worldUnitsPerPixel)
    : max(a_anglesAndWidth.w, 1.0) * u_worldUnitsPerPixel;
  float pad = strokeWorld + 2.0 * u_worldUnitsPerPixel;
  vec2 local = q * (a_centerAndRadii.zw + vec2(pad));

  float c = cos(a_anglesAndWidth.x);
  float s = sin(a_anglesAndWidth.x);
  vec2 rotated = vec2(local.x * c - local.y * s, local.x * s + local.y * c);
  vec2 worldPos = a_centerAndRadii.xy + rotated;

  gl_Position = u_viewProj * vec4(worldPos, 0.0, 1.0);
  v_localPos = local;
  v_radii = a_centerAndRadii.zw;
  v_anglesAndStrokeWorld = vec3(a_anglesAndWidth.y, a_anglesAndWidth.z, strokeWorld);
  v_dash = a_flagsAndDash.yz;
  v_color = a_color;
  v_pickId = a_pickId;
}
`;

export const ARC_2D_GLSL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform float u_worldUnitsPerPixel;

in vec2 v_localPos;
in vec2 v_radii;
in vec3 v_anglesAndStrokeWorld;
in vec2 v_dash;
in vec4 v_color;
flat in uint v_pickId;

layout(location = 0) out vec4 fragColor;

float normAngle(float a) {
  float twoPi = 6.28318530718;
  return a - floor(a / twoPi) * twoPi;
}

void main() {
  float rx = max(v_radii.x, 1e-6);
  float ry = max(v_radii.y, 1e-6);
  float nx = v_localPos.x / rx;
  float ny = v_localPos.y / ry;
  float implicitVal = sqrt(nx * nx + ny * ny) - 1.0;
  vec2 grad = vec2(v_localPos.x / (rx * rx), v_localPos.y / (ry * ry));
  float dist = abs(implicitVal) / max(length(grad), 1e-6);

  float startA = v_anglesAndStrokeWorld.x;
  float endA = v_anglesAndStrokeWorld.y;
  bool fullCircle = abs(endA - startA) >= 6.28317;
  float theta = atan(ny, nx);

  if (!fullCircle) {
    float s = normAngle(startA);
    float e = normAngle(endA);
    float t = normAngle(theta);
    bool inside = (s <= e) ? (t >= s && t <= e) : (t >= s || t <= e);
    if (!inside) {
      vec2 ps = vec2(rx * cos(startA), ry * sin(startA));
      vec2 pe = vec2(rx * cos(endA), ry * sin(endA));
      dist = min(distance(v_localPos, ps), distance(v_localPos, pe));
    }
  }

  float halfW = v_anglesAndStrokeWorld.z * 0.5;
  float aa = max(fwidth(dist), u_worldUnitsPerPixel * 0.75);
  float alpha = clamp(0.5 - (dist - halfW) / aa, 0.0, 1.0);
  if (alpha <= 0.002) discard;

  if (v_dash.x > 0.0 && v_dash.y > 0.0) {
    float arcLen = normAngle(theta - startA) * 0.5 * (rx + ry);
    float period = v_dash.x + v_dash.y;
    if (fract(arcLen / period) * period > v_dash.x) discard;
  }

  fragColor = vec4(v_color.rgb, v_color.a * alpha);
}
`;
