import type { Batch2D, HatchParams2D, HatchPatternKind, Vec4Tuple } from '../types.js';

export const HATCH_PATTERN_ID: Record<HatchPatternKind, number> = {
  solid: 0,
  diagonal_45: 1,
  cross_45: 2,
  concrete: 3,
  masonry: 4,
  insulation: 5,
  earth: 6,
  steel: 7,
  timber: 8,
  partition: 9,
};

/**
 * Sorts 2D batches strictly by CAD `draw_order` (preserving original array stability on ties)
 * so that Wipeout / mask batches (`is_wipeout: true`) cleanly mask all earlier entities
 * while entities with higher `draw_order` draw crisply on top of the wipeout!
 */
export function sortBatchesByDrawOrder(batches: readonly Batch2D[]): Batch2D[] {
  return batches
    .map((batch, index) => ({ batch, index, order: batch.draw_order ?? index }))
    .sort((a, b) => (a.order !== b.order ? a.order - b.order : a.index - b.index))
    .map((item) => item.batch);
}

/**
 * Evaluates procedural architectural hatch coverage `[0..1]` at world coordinate `(wx, wy)`,
 * matching the WGSL/GLSL procedural hatch fragment shaders.
 */
export function evaluateProceduralHatch2D(
  wx: number,
  wy: number,
  params: HatchParams2D,
  worldUnitsPerPixel: number
): number {
  if (params.pattern === 'solid') return 1.0;

  const baseAngle =
    params.angle_rad +
    (params.pattern === 'diagonal_45' ||
    params.pattern === 'cross_45' ||
    params.pattern === 'masonry' ||
    params.pattern === 'steel'
      ? Math.PI * 0.25
      : 0);
  const c = Math.cos(-baseAngle);
  const s = Math.sin(-baseAngle);
  const u = wx * c - wy * s;
  const v = wx * s + wy * c;

  const spacing = Math.max(params.spacing, worldUnitsPerPixel * 3);
  const halfLine = Math.max(params.line_width, worldUnitsPerPixel) * 0.5;

  const lineCoverage = (coord: number, pitch: number): number => {
    const wrapped = Math.abs((((coord % pitch) + pitch) % pitch) - pitch * 0.5);
    const distFromEdge = pitch * 0.5 - wrapped;
    return distFromEdge <= halfLine ? 1.0 : 0.0;
  };

  switch (params.pattern) {
    case 'diagonal_45':
    case 'partition':
      return lineCoverage(v, spacing);
    case 'cross_45':
      return Math.max(lineCoverage(v, spacing), lineCoverage(u, spacing));
    case 'masonry':
      // Double-line ANSI32 brick/masonry pair
      return Math.max(lineCoverage(v, spacing), lineCoverage(v - spacing * 0.22, spacing));
    case 'steel':
      return Math.max(lineCoverage(v, spacing), lineCoverage(v - spacing * 0.18, spacing * 2));
    case 'concrete': {
      // Diagonal line + deterministic pseudo-random aggregate stipple
      const diag = lineCoverage(v, spacing * 1.4);
      const cellX = Math.floor(wx / (spacing * 0.5));
      const cellY = Math.floor(wy / (spacing * 0.5));
      const hash = Math.abs(Math.sin(cellX * 127.1 + cellY * 311.7) * 43758.5453) % 1;
      return Math.max(diag, hash > 0.82 ? 0.85 : 0.0);
    }
    case 'insulation': {
      const wave = Math.sin((u / spacing) * Math.PI * 2) * spacing * 0.35;
      return Math.abs(((v % spacing) + spacing) % spacing - spacing * 0.5 - wave) <= halfLine
        ? 1.0
        : 0.0;
    }
    case 'earth': {
      const block = (Math.floor(u / spacing) + Math.floor(v / spacing)) & 1;
      return block === 0 ? lineCoverage(v, spacing * 0.33) : lineCoverage(u, spacing * 0.33);
    }
    case 'timber': {
      const grain = v + Math.sin(u / (spacing * 2.5)) * spacing * 0.25;
      return lineCoverage(grain, spacing * 0.7);
    }
  }
}

/**
 * Packs a `Batch2D`'s filled / hatched / wipeout triangle vertices into a GPU vertex buffer:
 * 7 floats (28 bytes) per vertex: `[x, y, r, g, b, a, pickIdBits]`.
 */
export function packFillTriangles2D(
  batch: Batch2D,
  sheetBackgroundRgba: Vec4Tuple = [1, 1, 1, 1]
): Float32Array {
  const triCount = Math.floor(batch.triangles_xy.length / 6);
  const vertCount = triCount * 3;
  const buf = new ArrayBuffer(vertCount * 28);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  const perVertColors = batch.triangle_colors.length >= vertCount * 4;
  const segCount = Math.floor(batch.lines_xy.length / 4);
  const pickArr = batch.triangle_pick_ids ?? batch.pick_ids;
  const pickOffset = batch.triangle_pick_ids ? 0 : segCount;

  for (let t = 0; t < triCount; t++) {
    const pickId = batch.is_wipeout ? 0 : (pickArr[pickOffset + t] ?? 0);
    for (let k = 0; k < 3; k++) {
      const vIdx = t * 3 + k;
      const base = vIdx * 7;
      f32[base] = batch.triangles_xy[t * 6 + k * 2] ?? 0;
      f32[base + 1] = batch.triangles_xy[t * 6 + k * 2 + 1] ?? 0;

      if (batch.is_wipeout) {
        f32[base + 2] = sheetBackgroundRgba[0];
        f32[base + 3] = sheetBackgroundRgba[1];
        f32[base + 4] = sheetBackgroundRgba[2];
        f32[base + 5] = 1.0;
      } else if (batch.hatch) {
        f32[base + 2] = batch.hatch.color_rgba[0];
        f32[base + 3] = batch.hatch.color_rgba[1];
        f32[base + 4] = batch.hatch.color_rgba[2];
        f32[base + 5] = batch.hatch.color_rgba[3];
      } else {
        const co = (perVertColors ? vIdx : t) * 4;
        f32[base + 2] = batch.triangle_colors[co] ?? 0.8;
        f32[base + 3] = batch.triangle_colors[co + 1] ?? 0.8;
        f32[base + 4] = batch.triangle_colors[co + 2] ?? 0.8;
        f32[base + 5] = batch.triangle_colors[co + 3] ?? 1.0;
      }

      u32[base + 6] = pickId;
    }
  }
  return f32;
}

export const HATCH_2D_WGSL = /* wgsl */ `
struct HatchUniforms2D {
  viewProj: mat4x4<f32>,
  hatchParams: vec4<f32>, // patternId, angleRad, spacing, lineWidth
  bgColor: vec4<f32>,     // background RGBA (alpha > 0 draws background behind hatch lines)
  worldUnitsPerPixel: f32,
  isWipeout: f32,
  _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> uHatch: HatchUniforms2D;

struct VertexIn {
  @location(0) pos: vec2<f32>,
  @location(1) color: vec4<f32>,
  @location(2) pickBits: f32,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec2<f32>,
  @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = uHatch.viewProj * vec4<f32>(in.pos, 0.0, 1.0);
  out.worldPos = in.pos;
  out.color = in.color;
  return out;
}

fn hatchLine(coord: f32, pitch: f32, halfLine: f32, aa: f32) -> f32 {
  let wrapped = abs((coord - floor(coord / pitch) * pitch) - pitch * 0.5);
  let distFromEdge = pitch * 0.5 - wrapped;
  return 1.0 - smoothstep(halfLine - aa, halfLine + aa, distFromEdge);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  if (uHatch.isWipeout > 0.5) {
    return vec4<f32>(in.color.rgb, 1.0);
  }
  let pat = i32(round(uHatch.hatchParams.x));
  if (pat == 0) {
    return in.color;
  }

  let angle = uHatch.hatchParams.y;
  let c = cos(-angle);
  let s = sin(-angle);
  let u = in.worldPos.x * c - in.worldPos.y * s;
  let v = in.worldPos.x * s + in.worldPos.y * c;

  let spacing = max(uHatch.hatchParams.z, uHatch.worldUnitsPerPixel * 3.0);
  let halfLine = max(uHatch.hatchParams.w, uHatch.worldUnitsPerPixel) * 0.5;
  let aa = uHatch.worldUnitsPerPixel * 0.6;

  var cov = 0.0;
  if (pat == 1 || pat == 9) {
    cov = hatchLine(v, spacing, halfLine, aa);
  } else if (pat == 2) {
    cov = max(hatchLine(v, spacing, halfLine, aa), hatchLine(u, spacing, halfLine, aa));
  } else if (pat == 4) {
    cov = max(hatchLine(v, spacing, halfLine, aa), hatchLine(v - spacing * 0.22, spacing, halfLine, aa));
  } else if (pat == 3) {
    let cell = floor(in.worldPos / (spacing * 0.5));
    let h = fract(sin(dot(cell, vec2<f32>(127.1, 311.7))) * 43758.5453);
    cov = max(hatchLine(v, spacing * 1.4, halfLine, aa), select(0.0, 0.85, h > 0.82));
  } else {
    cov = hatchLine(v, spacing, halfLine, aa);
  }

  let outCol = mix(uHatch.bgColor, in.color, cov);
  if (outCol.a <= 0.002) {
    discard;
  }
  return outCol;
}
`;

export const HATCH_2D_GLSL_VERT = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform mat4 u_viewProj;

layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec4 a_color;
layout(location = 2) in uint a_pickId;

out vec2 v_worldPos;
out vec4 v_color;
flat out uint v_pickId;

void main() {
  gl_Position = u_viewProj * vec4(a_pos, 0.0, 1.0);
  v_worldPos = a_pos;
  v_color = a_color;
  v_pickId = a_pickId;
}
`;

export const HATCH_2D_GLSL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform vec4 u_hatchParams;
uniform vec4 u_bgColor;
uniform float u_worldUnitsPerPixel;
uniform float u_isWipeout;

in vec2 v_worldPos;
in vec4 v_color;
flat in uint v_pickId;

layout(location = 0) out vec4 fragColor;

float hatchLine(float coord, float pitch, float halfLine, float aa) {
  float wrapped = abs((coord - floor(coord / pitch) * pitch) - pitch * 0.5);
  float distFromEdge = pitch * 0.5 - wrapped;
  return 1.0 - smoothstep(halfLine - aa, halfLine + aa, distFromEdge);
}

void main() {
  if (u_isWipeout > 0.5) {
    fragColor = vec4(v_color.rgb, 1.0);
    return;
  }
  int pat = int( floor(u_hatchParams.x + 0.5) );
  if (pat == 0) {
    fragColor = v_color;
    return;
  }

  float c = cos(-u_hatchParams.y);
  float s = sin(-u_hatchParams.y);
  float u = v_worldPos.x * c - v_worldPos.y * s;
  float v = v_worldPos.x * s + v_worldPos.y * c;

  float spacing = max(u_hatchParams.z, u_worldUnitsPerPixel * 3.0);
  float halfLine = max(u_hatchParams.w, u_worldUnitsPerPixel) * 0.5;
  float aa = u_worldUnitsPerPixel * 0.6;

  float cov = 0.0;
  if (pat == 1 || pat == 9) {
    cov = hatchLine(v, spacing, halfLine, aa);
  } else if (pat == 2) {
    cov = max(hatchLine(v, spacing, halfLine, aa), hatchLine(u, spacing, halfLine, aa));
  } else if (pat == 4) {
    cov = max(hatchLine(v, spacing, halfLine, aa), hatchLine(v - spacing * 0.22, spacing, halfLine, aa));
  } else if (pat == 3) {
    vec2 cell = floor(v_worldPos / (spacing * 0.5));
    float h = fract(sin(dot(cell, vec2(127.1, 311.7))) * 43758.5453);
    cov = max(hatchLine(v, spacing * 1.4, halfLine, aa), h > 0.82 ? 0.85 : 0.0);
  } else {
    cov = hatchLine(v, spacing, halfLine, aa);
  }

  vec4 outCol = mix(u_bgColor, v_color, cov);
  if (outCol.a <= 0.002) discard;
  fragColor = outCol;
}
`;
