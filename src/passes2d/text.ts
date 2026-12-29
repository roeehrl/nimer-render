import type { Batch2D, GlyphInstance2D } from '../types.js';

export const GLYPH_INSTANCE_STRIDE_FLOATS = 14;
export const GLYPH_INSTANCE_STRIDE_BYTES = 56;

/**
 * Packs SDF / outline glyph instances into a 14-float (56-byte) GPU instance buffer:
 * `[ox, oy, w, h, u0, v0, u1, v1, r, g, b, a, rotationRad, pickIdBits]`.
 *
 * Glyphs arrive pre-shaped in visual reading order (including Hebrew BiDi & legacy visual-order SHX
 * handled by `nimer-cad-text`). Coordinates are placed directly in 2D world space and NEVER mirrored.
 */
export function packGlyphInstances2D(glyphs: readonly GlyphInstance2D[]): Float32Array {
  const buf = new ArrayBuffer(glyphs.length * GLYPH_INSTANCE_STRIDE_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  for (let i = 0; i < glyphs.length; i++) {
    const g = glyphs[i]!;
    const base = i * GLYPH_INSTANCE_STRIDE_FLOATS;
    f32[base] = g.origin[0];
    f32[base + 1] = g.origin[1];
    f32[base + 2] = g.size[0];
    f32[base + 3] = g.size[1];
    f32[base + 4] = g.uv_rect[0];
    f32[base + 5] = g.uv_rect[1];
    f32[base + 6] = g.uv_rect[2];
    f32[base + 7] = g.uv_rect[3];
    f32[base + 8] = g.color_rgba[0];
    f32[base + 9] = g.color_rgba[1];
    f32[base + 10] = g.color_rgba[2];
    f32[base + 11] = g.color_rgba[3];
    f32[base + 12] = g.rotation_rad;
    u32[base + 13] = g.pick_id;
  }

  return f32;
}

/**
 * Expands SHX vector stroke outlines (`glyph.stroke_outline`, interleaved `[x0, y0, x1, y1, ...]`
 * in normalized `[0..1]` glyph space) into world-space line segments for crisp stroke-font rendering.
 */
export function expandShxStrokeGlyphsToBatch(
  glyphs: readonly GlyphInstance2D[],
  layerId = 'TEXT',
  strokeWidthPx = 1.25
): Batch2D {
  const lines: number[] = [];
  const colors: number[] = [];
  const widths: number[] = [];
  const dashes: number[] = [];
  const picks: number[] = [];

  for (const g of glyphs) {
    if (!g.stroke_outline || g.stroke_outline.length < 4) continue;
    const c = Math.cos(g.rotation_rad);
    const s = Math.sin(g.rotation_rad);
    const segCount = Math.floor(g.stroke_outline.length / 4);

    for (let i = 0; i < segCount; i++) {
      const o = i * 4;
      const lx0 = g.stroke_outline[o]! * g.size[0];
      const ly0 = g.stroke_outline[o + 1]! * g.size[1];
      const lx1 = g.stroke_outline[o + 2]! * g.size[0];
      const ly1 = g.stroke_outline[o + 3]! * g.size[1];

      const wx0 = g.origin[0] + lx0 * c - ly0 * s;
      const wy0 = g.origin[1] + lx0 * s + ly0 * c;
      const wx1 = g.origin[0] + lx1 * c - ly1 * s;
      const wy1 = g.origin[1] + lx1 * s + ly1 * c;

      lines.push(wx0, wy0, wx1, wy1);
      colors.push(g.color_rgba[0], g.color_rgba[1], g.color_rgba[2], g.color_rgba[3]);
      widths.push(strokeWidthPx);
      dashes.push(0, 0, 0, 0);
      picks.push(g.pick_id);
    }
  }

  return {
    layer_id: layerId,
    style: 'shx_stroke_text',
    lines_xy: new Float32Array(lines),
    line_colors: new Float32Array(colors),
    line_widths: new Float32Array(widths),
    dash_params: new Float32Array(dashes),
    arcs: [],
    triangles_xy: new Float32Array(0),
    triangle_colors: new Float32Array(0),
    glyphs: [],
    pick_ids: new Uint32Array(picks),
  };
}

export const GLYPH_2D_WGSL = /* wgsl */ `
struct ViewUniforms2D {
  viewProj: mat4x4<f32>,
  viewportSize: vec2<f32>,
  worldUnitsPerPixel: f32,
  sdfEdge: f32,
};

@group(0) @binding(0) var<uniform> uView: ViewUniforms2D;
@group(0) @binding(1) var glyphSampler: sampler;
@group(0) @binding(2) var glyphAtlas: texture_2d<f32>;

struct GlyphInstance {
  @location(0) originAndSize: vec4<f32>,
  @location(1) uvRect: vec4<f32>,
  @location(2) color: vec4<f32>,
  @location(3) rotAndPick: vec2<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: GlyphInstance) -> VertexOut {
  var quad = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 1.0)
  );
  let q = quad[vid];
  let local = q * inst.originAndSize.zw;
  let c = cos(inst.rotAndPick.x);
  let s = sin(inst.rotAndPick.x);
  let worldPos = inst.originAndSize.xy + vec2<f32>(local.x * c - local.y * s, local.x * s + local.y * c);

  var out: VertexOut;
  out.clipPos = uView.viewProj * vec4<f32>(worldPos, 0.0, 1.0);
  out.uv = mix(inst.uvRect.xy, inst.uvRect.zw, vec2<f32>(q.x, 1.0 - q.y));
  out.color = inst.color;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let dist = textureSample(glyphAtlas, glyphSampler, in.uv).r;
  let w = max(fwidth(dist), 0.02);
  let alpha = smoothstep(0.5 - w, 0.5 + w, dist);
  if (alpha <= 0.01) {
    discard;
  }
  return vec4<f32>(in.color.rgb, in.color.a * alpha);
}
`;

export const GLYPH_2D_GLSL_VERT = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform mat4 u_viewProj;

layout(location = 0) in vec4 a_originAndSize;
layout(location = 1) in vec4 a_uvRect;
layout(location = 2) in vec4 a_color;
layout(location = 3) in float a_rotation;
layout(location = 4) in uint a_pickId;

out vec2 v_uv;
out vec4 v_color;
flat out uint v_pickId;

void main() {
  vec2 quad[6] = vec2[6](
    vec2(0.0, 0.0),
    vec2(1.0, 0.0),
    vec2(1.0, 1.0),
    vec2(0.0, 0.0),
    vec2(1.0, 1.0),
    vec2(0.0, 1.0)
  );
  vec2 q = quad[gl_VertexID];
  vec2 local = q * a_originAndSize.zw;
  float c = cos(a_rotation);
  float s = sin(a_rotation);
  vec2 worldPos = a_originAndSize.xy + vec2(local.x * c - local.y * s, local.x * s + local.y * c);

  gl_Position = u_viewProj * vec4(worldPos, 0.0, 1.0);
  v_uv = mix(a_uvRect.xy, a_uvRect.zw, vec2(q.x, 1.0 - q.y));
  v_color = a_color;
  v_pickId = a_pickId;
}
`;

export const GLYPH_2D_GLSL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform sampler2D u_glyphAtlas;

in vec2 v_uv;
in vec4 v_color;
flat in uint v_pickId;

layout(location = 0) out vec4 fragColor;

void main() {
  float dist = texture(u_glyphAtlas, v_uv).r;
  float w = max(fwidth(dist), 0.02);
  float alpha = smoothstep(0.5 - w, 0.5 + w, dist);
  if (alpha <= 0.01) discard;
  fragColor = vec4(v_color.rgb, v_color.a * alpha);
}
`;
