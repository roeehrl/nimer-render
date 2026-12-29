import type {
  Batch3D,
  DeviceClass,
  RenderStyle3D,
  SavedStylePreset,
  SketchyStyleConfig,
  Vec2Tuple,
  Vec3Tuple,
  Vec4Tuple,
  WatermarkConfig,
} from '../types.js';
import { clamp, projectWorldToScreen, Vec3 } from '../math/linalg.js';

export const MATERIAL_COLORS_3D: Record<string, Vec4Tuple> = {
  mat_wall_structural: [0.84, 0.80, 0.72, 1.0],
  mat_wall_partition: [0.90, 0.86, 0.79, 1.0],
  mat_concrete_mamad: [0.76, 0.81, 0.86, 1.0],
  mat_slab: [0.83, 0.85, 0.88, 1.0],
  mat_balcony_tile: [0.82, 0.78, 0.72, 1.0],
  mat_stair: [0.79, 0.80, 0.82, 1.0],
  mat_roof: [0.75, 0.76, 0.78, 1.0],
  mat_door_wood: [0.64, 0.45, 0.29, 1.0],
  mat_window_frame: [0.24, 0.27, 0.32, 1.0],
  mat_railing: [0.30, 0.34, 0.39, 1.0],
  mat_glass: [0.62, 0.81, 0.94, 0.36],
  mat_stone: [0.86, 0.82, 0.74, 1.0],
  mat_furn_wood: [0.69, 0.52, 0.35, 1.0],
  mat_furn_fabric: [0.46, 0.54, 0.63, 1.0],
  mat_furn_bed: [0.94, 0.95, 0.96, 1.0],
  mat_furn_pillow: [0.82, 0.87, 0.91, 1.0],
  mat_furn_rug: [0.79, 0.75, 0.68, 1.0],
  mat_tv_screen: [0.11, 0.14, 0.18, 1.0],
  mat_kitchen_cabinet: [0.88, 0.86, 0.82, 1.0],
  mat_kitchen_counter: [0.72, 0.73, 0.75, 1.0],
  mat_appliance_steel: [0.74, 0.77, 0.80, 1.0],
  mat_sanitary_porcelain: [0.96, 0.97, 0.98, 1.0],
  mat_default: [0.88, 0.87, 0.84, 1.0],
};

/**
 * Resolves a semantic `material_id` from `nimer-geom` / GLB into an RGBA architectural color.
 * Preserves an explicit `material_color` when provided on the batch.
 */
export function resolveMaterialColor3D(materialId?: string, explicit?: Vec4Tuple): Vec4Tuple {
  if (explicit && explicit.length === 4) return explicit;
  const key = (materialId ?? '').trim().toLowerCase();
  const hit = MATERIAL_COLORS_3D[key];
  if (hit) return [...hit];
  if (key.includes('glass') || key.includes('glaz')) return [0.62, 0.81, 0.94, 0.36];
  if (key.includes('mamad') || key.includes('shelter')) return [0.76, 0.81, 0.86, 1.0];
  if (key.includes('concrete') || key.includes('slab') || key.includes('stair')) return [0.82, 0.83, 0.85, 1.0];
  if (key.includes('wood') || key.includes('door') || key.includes('timber')) return [0.66, 0.48, 0.31, 1.0];
  if (key.includes('stone') || key.includes('tile')) return [0.85, 0.80, 0.72, 1.0];
  if (key.includes('steel') || key.includes('metal') || key.includes('rail')) return [0.58, 0.62, 0.67, 1.0];
  if (key.includes('porcelain') || key.includes('sanit')) return [0.96, 0.97, 0.98, 1.0];
  if (key.includes('screen') || key.includes('tv')) return [0.11, 0.14, 0.18, 1.0];
  return [0.89, 0.87, 0.84, 1.0];
}

export const DEFAULT_SKETCHY_CONFIG: SketchyStyleConfig = {
  profileWidthPx: 2.2,
  creaseWidthPx: 1.15,
  extensionPx: 5.5,
  depthCueStrength: 0.55,
  jitterAmplitudePx: 0.65,
  paperColor: [0.976, 0.969, 0.945, 1.0],
  inkColor: [0.125, 0.133, 0.153, 1.0],
};

export const BUILTIN_STYLE_PRESETS: Record<RenderStyle3D, SavedStylePreset> = {
  shaded: {
    id: 'builtin.shaded',
    name: { he: 'מוצלל', en: 'Shaded' },
    baseStyle: 'shaded',
    backgroundColor: [0.949, 0.957, 0.969, 1.0],
    ambientOcclusion: true,
    showEdges: true,
  },
  white: {
    id: 'builtin.white',
    name: { he: 'מודל לבן', en: 'White Model' },
    baseStyle: 'white',
    backgroundColor: [0.98, 0.98, 0.976, 1.0],
    ambientOcclusion: true,
    showEdges: true,
  },
  hidden_line: {
    id: 'builtin.hidden_line',
    name: { he: 'קו נסתר', en: 'Hidden Line' },
    baseStyle: 'hidden_line',
    backgroundColor: [1.0, 1.0, 1.0, 1.0],
    ambientOcclusion: false,
    showEdges: true,
  },
  xray: {
    id: 'builtin.xray',
    name: { he: 'רנטגן', en: 'X-Ray' },
    baseStyle: 'xray',
    backgroundColor: [0.094, 0.118, 0.157, 1.0],
    ambientOcclusion: false,
    showEdges: true,
    xrayOpacity: 0.28,
  },
  sketchy: {
    id: 'builtin.sketchy',
    name: { he: 'סקיצה אדריכלית', en: 'Architectural Sketch' },
    baseStyle: 'sketchy',
    backgroundColor: DEFAULT_SKETCHY_CONFIG.paperColor,
    ambientOcclusion: true,
    showEdges: true,
    sketchy: DEFAULT_SKETCHY_CONFIG,
  },
};

/**
 * Resolves effective style parameters for a device class.
 * Soft ambient light is off by default on phones.
 */
export function resolveEffectiveStyle(
  preset: SavedStylePreset,
  deviceClass: DeviceClass,
  explicitAmbientOverride?: boolean
): {
  preset: SavedStylePreset;
  softAmbientEnabled: boolean;
  albedoOverride: Vec4Tuple | null;
  alphaMultiplier: number;
} {
  const softAmbientEnabled =
    explicitAmbientOverride !== undefined
      ? explicitAmbientOverride
      : deviceClass === 'mobile'
      ? false
      : preset.ambientOcclusion;

  let albedoOverride: Vec4Tuple | null = null;
  let alphaMultiplier = 1.0;

  switch (preset.baseStyle) {
    case 'white':
      albedoOverride = [0.955, 0.948, 0.932, 1.0]; // architectural clay
      break;
    case 'hidden_line':
      albedoOverride = [1.0, 1.0, 1.0, 1.0]; // pure opaque white occluder
      break;
    case 'xray':
      alphaMultiplier = preset.xrayOpacity ?? 0.28;
      break;
    case 'sketchy':
      albedoOverride = preset.sketchy?.paperColor ?? DEFAULT_SKETCHY_CONFIG.paperColor;
      break;
    case 'shaded':
      albedoOverride = null;
      break;
  }

  return { preset, softAmbientEnabled, albedoOverride, alphaMultiplier };
}

/**
 * Store for user-saved 3D visual styles & studio watermarks.
 * Hosts may optionally supply `blockedWatermarkTerms` to reject prohibited brand strings.
 */
export class StylePresetStore {
  private readonly presets = new Map<string, SavedStylePreset>();
  private readonly blockedWatermarkTerms: RegExp[];

  constructor(options?: { blockedWatermarkTerms?: readonly (string | RegExp)[] }) {
    this.blockedWatermarkTerms = (options?.blockedWatermarkTerms ?? []).map((term) =>
      term instanceof RegExp
        ? term
        : new RegExp(term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'i')
    );
    for (const preset of Object.values(BUILTIN_STYLE_PRESETS)) {
      this.presets.set(preset.id, preset);
    }
  }

  private assertWatermarkAllowed(text: string): void {
    if (!text) return;
    if (this.blockedWatermarkTerms.some((rx) => rx.test(text))) {
      throw new Error('Prohibited third-party watermark text.');
    }
  }

  savePreset(preset: SavedStylePreset): void {
    const wmText = preset.watermark?.text ?? preset.sketchy?.watermark?.text ?? '';
    this.assertWatermarkAllowed(wmText);
    this.presets.set(preset.id, {
      ...preset,
      name: { ...preset.name },
      backgroundColor: [...preset.backgroundColor],
    });
  }

  getPreset(id: string): SavedStylePreset | undefined {
    return this.presets.get(id);
  }

  deletePreset(id: string): boolean {
    if (id.startsWith('builtin.')) return false;
    return this.presets.delete(id);
  }

  listPresets(): SavedStylePreset[] {
    return Array.from(this.presets.values());
  }

  setStudioWatermark(presetId: string, watermark: WatermarkConfig | undefined): void {
    const existing = this.presets.get(presetId);
    if (!existing) throw new Error(`Unknown style preset: ${presetId}`);
    if (watermark) {
      this.assertWatermarkAllowed(watermark.text);
    }
    this.presets.set(presetId, { ...existing, watermark });
  }
}

export interface SketchyProjectedStroke {
  startScreen: Vec2Tuple;
  endScreen: Vec2Tuple;
  widthPx: number;
  opacity: number;
  isSilhouette: boolean;
}

/**
 * Extracts true 3D silhouette/profile edges (adjacent faces where one faces toward camera
 * and one faces away, or open boundary edges) and sharp crease edges (`dot(n0, n1) < cosThreshold`),
 * then projects them to screen space with architectural corner line extensions (`extensionPx`),
 * depth cueing (`depthCueStrength`), and deterministic object-space jitter (never swimming!).
 */
export function extractSketchyAndSilhouetteStrokes3D(
  batch: Batch3D,
  eyePosition: Vec3Tuple,
  viewProj: Float32Array,
  viewportWidth: number,
  viewportHeight: number,
  config: SketchyStyleConfig = DEFAULT_SKETCHY_CONFIG,
  creaseAngleDeg = 28
): SketchyProjectedStroke[] {
  const pos = batch.positions_f32;
  const idx = batch.indices_u32;
  const triCount = Math.floor(idx.length / 3);
  const cosCrease = Math.cos((creaseAngleDeg * Math.PI) / 180);

  interface EdgeAdj {
    v0: number;
    v1: number;
    n0: Vec3Tuple;
    front0: boolean;
    count: number;
    n1?: Vec3Tuple;
    front1?: boolean;
  }

  const edgeMap = new Map<string, EdgeAdj>();

  for (let t = 0; t < triCount; t++) {
    const i0 = idx[t * 3]!;
    const i1 = idx[t * 3 + 1]!;
    const i2 = idx[t * 3 + 2]!;

    const p0: Vec3Tuple = [pos[i0 * 3]!, pos[i0 * 3 + 1]!, pos[i0 * 3 + 2]!];
    const p1: Vec3Tuple = [pos[i1 * 3]!, pos[i1 * 3 + 1]!, pos[i1 * 3 + 2]!];
    const p2: Vec3Tuple = [pos[i2 * 3]!, pos[i2 * 3 + 1]!, pos[i2 * 3 + 2]!];

    const n = Vec3.normalize(Vec3.cross(Vec3.sub(p1, p0), Vec3.sub(p2, p0)));
    const centroid: Vec3Tuple = [
      (p0[0] + p1[0] + p2[0]) / 3,
      (p0[1] + p1[1] + p2[1]) / 3,
      (p0[2] + p1[2] + p2[2]) / 3,
    ];
    const toEye = Vec3.sub(eyePosition, centroid);
    const front = Vec3.dot(n, toEye) >= 0;

    const pairs: [number, number][] = [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ];
    for (const [a, b] of pairs) {
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = `${lo}_${hi}`;
      const existing = edgeMap.get(key);
      if (!existing) {
        edgeMap.set(key, { v0: lo, v1: hi, n0: n, front0: front, count: 1 });
      } else if (existing.count === 1) {
        existing.count = 2;
        existing.n1 = n;
        existing.front1 = front;
      } else {
        existing.count++;
      }
    }
  }

  const strokes: SketchyProjectedStroke[] = [];
  for (const e of edgeMap.values()) {
    const isBoundary = e.count === 1;
    const isSilhouette = isBoundary || (e.front1 !== undefined && e.front0 !== e.front1);
    const isCrease = !isSilhouette && e.n1 !== undefined && Vec3.dot(e.n0, e.n1) < cosCrease;
    if (!isSilhouette && !isCrease) continue;

    const p0: Vec3Tuple = [pos[e.v0 * 3]!, pos[e.v0 * 3 + 1]!, pos[e.v0 * 3 + 2]!];
    const p1: Vec3Tuple = [pos[e.v1 * 3]!, pos[e.v1 * 3 + 1]!, pos[e.v1 * 3 + 2]!];

    const s0 = projectWorldToScreen(p0, viewProj, viewportWidth, viewportHeight);
    const s1 = projectWorldToScreen(p1, viewProj, viewportWidth, viewportHeight);
    if (!s0.visible && !s1.visible) continue;

    const dx = s1.x - s0.x;
    const dy = s1.y - s0.y;
    const lenPx = Math.hypot(dx, dy);
    if (lenPx < 0.5) continue;

    const ux = dx / lenPx;
    const uy = dy / lenPx;

    // Depth cueing: ndcZ closer to near -> 1.0, farther -> attenuated by depthCueStrength
    const avgDepth01 = clamp(((s0.ndcZ + s1.ndcZ) * 0.5 + 1) * 0.5, 0, 1);
    const depthFactor = 1.0 - config.depthCueStrength * avgDepth01 * 0.7;

    // Deterministic object-space hash jitter (depends only on 3D vertex indices, never frame time!)
    const seed = Math.sin(e.v0 * 12.9898 + e.v1 * 78.233) * 43758.5453;
    const jitter = ((seed - Math.floor(seed)) - 0.5) * 2.0 * config.jitterAmplitudePx;
    const nx = -uy;
    const ny = ux;

    const ext = config.extensionPx * depthFactor;
    const baseWidth = isSilhouette ? config.profileWidthPx : config.creaseWidthPx;

    strokes.push({
      startScreen: [s0.x - ux * ext + nx * jitter, s0.y - uy * ext + ny * jitter],
      endScreen: [s1.x + ux * ext - nx * jitter, s1.y + uy * ext - ny * jitter],
      widthPx: Math.max(0.6, baseWidth * depthFactor),
      opacity: clamp(config.inkColor[3] * depthFactor, 0.15, 1.0),
      isSilhouette,
    });
  }

  return strokes;
}

/**
 * Extracts boundary (`count === 1`) and sharp crease (`dot(n0, n1) < cos(creaseAngleDeg)`)
 * edge index pairs for clean architectural linework when upstream batches omit `edge_indices_u32`.
 * Capped at `maxTriangles` to bound memory/time on very large imported meshes.
 */
export function extractCreaseAndBoundaryEdgeIndices3D(
  positionsF32: Float32Array,
  indicesU32: Uint32Array,
  creaseAngleDeg = 28,
  maxTriangles = 200_000
): Uint32Array {
  const triCount = Math.floor(indicesU32.length / 3);
  if (triCount <= 0 || triCount > maxTriangles) return new Uint32Array(0);
  const cosCrease = Math.cos((creaseAngleDeg * Math.PI) / 180);
  const edgeMap = new Map<
    string,
    { lo: number; hi: number; nx: number; ny: number; nz: number; count: number; crease: boolean }
  >();

  for (let t = 0; t < triCount; t++) {
    const i0 = indicesU32[t * 3]!;
    const i1 = indicesU32[t * 3 + 1]!;
    const i2 = indicesU32[t * 3 + 2]!;
    const x0 = positionsF32[i0 * 3] ?? 0;
    const y0 = positionsF32[i0 * 3 + 1] ?? 0;
    const z0 = positionsF32[i0 * 3 + 2] ?? 0;
    const ux = (positionsF32[i1 * 3] ?? 0) - x0;
    const uy = (positionsF32[i1 * 3 + 1] ?? 0) - y0;
    const uz = (positionsF32[i1 * 3 + 2] ?? 0) - z0;
    const vx = (positionsF32[i2 * 3] ?? 0) - x0;
    const vy = (positionsF32[i2 * 3 + 1] ?? 0) - y0;
    const vz = (positionsF32[i2 * 3 + 2] ?? 0) - z0;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz);
    if (len < 1e-8) continue;
    nx /= len;
    ny /= len;
    nz /= len;

    const pairs: [number, number][] = [
      [i0, i1],
      [i1, i2],
      [i2, i0],
    ];
    for (let p = 0; p < 3; p++) {
      const a = pairs[p]![0];
      const b = pairs[p]![1];
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = `${lo}_${hi}`;
      const existing = edgeMap.get(key);
      if (!existing) {
        edgeMap.set(key, { lo, hi, nx, ny, nz, count: 1, crease: false });
      } else {
        existing.count++;
        if (existing.count === 2 && existing.nx * nx + existing.ny * ny + existing.nz * nz < cosCrease) {
          existing.crease = true;
        }
      }
    }
  }

  const out: number[] = [];
  for (const e of edgeMap.values()) {
    if (e.count === 1 || e.crease) {
      out.push(e.lo, e.hi);
    }
  }
  return new Uint32Array(out);
}

export const SURFACE_3D_WGSL = /* wgsl */ `
struct SceneUniforms3D {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  sunDirAndIntensity: vec4<f32>,
  ambientAndStyle: vec4<f32>, // x=ambient, y=styleId(0=shaded,1=white,2=hidden_line,3=xray,4=sketchy), z=alphaMult, w=dimOthers
  clipPlanes: array<vec4<f32>, 6>,
  activeClipCount: u32,
  shadowsEnabled: u32,
  _pad: vec2<u32>,
};

@group(0) @binding(0) var<uniform> uScene: SceneUniforms3D;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) color: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) color: vec4<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = uScene.viewProj * vec4<f32>(in.pos, 1.0);
  out.worldPos = in.pos;
  out.worldNormal = normalize(in.normal);
  out.color = in.color;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  for (var i = 0u; i < uScene.activeClipCount; i = i + 1u) {
    let pl = uScene.clipPlanes[i];
    if (dot(pl.xyz, in.worldPos) + pl.w < 0.0) {
      discard;
    }
  }

  let styleId = i32(round(uScene.ambientAndStyle.y));
  if (styleId == 2) {
    // hidden_line opaque white depth occluder
    return vec4<f32>(1.0, 1.0, 1.0, 1.0);
  }

  let n = normalize(in.worldNormal);
  let ndotl = max(dot(n, normalize(uScene.sunDirAndIntensity.xyz)), 0.0);
  let hemi = (n.z * 0.5 + 0.5) * uScene.ambientAndStyle.x;
  let sunTerm = ndotl * min(uScene.sunDirAndIntensity.w, 1.0);
  let orientShade = 0.04 * n.x - 0.03 * n.y;
  let light = clamp(0.36 + hemi * 0.55 + sunTerm * 0.42 + orientShade, 0.22, 0.97);

  let baseRgb = select(in.color.rgb, vec3<f32>(0.955, 0.948, 0.932), styleId == 1 || styleId == 4);
  let alpha = in.color.a * uScene.ambientAndStyle.z * uScene.ambientAndStyle.w;
  return vec4<f32>(baseRgb * light, alpha);
}
`;

export const SURFACE_3D_GLSL_VERT = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform mat4 u_viewProj;

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;
layout(location = 4) in uint a_pickId;

out vec3 v_worldPos;
out vec3 v_worldNormal;
out vec4 v_color;
flat out uint v_pickId;

void main() {
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
  v_worldPos = a_pos;
  v_worldNormal = normalize(a_normal);
  v_color = a_color;
  v_pickId = a_pickId;
}
`;

export const SURFACE_3D_GLSL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform vec4 u_sunDirAndIntensity;
uniform vec4 u_ambientAndStyle;
uniform vec4 u_clipPlanes[6];
uniform int u_activeClipCount;

in vec3 v_worldPos;
in vec3 v_worldNormal;
in vec4 v_color;
flat in uint v_pickId;

layout(location = 0) out vec4 fragColor;

void main() {
  for (int i = 0; i < 6; i++) {
    if (i >= u_activeClipCount) break;
    vec4 pl = u_clipPlanes[i];
    if (dot(pl.xyz, v_worldPos) + pl.w < 0.0) discard;
  }

  int styleId = int(floor(u_ambientAndStyle.y + 0.5));
  if (styleId == 2) {
    fragColor = vec4(1.0, 1.0, 1.0, 1.0);
    return;
  }

  vec3 n = normalize(v_worldNormal);
  float ndotl = max(dot(n, normalize(u_sunDirAndIntensity.xyz)), 0.0);
  float hemi = (n.z * 0.5 + 0.5) * u_ambientAndStyle.x;
  float sunTerm = ndotl * min(u_sunDirAndIntensity.w, 1.0);
  float orientShade = 0.04 * n.x - 0.03 * n.y;
  float light = clamp(0.36 + hemi * 0.55 + sunTerm * 0.42 + orientShade, 0.22, 0.97);

  vec3 baseRgb = (styleId == 1 || styleId == 4) ? vec3(0.955, 0.948, 0.932) : v_color.rgb;
  float alpha = v_color.a * u_ambientAndStyle.z * u_ambientAndStyle.w;
  fragColor = vec4(baseRgb * light, alpha);
}
`;

export const EDGE_3D_WGSL = /* wgsl */ `
struct SceneUniforms3D {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  sunDirAndIntensity: vec4<f32>,
  ambientAndStyle: vec4<f32>,
  clipPlanes: array<vec4<f32>, 6>,
  activeClipCount: u32,
  shadowsEnabled: u32,
  _pad: vec2<u32>,
};

@group(0) @binding(0) var<uniform> uScene: SceneUniforms3D;

struct EdgeVertexIn {
  @location(0) pos: vec3<f32>,
};

struct EdgeVertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
};

@vertex
fn vs_main(in: EdgeVertexIn) -> EdgeVertexOut {
  var out: EdgeVertexOut;
  out.clipPos = uScene.viewProj * vec4<f32>(in.pos, 1.0);
  out.worldPos = in.pos;
  return out;
}

@fragment
fn fs_main(in: EdgeVertexOut) -> @location(0) vec4<f32> {
  for (var i = 0u; i < uScene.activeClipCount; i = i + 1u) {
    let pl = uScene.clipPlanes[i];
    if (dot(pl.xyz, in.worldPos) + pl.w < 0.0) {
      discard;
    }
  }
  return vec4<f32>(0.18, 0.21, 0.26, 0.65);
}
`;

export const EDGE_3D_GLSL_VERT = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform mat4 u_viewProj;

layout(location = 0) in vec3 a_pos;

out vec3 v_worldPos;

void main() {
  gl_Position = u_viewProj * vec4(a_pos, 1.0);
  v_worldPos = a_pos;
}
`;

export const EDGE_3D_GLSL_FRAG = /* glsl */ `#version 300 es
precision highp float;
precision highp int;

uniform vec4 u_edgeColor;
uniform vec4 u_clipPlanes[6];
uniform int u_activeClipCount;

in vec3 v_worldPos;

layout(location = 0) out vec4 fragColor;

void main() {
  for (int i = 0; i < 6; i++) {
    if (i >= u_activeClipCount) break;
    vec4 pl = u_clipPlanes[i];
    if (dot(pl.xyz, v_worldPos) + pl.w < 0.0) discard;
  }
  fragColor = u_edgeColor;
}
`;
