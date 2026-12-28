/**
 * Shared Interchange & Rendering Contracts for `nimer-render`.
 * Follows ENGINE_SPEC.md §3.3 and DESIGN.md §§3, 4, 7, 8, 9, 17, 18.
 *
 * CRITICAL INVARIANT (DESIGN.md §8):
 * "Nothing in the drawing or the model is mirrored. Only the panels follow the language."
 * All 2D world coordinates are X-right, Y-up; all 3D world coordinates are right-handed Z-up
 * (X = East, Y = North, Z = Up), completely invariant to RTL/LTR UI chrome direction.
 */

export type Vec2Tuple = [number, number];
export type Vec3Tuple = [number, number, number];
export type Vec4Tuple = [number, number, number, number];

export interface BoundingBox2 {
  min: Vec2Tuple;
  max: Vec2Tuple;
}

export interface BoundingBox3 {
  min: Vec3Tuple;
  max: Vec3Tuple;
}

export type ElementSource =
  | 'drawing'
  | 'section'
  | 'note'
  | 'import'
  | 'default'
  | 'user'
  | 'assistant';

export interface ElementIndexEntry {
  pick_id: number;
  entity_id: string;
  label: string;
  kind: string;
  storey_id: string | null;
  bbox: BoundingBox3;
  source: ElementSource;
  locked: boolean;
  layer_id?: string;
  material_id?: string;
}

export type HatchPatternKind =
  | 'solid'
  | 'diagonal_45'
  | 'cross_45'
  | 'concrete'
  | 'masonry'
  | 'insulation'
  | 'earth'
  | 'steel'
  | 'timber'
  | 'partition';

export interface HatchParams2D {
  pattern: HatchPatternKind;
  angle_rad: number;
  spacing: number;
  line_width: number;
  color_rgba: Vec4Tuple;
  background_rgba?: Vec4Tuple;
}

/**
 * Packed analytical arc / circle / rotated ellipse primitive for GPU fragment evaluation.
 * Avoids polyline facet aliasing at arbitrary zoom levels.
 */
export interface ArcPrimitive2D {
  center: Vec2Tuple;
  radius_x: number;
  radius_y: number;
  rotation_rad: number;
  start_angle_rad: number;
  end_angle_rad: number;
  stroke_width: number;
  world_space_width: boolean;
  color_rgba: Vec4Tuple;
  dash_length?: number;
  gap_length?: number;
  pick_id: number;
}

/**
 * Complex CAD linetype inline text/shape marker placed periodically along segments.
 */
export interface LinetypeMarker2D {
  position: Vec2Tuple;
  angle_rad: number;
  glyph_codepoint: number;
  size: number;
  color_rgba: Vec4Tuple;
  pick_id: number;
}

/**
 * SDF / outline glyph quad instance for 2D CAD text runs.
 * Pre-shaped by `nimer-cad-text` (including Hebrew BiDi & visual-order legacy SHX handling).
 */
export interface GlyphInstance2D {
  /** Quad origin in 2D world units (never mirrored). */
  origin: Vec2Tuple;
  /** Width and height in 2D world units. */
  size: Vec2Tuple;
  /** Rotation in radians counter-clockwise from +X. */
  rotation_rad: number;
  /** UV rect in SDF / outline atlas: [u0, v0, u1, v1]. */
  uv_rect: Vec4Tuple;
  color_rgba: Vec4Tuple;
  /** Optional vector stroke fallback polyline [x0,y0, x1,y1, ...] in local [0..1] glyph box. */
  stroke_outline?: Float32Array;
  pick_id: number;
}

/**
 * 2D Display-List Batch grouped by `(layer_id, style)` per ENGINE_SPEC.md §3.3.
 */
export interface Batch2D {
  batch_id?: string;
  layer_id: string;
  style: string;
  /** CAD draw order index (lower draws first; wipeouts mask everything with lower draw_order). */
  draw_order?: number;
  /** Whether line_widths are in world units (true) or screen pixels (false, default false). */
  world_space_widths?: boolean;
  /** Whether this batch acts as a CAD Wipeout / background mask over earlier draw_order items. */
  is_wipeout?: boolean;
  /** Optional procedural hatch parameters applied to `triangles_xy`. */
  hatch?: HatchParams2D;
  /** Interleaved segment endpoints `[x0, y0, x1, y1, ...]` (4 floats per segment). */
  lines_xy: Float32Array;
  /** RGBA colors `[r, g, b, a, ...]` (4 floats per segment, 0..1). */
  line_colors: Float32Array;
  /** Stroke weight per segment (1 float per segment). */
  line_widths: Float32Array;
  /** Dash pattern `[dash_len, gap_len, phase, flags, ...]` (4 floats per segment). */
  dash_params: Float32Array;
  /** Analytical GPU arcs, circles, and ellipses. */
  arcs: ArcPrimitive2D[];
  /** Complex linetype inline markers. */
  linetype_markers?: LinetypeMarker2D[];
  /** Filled / hatched / wipeout triangle vertices `[x0, y0, x1, y1, x2, y2, ...]` (6 floats per triangle). */
  triangles_xy: Float32Array;
  /** Per-triangle or per-vertex RGBA colors (4 floats per triangle or per vertex). */
  triangle_colors: Float32Array;
  /** Pre-shaped SDF/outline glyph instances. */
  glyphs: GlyphInstance2D[];
  /** Pick IDs: one uint32 per primitive (segments first, then triangles, or explicit sub-arrays). */
  pick_ids: Uint32Array;
  /** Optional separate pick IDs for triangles when both lines and triangles coexist in one batch. */
  triangle_pick_ids?: Uint32Array;
}

/**
 * 3D Display-List Batch grouped by `(storey_id, material_id)` per ENGINE_SPEC.md §3.3.
 */
export interface Batch3D {
  batch_id?: string;
  storey_id: string;
  material_id: string;
  material_color?: Vec4Tuple;
  roughness?: number;
  metalness?: number;
  /** Material hatch pattern used when a 3D section plane cuts through solid elements in this batch. */
  cut_hatch?: HatchPatternKind;
  cut_hatch_spacing?: number;
  /** Flattened XYZ vertex positions (Z-up, metres). */
  positions_f32: Float32Array;
  /** Flattened XYZ vertex normals. */
  normals_f32: Float32Array;
  /** Flattened UV coordinates (2 floats per vertex). */
  uvs_f32: Float32Array;
  /** Triangle vertex indices (3 uint32s per triangle). */
  indices_u32: Uint32Array;
  /** Explicit feature / crease / boundary wireframe edge vertex indices (2 uint32s per edge). */
  edge_indices_u32: Uint32Array;
  /** Per-vertex or per-triangle pick_id mapping back to `elements`. */
  pick_ids_u32: Uint32Array;
}

/**
 * Coarse DisplayList passed from `nimer-geom` (WASM/native) to `nimer-render` (ENGINE_SPEC.md §3.3).
 */
export interface DisplayList {
  version_hash: string;
  bounds: BoundingBox3;
  batches_2d: Batch2D[];
  batches_3d: Batch3D[];
  elements: ElementIndexEntry[];
}

/**
 * Incremental patch replacing only modified batches on edit (DESIGN.md §8).
 */
export interface DisplayListPatch {
  base_version_hash: string;
  next_version_hash: string;
  bounds?: BoundingBox3;
  upsert_batches_2d?: Batch2D[];
  remove_batch_2d_keys?: string[];
  upsert_batches_3d?: Batch3D[];
  remove_batch_3d_keys?: string[];
  upsert_elements?: ElementIndexEntry[];
  remove_pick_ids?: number[];
}

export type RenderStyle3D = 'shaded' | 'white' | 'hidden_line' | 'xray' | 'sketchy';

export interface WatermarkConfig {
  text: string;
  position: 'bottom_end' | 'bottom_start' | 'top_end' | 'top_start' | 'center';
  opacity: number;
}

export interface SketchyStyleConfig {
  /** Silhouette & profile stroke thickness in pixels. */
  profileWidthPx: number;
  /** Crease edge width in pixels. */
  creaseWidthPx: number;
  /** Architectural corner line overshoot / extension in pixels. */
  extensionPx: number;
  /** Depth-cue strength [0..1]: attenuates distant stroke weight & contrast. */
  depthCueStrength: number;
  /** Deterministic object-space stroke wobble amplitude in pixels (0 = crisp technical pen). */
  jitterAmplitudePx: number;
  /** Warm paper background RGBA. */
  paperColor: Vec4Tuple;
  /** Ink stroke RGBA. */
  inkColor: Vec4Tuple;
  /** Optional studio watermark (never a third-party brand watermark). */
  watermark?: WatermarkConfig;
}

export interface SavedStylePreset {
  id: string;
  name: { he: string; en: string };
  baseStyle: RenderStyle3D;
  backgroundColor: Vec4Tuple;
  ambientOcclusion: boolean;
  showEdges: boolean;
  xrayOpacity?: number;
  sketchy?: SketchyStyleConfig;
  watermark?: WatermarkConfig;
}

/**
 * Plane equation `normal · p + constant = 0`.
 * Points where `normal · p + constant < 0` are clipped away.
 */
export interface SectionPlane {
  id: string;
  /** Outward normal pointing toward the kept half-space (or away from cut; convention: keep `dot(n, p) - offset <= 0` or `dot(n, p) + constant >= 0`; here: keep `dot(normal, p) + constant >= 0`). */
  normal: Vec3Tuple;
  constant: number;
  enabled: boolean;
  showCapFill: boolean;
  capColor?: Vec4Tuple;
  storeyId?: string | null;
}

export interface SectionBox {
  id: string;
  bounds: BoundingBox3;
  rotationZRad?: number;
  enabled: boolean;
  showCapFill: boolean;
}

export type CompareMode = 'off' | 'swipe' | 'overlay' | 'side_by_side';

export interface CompareConfig {
  mode: CompareMode;
  /** Normalized divider position [0..1] along X (from left, un-mirrored) or Y for `swipe` mode. */
  swipePosition: number;
  swipeAxis: 'vertical' | 'horizontal';
  /** Before / base display list compared against active current display list. */
  beforeDisplayList?: DisplayList | null;
  /** Ghost tint for `before` entities in overlay mode (default dashed blue per prompt & DESIGN.md §11). */
  beforeGhostColor: Vec4Tuple;
  /** Highlight tint for changed `after` entities in overlay mode. */
  afterHighlightColor: Vec4Tuple;
  /** Changed entity IDs so unchanged geometry stays neutral while diffs stand out clearly. */
  changedEntityIds?: ReadonlySet<string>;
}

export interface SolarConfig {
  enabled: boolean;
  shadowsEnabled: boolean;
  /** Latitude in decimal degrees (+North). Default: 32.0853 (Israel / Tel Aviv). */
  latitude: number;
  /** Longitude in decimal degrees (+East). Default: 34.7818 (Israel / Tel Aviv). */
  longitude: number;
  /** ISO calendar date `YYYY-MM-DD` or UTC/local Y-M-D components. */
  year: number;
  month: number;
  day: number;
  /** Local clock hour in decimal [0..24), e.g., 13.5 = 13:30. */
  hour: number;
  /** Timezone offset from UTC in hours (e.g., +2 for IST, +3 for IDT). */
  timezoneOffsetHours: number;
  shadowMapSize: number;
  ambientIntensity: number;
  sunIntensity: number;
}

export interface SolarPosition {
  /** Altitude angle above the horizon in degrees [-90..+90]. */
  altitudeDeg: number;
  /** Azimuth angle in degrees clockwise from true North [0..360) (0=N, 90=E, 180=S, 270=W). */
  azimuthDeg: number;
  /** Zenith angle in degrees [0..180]. */
  zenithDeg: number;
  /** Solar declination in degrees. */
  declinationDeg: number;
  /** Equation of time in minutes. */
  equationOfTimeMin: number;
  /** Unit vector pointing FROM the scene TOWARD the sun in Z-up world space (X=East, Y=North, Z=Up). */
  directionToSun: Vec3Tuple;
  isAboveHorizon: boolean;
}

export type BackendKind =
  | 'webgpu'
  | 'webgl2'
  | 'three-stage2'
  | '2d-fallback'
  | 'server-picture';

export type DeviceClass = 'desktop' | 'tablet' | 'mobile';

export interface FallbackNotice {
  mode: BackendKind;
  reasonCode:
    | 'ok'
    | 'webgpu_unavailable_using_webgl2'
    | 'context_lost_recovered_webgl2'
    | 'context_lost_recovered_same'
    | 'no_3d_graphics_2d_only'
    | 'weak_mobile_server_pictures';
  message: {
    he: string;
    en: string;
  };
}

export interface PickResult {
  pickId: number;
  entityId: string | null;
  element: ElementIndexEntry | null;
  worldPoint: Vec3Tuple;
  distance: number;
  primitiveKind: 'line' | 'arc' | 'triangle2d' | 'glyph' | 'mesh3d';
  batchKey?: string;
}
