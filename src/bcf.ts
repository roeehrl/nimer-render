import type { BoundingBox3, RenderStyle3D, SectionPlane, Vec3Tuple, Vec4Tuple } from './types.js';
import type { CameraState } from './camera.js';
import { clamp, cubicEaseInOut, DEG_TO_RAD, lerp, RAD_TO_DEG, Vec3 } from './math/linalg.js';

/**
 * BCF 2.1 / 3.0 compatible Saved View / Scene (`VisualizationInfo`) schema (DESIGN.md §8):
 * "Views are saved in the shape of BCF, so findings can go to other BIM tools later."
 */
export interface BcfPoint {
  x: number;
  y: number;
  z: number;
}

export interface BcfDirection {
  x: number;
  y: number;
  z: number;
}

export interface BcfPerspectiveCamera {
  camera_view_point: BcfPoint;
  camera_direction: BcfDirection;
  camera_up_vector: BcfDirection;
  field_of_view: number;
  aspect_ratio?: number;
  target_distance?: number;
}

export interface BcfOrthographicCamera {
  camera_view_point: BcfPoint;
  camera_direction: BcfDirection;
  camera_up_vector: BcfDirection;
  view_to_world_scale: number;
  aspect_ratio?: number;
  target_distance?: number;
}

export interface BcfClippingPlane {
  location: BcfPoint;
  direction: BcfDirection;
}

export interface BcfComponentRef {
  ifc_guid?: string;
  originating_system?: string;
  authoring_tool_id: string;
}

export interface BcfColoringGroup {
  color: string; // ARGB or RGB hex, e.g. "#FF2563EB"
  components: BcfComponentRef[];
}

export interface BcfPinMarker {
  id: string;
  finding_id?: string;
  location: BcfPoint;
  label: { he: string; en: string };
  severity?: 'error' | 'warning' | 'info';
}

export interface BcfViewpoint {
  guid: string;
  name?: { he: string; en: string };
  perspective_camera?: BcfPerspectiveCamera;
  orthographic_camera?: BcfOrthographicCamera;
  clipping_planes?: BcfClippingPlane[];
  components?: {
    selection?: BcfComponentRef[];
    visibility?: {
      default_visibility: boolean;
      exceptions: BcfComponentRef[];
    };
    coloring?: BcfColoringGroup[];
  };
  pins?: BcfPinMarker[];
  nimer_extensions?: {
    mode?: '2d' | '3d';
    style?: RenderStyle3D;
    dim_non_targets?: boolean;
    dim_opacity?: number;
    target_storey_id?: string | null;
  };
}

function toBcfVec(v: Vec3Tuple): BcfPoint {
  return { x: v[0], y: v[1], z: v[2] };
}

function fromBcfVec(p: BcfPoint): Vec3Tuple {
  return [p.x, p.y, p.z];
}

/**
 * Serializes current viewer state (camera, clipping planes, hidden/isolated/selected elements, pins)
 * into a standard BCF `BcfViewpoint`.
 */
export function serializeBcfViewpoint(params: {
  guid: string;
  name?: { he: string; en: string };
  camera: CameraState;
  aspectRatio?: number;
  sectionPlanes?: readonly SectionPlane[];
  selectedEntityIds?: Iterable<string>;
  hiddenEntityIds?: Iterable<string>;
  isolatedEntityIds?: Iterable<string> | null;
  pins?: readonly BcfPinMarker[];
  style?: RenderStyle3D;
  dimNonTargets?: boolean;
  dimOpacity?: number;
  targetStoreyId?: string | null;
}): BcfViewpoint {
  const { camera } = params;
  const toTarget = Vec3.sub(camera.target, camera.position);
  const dist = Math.max(1e-4, Vec3.len(toTarget));
  const dir = Vec3.scale(toTarget, 1 / dist);
  const up = Vec3.normalize(camera.up);

  const viewpoint: BcfViewpoint = {
    guid: params.guid,
    name: params.name,
    nimer_extensions: {
      mode: camera.mode,
      style: params.style,
      dim_non_targets: params.dimNonTargets,
      dim_opacity: params.dimOpacity,
      target_storey_id: params.targetStoreyId ?? null,
    },
  };

  if (camera.projection === 'orthographic' || camera.mode === '2d') {
    viewpoint.orthographic_camera = {
      camera_view_point: toBcfVec(camera.position),
      camera_direction: toBcfVec(dir),
      camera_up_vector: toBcfVec(up),
      view_to_world_scale: camera.orthoHeight,
      aspect_ratio: params.aspectRatio ?? 1.3333,
      target_distance: dist,
    };
  } else {
    viewpoint.perspective_camera = {
      camera_view_point: toBcfVec(camera.position),
      camera_direction: toBcfVec(dir),
      camera_up_vector: toBcfVec(up),
      field_of_view: camera.fovYDeg,
      aspect_ratio: params.aspectRatio ?? 1.3333,
      target_distance: dist,
    };
  }

  const activePlanes = (params.sectionPlanes ?? []).filter((p) => p.enabled);
  if (activePlanes.length > 0) {
    viewpoint.clipping_planes = activePlanes.map((pl) => {
      const n = Vec3.normalize(pl.normal);
      const nLen = Vec3.len(pl.normal) || 1;
      const c = pl.constant / nLen;
      // Point on plane: n * (-c). BCF clipping plane direction points toward clipped half-space (-n).
      const loc = Vec3.scale(n, -c);
      const bcfClipDir = Vec3.scale(n, -1);
      return {
        location: toBcfVec(loc),
        direction: toBcfVec(bcfClipDir),
      };
    });
  }

  const selection = Array.from(params.selectedEntityIds ?? []).map((id) => ({
    originating_system: 'nimer',
    authoring_tool_id: id,
  }));

  const isolated = params.isolatedEntityIds ? Array.from(params.isolatedEntityIds) : null;
  const hidden = Array.from(params.hiddenEntityIds ?? []);

  viewpoint.components = {
    selection,
    visibility: isolated
      ? {
          default_visibility: false,
          exceptions: isolated.map((id) => ({ originating_system: 'nimer', authoring_tool_id: id })),
        }
      : {
          default_visibility: true,
          exceptions: hidden.map((id) => ({ originating_system: 'nimer', authoring_tool_id: id })),
        },
  };

  if (params.pins && params.pins.length > 0) {
    viewpoint.pins = [...params.pins];
  }

  return viewpoint;
}

/**
 * Deserializes a `BcfViewpoint` back into `CameraState`, `SectionPlane[]`, and visibility/selection sets.
 */
export function deserializeBcfViewpoint(viewpoint: BcfViewpoint): {
  camera: Partial<CameraState>;
  sectionPlanes: SectionPlane[];
  selectedEntityIds: string[];
  hiddenEntityIds: string[];
  isolatedEntityIds: string[] | null;
  pins: BcfPinMarker[];
  style?: RenderStyle3D;
  dimNonTargets: boolean;
  dimOpacity: number;
  targetStoreyId: string | null;
} {
  let camera: Partial<CameraState> = {};

  if (viewpoint.perspective_camera) {
    const pc = viewpoint.perspective_camera;
    const pos = fromBcfVec(pc.camera_view_point);
    const dir = Vec3.normalize(fromBcfVec(pc.camera_direction));
    const dist = pc.target_distance ?? 15;
    camera = {
      mode: viewpoint.nimer_extensions?.mode ?? '3d',
      projection: 'perspective',
      position: pos,
      target: Vec3.add(pos, Vec3.scale(dir, dist)),
      up: Vec3.normalize(fromBcfVec(pc.camera_up_vector)),
      fovYDeg: clamp(pc.field_of_view, 5, 120),
    };
  } else if (viewpoint.orthographic_camera) {
    const oc = viewpoint.orthographic_camera;
    const pos = fromBcfVec(oc.camera_view_point);
    const dir = Vec3.normalize(fromBcfVec(oc.camera_direction));
    const dist = oc.target_distance ?? 100;
    camera = {
      mode: viewpoint.nimer_extensions?.mode ?? '3d',
      projection: 'orthographic',
      position: pos,
      target: Vec3.add(pos, Vec3.scale(dir, dist)),
      up: Vec3.normalize(fromBcfVec(oc.camera_up_vector)),
      orthoHeight: Math.max(1e-4, oc.view_to_world_scale),
    };
  }

  const sectionPlanes: SectionPlane[] = (viewpoint.clipping_planes ?? []).map((cp, idx) => {
    // BCF direction points toward clipped side; our normal points toward kept side
    const normal = Vec3.scale(Vec3.normalize(fromBcfVec(cp.direction)), -1);
    const loc = fromBcfVec(cp.location);
    const constant = -Vec3.dot(normal, loc);
    return {
      id: `bcf_plane_${idx}`,
      normal,
      constant,
      enabled: true,
      showCapFill: true,
    };
  });

  const selectedEntityIds = (viewpoint.components?.selection ?? []).map((c) => c.authoring_tool_id);
  let hiddenEntityIds: string[] = [];
  let isolatedEntityIds: string[] | null = null;

  if (viewpoint.components?.visibility) {
    const vis = viewpoint.components.visibility;
    if (vis.default_visibility) {
      hiddenEntityIds = vis.exceptions.map((c) => c.authoring_tool_id);
    } else {
      isolatedEntityIds = vis.exceptions.map((c) => c.authoring_tool_id);
    }
  }

  return {
    camera,
    sectionPlanes,
    selectedEntityIds,
    hiddenEntityIds,
    isolatedEntityIds,
    pins: viewpoint.pins ? [...viewpoint.pins] : [],
    style: viewpoint.nimer_extensions?.style,
    dimNonTargets: viewpoint.nimer_extensions?.dim_non_targets ?? false,
    dimOpacity: viewpoint.nimer_extensions?.dim_opacity ?? 0.18,
    targetStoreyId: viewpoint.nimer_extensions?.target_storey_id ?? null,
  };
}

/**
 * Builds a finding-focus `BcfViewpoint` that frames a target element's bounding box cleanly
 * and dims non-target storeys/elements (`DESIGN.md` §8: "Choosing a finding flies to it and dims the rest").
 */
export function buildFindingFocusViewpoint(params: {
  findingId: string;
  targetBounds: BoundingBox3;
  targetEntityIds: string[];
  targetStoreyId?: string | null;
  pinLabel: { he: string; en: string };
  currentViewDir?: Vec3Tuple;
  dimOpacity?: number;
}): BcfViewpoint {
  const cx = (params.targetBounds.min[0] + params.targetBounds.max[0]) * 0.5;
  const cy = (params.targetBounds.min[1] + params.targetBounds.max[1]) * 0.5;
  const cz = (params.targetBounds.min[2] + params.targetBounds.max[2]) * 0.5;
  const ext = Vec3.sub(params.targetBounds.max, params.targetBounds.min);
  const radius = Math.max(1.2, Vec3.len(ext) * 0.75);
  const fovDeg = 45;
  const dist = radius / Math.sin(fovDeg * DEG_TO_RAD * 0.5);

  const viewFromDir =
    params.currentViewDir && Vec3.lenSq(params.currentViewDir) > 0.1
      ? Vec3.normalize(params.currentViewDir)
      : Vec3.normalize([1, -1.1, 0.75]);
  const position = Vec3.add([cx, cy, cz], Vec3.scale(viewFromDir, dist));

  return serializeBcfViewpoint({
    guid: `finding-${params.findingId}`,
    name: params.pinLabel,
    camera: {
      mode: '3d',
      projection: 'perspective',
      position,
      target: [cx, cy, cz],
      up: [0, 0, 1],
      fovYDeg: fovDeg,
      orthoHeight: radius * 2,
      near: 0.05,
      far: Math.max(500, dist * 10),
    },
    selectedEntityIds: params.targetEntityIds,
    pins: [
      {
        id: `pin-${params.findingId}`,
        finding_id: params.findingId,
        location: { x: cx, y: cy, z: params.targetBounds.max[2] + 0.15 },
        label: params.pinLabel,
        severity: 'error',
      },
    ],
    dimNonTargets: true,
    dimOpacity: params.dimOpacity ?? 0.18,
    targetStoreyId: params.targetStoreyId ?? null,
  });
}

/**
 * Smooth cubic ease-in-out camera fly-to interpolator between two `CameraState`s.
 */
export class CameraFlyTransition {
  private active = false;
  private startMs: number | null = null;
  private durationMs = 450;
  private from!: CameraState;
  private to!: CameraState;

  get isActive(): boolean {
    return this.active;
  }

  start(from: CameraState, to: CameraState, durationMs = 450): void {
    this.from = { ...from, position: [...from.position], target: [...from.target], up: [...from.up] };
    this.to = { ...to, position: [...to.position], target: [...to.target], up: [...to.up] };
    this.durationMs = Math.max(1, durationMs);
    this.startMs = null;
    this.active = true;
  }

  cancel(): void {
    this.active = false;
    this.startMs = null;
  }

  sample(timestampMs: number): { camera: CameraState; done: boolean } {
    if (!this.active) {
      return { camera: this.to, done: true };
    }
    if (this.startMs === null) {
      this.startMs = timestampMs;
    }
    const rawT = clamp((timestampMs - this.startMs) / this.durationMs, 0, 1);
    const e = cubicEaseInOut(rawT);
    const done = rawT >= 1;
    if (done) this.active = false;

    return {
      done,
      camera: {
        mode: done ? this.to.mode : this.from.mode,
        projection: done ? this.to.projection : this.from.projection,
        position: Vec3.lerp(this.from.position, this.to.position, e),
        target: Vec3.lerp(this.from.target, this.to.target, e),
        up: Vec3.normalize(Vec3.lerp(this.from.up, this.to.up, e)),
        fovYDeg: lerp(this.from.fovYDeg, this.to.fovYDeg, e),
        orthoHeight: lerp(this.from.orthoHeight, this.to.orthoHeight, e),
        near: lerp(this.from.near, this.to.near, e),
        far: lerp(this.from.far, this.to.far, e),
      },
    };
  }
}

export function hexToRgba(hex: string): Vec4Tuple {
  const clean = hex.replace(/^#/, '');
  if (clean.length === 8) {
    const a = parseInt(clean.slice(0, 2), 16) / 255;
    const r = parseInt(clean.slice(2, 4), 16) / 255;
    const g = parseInt(clean.slice(4, 6), 16) / 255;
    const b = parseInt(clean.slice(6, 8), 16) / 255;
    return [r, g, b, a];
  }
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  return [r, g, b, 1];
}

export { RAD_TO_DEG };
