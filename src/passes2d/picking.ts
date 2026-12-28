import type { BoundingBox2, DisplayList, ElementIndexEntry, PickResult, Vec2Tuple } from '../types.js';
import type { CameraController } from '../camera.js';
import { buildElementMap, Bvh2D, type SnapCandidate2D } from '../math/bvh.js';

/**
 * Offscreen integer `r32uint` / `R32UI` GPU pick shaders for exact pixel-accurate hardware ID readback,
 * paired with `<4 ms` analytical `Bvh2D` hit-testing for immediate pointer, snap, and box selection.
 */
export const PICK_2D_WGSL = /* wgsl */ `
struct PickVertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) @interpolate(flat) pickId: u32,
};

@fragment
fn fs_pick(in: PickVertexOut) -> @location(0) u32 {
  if (in.pickId == 0u) {
    discard;
  }
  return in.pickId;
}
`;

export const PICK_2D_GLSL_FRAG = /* glsl */ `#version 300 es
precision highp int;
flat in uint v_pickId;
layout(location = 0) out uint outPickId;

void main() {
  if (v_pickId == 0u) discard;
  outPickId = v_pickId;
}
`;

export class Picker2D {
  private bvh: Bvh2D;
  private byPickId: Map<number, ElementIndexEntry>;

  constructor(displayList: DisplayList) {
    this.bvh = new Bvh2D(displayList.batches_2d);
    this.byPickId = buildElementMap(displayList).byPickId;
  }

  rebuild(displayList: DisplayList): void {
    this.bvh = new Bvh2D(displayList.batches_2d);
    this.byPickId = buildElementMap(displayList).byPickId;
  }

  pickScreenPoint(
    screenX: number,
    screenY: number,
    camera: CameraController,
    tolerancePx = 6,
    hiddenLayers?: ReadonlySet<string>
  ): PickResult | null {
    const [wx, wy] = camera.screenToWorld2D(screenX, screenY);
    const tolWorld = Math.max(1e-6, tolerancePx * camera.getWorldUnitsPerPixel());
    return this.pickWorldPoint(wx, wy, tolWorld, hiddenLayers);
  }

  pickWorldPoint(
    worldX: number,
    worldY: number,
    toleranceWorld: number,
    hiddenLayers?: ReadonlySet<string>
  ): PickResult | null {
    const hit = this.bvh.pickPoint(worldX, worldY, toleranceWorld, hiddenLayers);
    if (!hit) return null;
    const element = this.byPickId.get(hit.pickId) ?? null;
    return {
      pickId: hit.pickId,
      entityId: element?.entity_id ?? null,
      element,
      worldPoint: [hit.point[0], hit.point[1], 0],
      distance: hit.distance,
      primitiveKind: hit.kind,
    };
  }

  /**
   * Standard CAD drag-box selection:
   * Dragging physical left -> right (`endScreenX >= startScreenX`) is a `window` selection (wholly inside).
   * Dragging physical right -> left (`endScreenX < startScreenX`) is a `crossing` selection (intersects).
   * Invariant to RTL/LTR UI chrome per DESIGN.md §8!
   */
  selectScreenMarquee(
    startScreen: Vec2Tuple,
    endScreen: Vec2Tuple,
    camera: CameraController,
    explicitMode?: 'window' | 'crossing',
    hiddenLayers?: ReadonlySet<string>
  ): { mode: 'window' | 'crossing'; pickIds: number[]; entityIds: string[] } {
    const mode = explicitMode ?? (endScreen[0] >= startScreen[0] ? 'window' : 'crossing');
    const p0 = camera.screenToWorld2D(startScreen[0], startScreen[1]);
    const p1 = camera.screenToWorld2D(endScreen[0], endScreen[1]);
    const box: BoundingBox2 = {
      min: [Math.min(p0[0], p1[0]), Math.min(p0[1], p1[1])],
      max: [Math.max(p0[0], p1[0]), Math.max(p0[1], p1[1])],
    };
    const pickIds = this.bvh.queryBox(box, mode, hiddenLayers);
    const entityIds: string[] = [];
    for (const id of pickIds) {
      const el = this.byPickId.get(id);
      if (el) entityIds.push(el.entity_id);
    }
    return { mode, pickIds, entityIds };
  }

  querySnapsAtScreen(
    screenX: number,
    screenY: number,
    camera: CameraController,
    snapRadiusPx: number,
    hiddenLayers?: ReadonlySet<string>
  ): SnapCandidate2D[] {
    const [wx, wy] = camera.screenToWorld2D(screenX, screenY);
    const radiusWorld = Math.max(1e-6, snapRadiusPx * camera.getWorldUnitsPerPixel());
    return this.bvh.querySnaps(wx, wy, radiusWorld, hiddenLayers);
  }
}
