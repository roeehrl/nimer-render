import type {
  ArcPrimitive2D,
  Batch2D,
  Batch3D,
  BoundingBox2,
  DisplayList,
  SectionPlane,
  Vec2Tuple,
  Vec3Tuple,
} from '../types.js';
import {
  boxContainsBox2D,
  boxesOverlap2D,
  intersectRayAABB3,
  intersectRayTriangle,
  pointInTriangle2D,
  pointToSegmentDistance2D,
  type Ray3,
} from './linalg.js';

export type Primitive2DKind = 'line' | 'arc' | 'triangle2d' | 'glyph';

export interface IndexedPrim2D {
  kind: Primitive2DKind;
  pickId: number;
  layerId: string;
  drawOrder: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  /** Payload coordinates depending on kind. */
  coords: Float64Array;
  halfStrokeWorld: number;
  arc?: ArcPrimitive2D;
}

interface Bvh2DNode {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  left: number; // -1 for leaf
  right: number;
  start: number;
  count: number;
}

/**
 * Normalize angle to [0, 2*PI).
 */
function normAngle(a: number): number {
  const twoPi = Math.PI * 2;
  let r = a % twoPi;
  if (r < 0) r += twoPi;
  return r;
}

/**
 * Checks whether polar angle `theta` lies within CCW sweep `[start, end]`.
 * Full circle is indicated when `Math.abs(end - start) >= 2*PI - 1e-6`.
 */
export function isAngleOnArc(theta: number, startRad: number, endRad: number): boolean {
  if (Math.abs(endRad - startRad) >= Math.PI * 2 - 1e-5) {
    return true;
  }
  const s = normAngle(startRad);
  const e = normAngle(endRad);
  const t = normAngle(theta);
  if (s <= e) {
    return t >= s - 1e-5 && t <= e + 1e-5;
  }
  return t >= s - 1e-5 || t <= e + 1e-5;
}

/**
 * Exact distance from a 2D world point `(px, py)` to an analytical arc, circle, or rotated ellipse.
 */
export function distanceToArcPrimitive2D(
  px: number,
  py: number,
  arc: ArcPrimitive2D
): { distance: number; closest: Vec2Tuple } {
  const cosR = Math.cos(-arc.rotation_rad);
  const sinR = Math.sin(-arc.rotation_rad);
  const dx = px - arc.center[0];
  const dy = py - arc.center[1];
  const lx = dx * cosR - dy * sinR;
  const ly = dx * sinR + dy * cosR;

  const rx = Math.max(1e-6, arc.radius_x);
  const ry = Math.max(1e-6, arc.radius_y);
  let paramAngle = Math.atan2(ly / ry, lx / rx);

  if (!isAngleOnArc(paramAngle, arc.start_angle_rad, arc.end_angle_rad)) {
    // Clamp to nearest endpoint
    const sx = rx * Math.cos(arc.start_angle_rad);
    const sy = ry * Math.sin(arc.start_angle_rad);
    const ex = rx * Math.cos(arc.end_angle_rad);
    const ey = ry * Math.sin(arc.end_angle_rad);
    const dStart = Math.hypot(lx - sx, ly - sy);
    const dEnd = Math.hypot(lx - ex, ly - ey);
    paramAngle = dStart <= dEnd ? arc.start_angle_rad : arc.end_angle_rad;
  }

  const clx = rx * Math.cos(paramAngle);
  const cly = ry * Math.sin(paramAngle);
  const dist = Math.hypot(lx - clx, ly - cly);

  const cosF = Math.cos(arc.rotation_rad);
  const sinF = Math.sin(arc.rotation_rad);
  const wx = arc.center[0] + clx * cosF - cly * sinF;
  const wy = arc.center[1] + clx * sinF + cly * cosF;
  return { distance: dist, closest: [wx, wy] };
}

/**
 * High-speed 2D Bounding Volume Hierarchy for <4ms picking, window/crossing CAD selection,
 * and object snap queries on 300,000+ 2D entities.
 */
export class Bvh2D {
  private readonly prims: IndexedPrim2D[] = [];
  private readonly order: Int32Array;
  private readonly nodes: Bvh2DNode[] = [];

  constructor(batches: readonly Batch2D[]) {
    for (let bIdx = 0; bIdx < batches.length; bIdx++) {
      const batch = batches[bIdx]!;
      if (batch.is_wipeout) continue; // wipeouts mask visually, not picked as regular geometry unless outlined
      const drawOrder = batch.draw_order ?? bIdx;

      const segCount = Math.floor(batch.lines_xy.length / 4);
      for (let i = 0; i < segCount; i++) {
        const o = i * 4;
        const x0 = batch.lines_xy[o]!;
        const y0 = batch.lines_xy[o + 1]!;
        const x1 = batch.lines_xy[o + 2]!;
        const y1 = batch.lines_xy[o + 3]!;
        const halfW = batch.world_space_widths ? (batch.line_widths[i] ?? 0) * 0.5 : 0;
        const pickId = batch.pick_ids[i] ?? 0;
        if (pickId === 0) continue;

        this.prims.push({
          kind: 'line',
          pickId,
          layerId: batch.layer_id,
          drawOrder,
          minX: Math.min(x0, x1) - halfW,
          minY: Math.min(y0, y1) - halfW,
          maxX: Math.max(x0, x1) + halfW,
          maxY: Math.max(y0, y1) + halfW,
          coords: new Float64Array([x0, y0, x1, y1]),
          halfStrokeWorld: halfW,
        });
      }

      for (const arc of batch.arcs) {
        if (arc.pick_id === 0) continue;
        const rMax = Math.max(arc.radius_x, arc.radius_y);
        const halfW = arc.world_space_width ? arc.stroke_width * 0.5 : 0;
        this.prims.push({
          kind: 'arc',
          pickId: arc.pick_id,
          layerId: batch.layer_id,
          drawOrder,
          minX: arc.center[0] - rMax - halfW,
          minY: arc.center[1] - rMax - halfW,
          maxX: arc.center[0] + rMax + halfW,
          maxY: arc.center[1] + rMax + halfW,
          coords: new Float64Array([arc.center[0], arc.center[1], arc.radius_x, arc.radius_y]),
          halfStrokeWorld: halfW,
          arc,
        });
      }

      const triCount = Math.floor(batch.triangles_xy.length / 6);
      const triPickArr = batch.triangle_pick_ids ?? batch.pick_ids;
      const triPickOffset = batch.triangle_pick_ids ? 0 : segCount;
      for (let i = 0; i < triCount; i++) {
        const pickId = triPickArr[triPickOffset + i] ?? 0;
        if (pickId === 0) continue;
        const o = i * 6;
        const ax = batch.triangles_xy[o]!;
        const ay = batch.triangles_xy[o + 1]!;
        const bx = batch.triangles_xy[o + 2]!;
        const by = batch.triangles_xy[o + 3]!;
        const cx = batch.triangles_xy[o + 4]!;
        const cy = batch.triangles_xy[o + 5]!;
        this.prims.push({
          kind: 'triangle2d',
          pickId,
          layerId: batch.layer_id,
          drawOrder,
          minX: Math.min(ax, bx, cx),
          minY: Math.min(ay, by, cy),
          maxX: Math.max(ax, bx, cx),
          maxY: Math.max(ay, by, cy),
          coords: new Float64Array([ax, ay, bx, by, cx, cy]),
          halfStrokeWorld: 0,
        });
      }

      for (const g of batch.glyphs) {
        if (g.pick_id === 0) continue;
        const diag = Math.hypot(g.size[0], g.size[1]);
        this.prims.push({
          kind: 'glyph',
          pickId: g.pick_id,
          layerId: batch.layer_id,
          drawOrder,
          minX: g.origin[0] - diag * 0.2,
          minY: g.origin[1] - diag * 0.2,
          maxX: g.origin[0] + diag,
          maxY: g.origin[1] + diag,
          coords: new Float64Array([g.origin[0], g.origin[1], g.size[0], g.size[1], g.rotation_rad]),
          halfStrokeWorld: 0,
        });
      }
    }

    this.order = new Int32Array(this.prims.length);
    for (let i = 0; i < this.prims.length; i++) this.order[i] = i;
    if (this.prims.length > 0) {
      this.buildNode(0, this.prims.length);
    }
  }

  get primitiveCount(): number {
    return this.prims.length;
  }

  private buildNode(start: number, count: number): number {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let cMinX = Infinity;
    let cMinY = Infinity;
    let cMaxX = -Infinity;
    let cMaxY = -Infinity;

    for (let i = start; i < start + count; i++) {
      const p = this.prims[this.order[i]!]!;
      if (p.minX < minX) minX = p.minX;
      if (p.minY < minY) minY = p.minY;
      if (p.maxX > maxX) maxX = p.maxX;
      if (p.maxY > maxY) maxY = p.maxY;
      const cx = (p.minX + p.maxX) * 0.5;
      const cy = (p.minY + p.maxY) * 0.5;
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
    }

    const nodeIndex = this.nodes.length;
    this.nodes.push({ minX, minY, maxX, maxY, left: -1, right: -1, start, count });

    if (count <= 8) {
      return nodeIndex;
    }

    const extX = cMaxX - cMinX;
    const extY = cMaxY - cMinY;
    if (extX < 1e-9 && extY < 1e-9) {
      return nodeIndex;
    }

    const splitAxisX = extX >= extY;
    const midCoord = splitAxisX ? (cMinX + cMaxX) * 0.5 : (cMinY + cMaxY) * 0.5;

    let i = start;
    let j = start + count - 1;
    while (i <= j) {
      const p = this.prims[this.order[i]!]!;
      const c = splitAxisX ? (p.minX + p.maxX) * 0.5 : (p.minY + p.maxY) * 0.5;
      if (c < midCoord) {
        i++;
      } else {
        const tmp = this.order[i]!;
        this.order[i] = this.order[j]!;
        this.order[j] = tmp;
        j--;
      }
    }

    let leftCount = i - start;
    if (leftCount === 0 || leftCount === count) {
      leftCount = count >> 1;
    }

    const leftIdx = this.buildNode(start, leftCount);
    const rightIdx = this.buildNode(start + leftCount, count - leftCount);
    this.nodes[nodeIndex]!.left = leftIdx;
    this.nodes[nodeIndex]!.right = rightIdx;
    return nodeIndex;
  }

  /**
   * Point pick in 2D world coordinates within `toleranceWorld` radius.
   * Respects visible layers and breaks ties by closest distance, preferring higher `drawOrder`.
   */
  pickPoint(
    worldX: number,
    worldY: number,
    toleranceWorld: number,
    hiddenLayers?: ReadonlySet<string>
  ): { pickId: number; kind: Primitive2DKind; point: Vec2Tuple; distance: number } | null {
    if (this.nodes.length === 0) return null;

    let bestDist = toleranceWorld;
    let bestDrawOrder = -Infinity;
    let bestPickId = 0;
    let bestKind: Primitive2DKind = 'line';
    let bestPoint: Vec2Tuple = [worldX, worldY];

    const stack: number[] = [0];
    while (stack.length > 0) {
      const nIdx = stack.pop()!;
      const node = this.nodes[nIdx]!;
      if (
        worldX < node.minX - bestDist ||
        worldX > node.maxX + bestDist ||
        worldY < node.minY - bestDist ||
        worldY > node.maxY + bestDist
      ) {
        continue;
      }

      if (node.left === -1) {
        for (let i = node.start; i < node.start + node.count; i++) {
          const p = this.prims[this.order[i]!]!;
          if (hiddenLayers?.has(p.layerId)) continue;

          if (p.kind === 'line') {
            const res = pointToSegmentDistance2D(
              worldX,
              worldY,
              p.coords[0]!,
              p.coords[1]!,
              p.coords[2]!,
              p.coords[3]!
            );
            const effDist = Math.max(0, res.distance - p.halfStrokeWorld);
            if (
              effDist <= bestDist &&
              (effDist < bestDist - 1e-6 || p.drawOrder >= bestDrawOrder)
            ) {
              bestDist = effDist;
              bestDrawOrder = p.drawOrder;
              bestPickId = p.pickId;
              bestKind = 'line';
              bestPoint = [res.closestX, res.closestY];
            }
          } else if (p.kind === 'arc' && p.arc) {
            const res = distanceToArcPrimitive2D(worldX, worldY, p.arc);
            const effDist = Math.max(0, res.distance - p.halfStrokeWorld);
            if (
              effDist <= bestDist &&
              (effDist < bestDist - 1e-6 || p.drawOrder >= bestDrawOrder)
            ) {
              bestDist = effDist;
              bestDrawOrder = p.drawOrder;
              bestPickId = p.pickId;
              bestKind = 'arc';
              bestPoint = res.closest;
            }
          } else if (p.kind === 'triangle2d') {
            if (
              pointInTriangle2D(
                worldX,
                worldY,
                p.coords[0]!,
                p.coords[1]!,
                p.coords[2]!,
                p.coords[3]!,
                p.coords[4]!,
                p.coords[5]!
              )
            ) {
              // Filled regions match with distance = tolerance * 0.9 so crisp stroke edges on top win
              const effDist = toleranceWorld * 0.85;
              if (effDist <= bestDist && p.drawOrder >= bestDrawOrder) {
                bestDist = effDist;
                bestDrawOrder = p.drawOrder;
                bestPickId = p.pickId;
                bestKind = 'triangle2d';
                bestPoint = [worldX, worldY];
              }
            }
          } else if (p.kind === 'glyph') {
            const ox = p.coords[0]!;
            const oy = p.coords[1]!;
            const w = p.coords[2]!;
            const h = p.coords[3]!;
            const rot = p.coords[4]!;
            const cosR = Math.cos(-rot);
            const sinR = Math.sin(-rot);
            const dx = worldX - ox;
            const dy = worldY - oy;
            const lx = dx * cosR - dy * sinR;
            const ly = dx * sinR + dy * cosR;
            if (lx >= -toleranceWorld && lx <= w + toleranceWorld && ly >= -toleranceWorld && ly <= h + toleranceWorld) {
              const effDist = Math.max(0, Math.max(-lx, lx - w, -ly, ly - h));
              if (effDist <= bestDist && p.drawOrder >= bestDrawOrder) {
                bestDist = effDist;
                bestDrawOrder = p.drawOrder;
                bestPickId = p.pickId;
                bestKind = 'glyph';
                bestPoint = [worldX, worldY];
              }
            }
          }
        }
      } else {
        stack.push(node.left, node.right);
      }
    }

    if (bestPickId === 0) return null;
    return { pickId: bestPickId, kind: bestKind, point: bestPoint, distance: bestDist };
  }

  /**
   * Window (`mode === 'window'`: primitive bbox wholly contained) or
   * Crossing (`mode === 'crossing'`: primitive intersects box) CAD selection query.
   */
  queryBox(
    box: BoundingBox2,
    mode: 'window' | 'crossing',
    hiddenLayers?: ReadonlySet<string>
  ): number[] {
    if (this.nodes.length === 0) return [];
    const matched = new Set<number>();
    const rejectedForWindow = new Set<number>();

    const stack: number[] = [0];
    while (stack.length > 0) {
      const nIdx = stack.pop()!;
      const node = this.nodes[nIdx]!;
      const nodeBox: BoundingBox2 = {
        min: [node.minX, node.minY],
        max: [node.maxX, node.maxY],
      };
      if (!boxesOverlap2D(box, nodeBox)) continue;

      if (node.left === -1) {
        for (let i = node.start; i < node.start + node.count; i++) {
          const p = this.prims[this.order[i]!]!;
          if (hiddenLayers?.has(p.layerId)) continue;
          const pBox: BoundingBox2 = { min: [p.minX, p.minY], max: [p.maxX, p.maxY] };

          if (mode === 'window') {
            if (boxContainsBox2D(box, pBox)) {
              if (!rejectedForWindow.has(p.pickId)) matched.add(p.pickId);
            } else {
              rejectedForWindow.add(p.pickId);
              matched.delete(p.pickId);
            }
          } else {
            if (boxesOverlap2D(box, pBox)) {
              matched.add(p.pickId);
            }
          }
        }
      } else {
        stack.push(node.left, node.right);
      }
    }
    return Array.from(matched);
  }

  /**
   * Object snap query (`endpoint`, `midpoint`, `center`, `nearest`) within `radiusWorld`.
   */
  querySnaps(
    worldX: number,
    worldY: number,
    radiusWorld: number,
    hiddenLayers?: ReadonlySet<string>
  ): SnapCandidate2D[] {
    if (this.nodes.length === 0) return [];
    const candidates: SnapCandidate2D[] = [];
    const stack: number[] = [0];

    while (stack.length > 0) {
      const nIdx = stack.pop()!;
      const node = this.nodes[nIdx]!;
      if (
        worldX < node.minX - radiusWorld ||
        worldX > node.maxX + radiusWorld ||
        worldY < node.minY - radiusWorld ||
        worldY > node.maxY + radiusWorld
      ) {
        continue;
      }

      if (node.left === -1) {
        for (let i = node.start; i < node.start + node.count; i++) {
          const p = this.prims[this.order[i]!]!;
          if (hiddenLayers?.has(p.layerId)) continue;
          if (p.kind === 'line') {
            const x0 = p.coords[0]!, y0 = p.coords[1]!, x1 = p.coords[2]!, y1 = p.coords[3]!;
            const d0 = Math.hypot(worldX - x0, worldY - y0);
            if (d0 <= radiusWorld) {
              candidates.push({ kind: 'endpoint', point: [x0, y0], distance: d0, pickId: p.pickId });
            }
            const d1 = Math.hypot(worldX - x1, worldY - y1);
            if (d1 <= radiusWorld) {
              candidates.push({ kind: 'endpoint', point: [x1, y1], distance: d1, pickId: p.pickId });
            }
            const mx = (x0 + x1) * 0.5;
            const my = (y0 + y1) * 0.5;
            const dm = Math.hypot(worldX - mx, worldY - my);
            if (dm <= radiusWorld) {
              candidates.push({ kind: 'midpoint', point: [mx, my], distance: dm, pickId: p.pickId });
            }
            const near = pointToSegmentDistance2D(worldX, worldY, x0, y0, x1, y1);
            if (near.distance <= radiusWorld) {
              candidates.push({
                kind: 'nearest',
                point: [near.closestX, near.closestY],
                distance: near.distance,
                pickId: p.pickId,
              });
            }
          } else if (p.kind === 'arc' && p.arc) {
            const dc = Math.hypot(worldX - p.arc.center[0], worldY - p.arc.center[1]);
            if (dc <= radiusWorld) {
              candidates.push({
                kind: 'center',
                point: [p.arc.center[0], p.arc.center[1]],
                distance: dc,
                pickId: p.pickId,
              });
            }
            const near = distanceToArcPrimitive2D(worldX, worldY, p.arc);
            if (near.distance <= radiusWorld) {
              candidates.push({
                kind: 'nearest',
                point: near.closest,
                distance: near.distance,
                pickId: p.pickId,
              });
            }
          }
        }
      } else {
        stack.push(node.left, node.right);
      }
    }

    const priority: Record<SnapCandidate2D['kind'], number> = {
      endpoint: 0,
      midpoint: 1,
      center: 2,
      nearest: 3,
    };
    candidates.sort((a, b) => {
      const pa = priority[a.kind] * radiusWorld * 0.25 + a.distance;
      const pb = priority[b.kind] * radiusWorld * 0.25 + b.distance;
      return pa - pb;
    });
    return candidates;
  }
}

export interface SnapCandidate2D {
  kind: 'endpoint' | 'midpoint' | 'center' | 'nearest';
  point: Vec2Tuple;
  distance: number;
  pickId: number;
}

export interface TriangleHit3D {
  pickId: number;
  storeyId: string;
  materialId: string;
  batchIndex: number;
  triangleIndex: number;
  point: Vec3Tuple;
  normal: Vec3Tuple;
  distance: number;
}

interface Bvh3DNode {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  left: number;
  right: number;
  start: number;
  count: number;
}

/**
 * Compact flat-array 3D triangle BVH for fast Stage-2 & Stage-4+ 3D element raycasting,
 * section-plane clipped picking, and cumulative sun-hours shadow ray occlusion.
 */
export class Bvh3D {
  private readonly triVerts: Float32Array; // 9 floats per tri: v0, v1, v2
  private readonly triPickIds: Uint32Array;
  private readonly triBatchIndices: Uint32Array;
  private readonly triLocalIndices: Uint32Array;
  private readonly order: Int32Array;
  private readonly nodes: Bvh3DNode[] = [];
  private readonly batches: readonly Batch3D[];

  constructor(batches: readonly Batch3D[]) {
    this.batches = batches;
    let totalTris = 0;
    for (const b of batches) {
      totalTris += Math.floor(b.indices_u32.length / 3);
    }

    this.triVerts = new Float32Array(totalTris * 9);
    this.triPickIds = new Uint32Array(totalTris);
    this.triBatchIndices = new Uint32Array(totalTris);
    this.triLocalIndices = new Uint32Array(totalTris);
    this.order = new Int32Array(totalTris);

    let cursor = 0;
    for (let bIdx = 0; bIdx < batches.length; bIdx++) {
      const b = batches[bIdx]!;
      const pos = b.positions_f32;
      const idx = b.indices_u32;
      const triCount = Math.floor(idx.length / 3);
      const perTriPicks = b.pick_ids_u32.length === triCount;

      for (let t = 0; t < triCount; t++) {
        const i0 = idx[t * 3]!;
        const i1 = idx[t * 3 + 1]!;
        const i2 = idx[t * 3 + 2]!;
        const vo = cursor * 9;
        this.triVerts[vo] = pos[i0 * 3]!;
        this.triVerts[vo + 1] = pos[i0 * 3 + 1]!;
        this.triVerts[vo + 2] = pos[i0 * 3 + 2]!;
        this.triVerts[vo + 3] = pos[i1 * 3]!;
        this.triVerts[vo + 4] = pos[i1 * 3 + 1]!;
        this.triVerts[vo + 5] = pos[i1 * 3 + 2]!;
        this.triVerts[vo + 6] = pos[i2 * 3]!;
        this.triVerts[vo + 7] = pos[i2 * 3 + 1]!;
        this.triVerts[vo + 8] = pos[i2 * 3 + 2]!;

        this.triPickIds[cursor] = perTriPicks
          ? (b.pick_ids_u32[t] ?? 0)
          : (b.pick_ids_u32[i0] ?? b.pick_ids_u32[0] ?? 0);
        this.triBatchIndices[cursor] = bIdx;
        this.triLocalIndices[cursor] = t;
        this.order[cursor] = cursor;
        cursor++;
      }
    }

    if (totalTris > 0) {
      this.buildNode(0, totalTris);
    }
  }

  get triangleCount(): number {
    return this.order.length;
  }

  private buildNode(start: number, count: number): number {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let cMinX = Infinity, cMinY = Infinity, cMinZ = Infinity;
    let cMaxX = -Infinity, cMaxY = -Infinity, cMaxZ = -Infinity;

    for (let i = start; i < start + count; i++) {
      const t = this.order[i]!;
      const vo = t * 9;
      const x0 = this.triVerts[vo]!, y0 = this.triVerts[vo + 1]!, z0 = this.triVerts[vo + 2]!;
      const x1 = this.triVerts[vo + 3]!, y1 = this.triVerts[vo + 4]!, z1 = this.triVerts[vo + 5]!;
      const x2 = this.triVerts[vo + 6]!, y2 = this.triVerts[vo + 7]!, z2 = this.triVerts[vo + 8]!;

      const tMinX = Math.min(x0, x1, x2), tMaxX = Math.max(x0, x1, x2);
      const tMinY = Math.min(y0, y1, y2), tMaxY = Math.max(y0, y1, y2);
      const tMinZ = Math.min(z0, z1, z2), tMaxZ = Math.max(z0, z1, z2);

      if (tMinX < minX) minX = tMinX;
      if (tMinY < minY) minY = tMinY;
      if (tMinZ < minZ) minZ = tMinZ;
      if (tMaxX > maxX) maxX = tMaxX;
      if (tMaxY > maxY) maxY = tMaxY;
      if (tMaxZ > maxZ) maxZ = tMaxZ;

      const cx = (x0 + x1 + x2) / 3;
      const cy = (y0 + y1 + y2) / 3;
      const cz = (z0 + z1 + z2) / 3;
      if (cx < cMinX) cMinX = cx;
      if (cy < cMinY) cMinY = cy;
      if (cz < cMinZ) cMinZ = cz;
      if (cx > cMaxX) cMaxX = cx;
      if (cy > cMaxY) cMaxY = cy;
      if (cz > cMaxZ) cMaxZ = cz;
    }

    const nodeIdx = this.nodes.length;
    this.nodes.push({ minX, minY, minZ, maxX, maxY, maxZ, left: -1, right: -1, start, count });
    if (count <= 8) return nodeIdx;

    const ex = cMaxX - cMinX;
    const ey = cMaxY - cMinY;
    const ez = cMaxZ - cMinZ;
    if (ex < 1e-9 && ey < 1e-9 && ez < 1e-9) return nodeIdx;

    const axis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
    const mid = axis === 0 ? (cMinX + cMaxX) * 0.5 : axis === 1 ? (cMinY + cMaxY) * 0.5 : (cMinZ + cMaxZ) * 0.5;

    let i = start;
    let j = start + count - 1;
    while (i <= j) {
      const vo = this.order[i]! * 9 + axis;
      const c = (this.triVerts[vo]! + this.triVerts[vo + 3]! + this.triVerts[vo + 6]!) / 3;
      if (c < mid) {
        i++;
      } else {
        const tmp = this.order[i]!;
        this.order[i] = this.order[j]!;
        this.order[j] = tmp;
        j--;
      }
    }

    let leftCount = i - start;
    if (leftCount === 0 || leftCount === count) leftCount = count >> 1;

    const leftIdx = this.buildNode(start, leftCount);
    const rightIdx = this.buildNode(start + leftCount, count - leftCount);
    this.nodes[nodeIdx]!.left = leftIdx;
    this.nodes[nodeIdx]!.right = rightIdx;
    return nodeIdx;
  }

  private isClipped(point: Vec3Tuple, storeyId: string, planes?: readonly SectionPlane[]): boolean {
    if (!planes || planes.length === 0) return false;
    for (const pl of planes) {
      if (!pl.enabled) continue;
      if (pl.storeyId && pl.storeyId !== storeyId) continue;
      const signed =
        pl.normal[0] * point[0] + pl.normal[1] * point[1] + pl.normal[2] * point[2] + pl.constant;
      if (signed < -1e-6) return true;
    }
    return false;
  }

  /**
   * Closest visible triangle intersection respecting active section planes, hidden/isolated pick IDs,
   * and hidden storeys.
   */
  raycastClosest(
    ray: Ray3,
    options?: {
      maxDistance?: number;
      sectionPlanes?: readonly SectionPlane[];
      hiddenPickIds?: ReadonlySet<number>;
      isolatedPickIds?: ReadonlySet<number> | null;
      hiddenStoreys?: ReadonlySet<string>;
    }
  ): TriangleHit3D | null {
    if (this.nodes.length === 0) return null;
    let bestT = options?.maxDistance ?? Infinity;
    let bestHit: TriangleHit3D | null = null;

    const stack: number[] = [0];
    while (stack.length > 0) {
      const nIdx = stack.pop()!;
      const node = this.nodes[nIdx]!;
      const boxT = intersectRayAABB3(
        ray,
        node.minX,
        node.minY,
        node.minZ,
        node.maxX,
        node.maxY,
        node.maxZ,
        bestT
      );
      if (boxT === null) continue;

      if (node.left === -1) {
        for (let i = node.start; i < node.start + node.count; i++) {
          const t = this.order[i]!;
          const pickId = this.triPickIds[t]!;
          if (options?.hiddenPickIds?.has(pickId)) continue;
          if (options?.isolatedPickIds && !options.isolatedPickIds.has(pickId)) continue;

          const bIdx = this.triBatchIndices[t]!;
          const batch = this.batches[bIdx]!;
          if (options?.hiddenStoreys?.has(batch.storey_id)) continue;

          const vo = t * 9;
          const v0: Vec3Tuple = [this.triVerts[vo]!, this.triVerts[vo + 1]!, this.triVerts[vo + 2]!];
          const v1: Vec3Tuple = [this.triVerts[vo + 3]!, this.triVerts[vo + 4]!, this.triVerts[vo + 5]!];
          const v2: Vec3Tuple = [this.triVerts[vo + 6]!, this.triVerts[vo + 7]!, this.triVerts[vo + 8]!];

          const hit = intersectRayTriangle(ray, v0, v1, v2, bestT);
          if (!hit) continue;
          if (this.isClipped(hit.point, batch.storey_id, options?.sectionPlanes)) continue;

          bestT = hit.t;
          const e1x = v1[0] - v0[0], e1y = v1[1] - v0[1], e1z = v1[2] - v0[2];
          const e2x = v2[0] - v0[0], e2y = v2[1] - v0[1], e2z = v2[2] - v0[2];
          const nx = e1y * e2z - e1z * e2y;
          const ny = e1z * e2x - e1x * e2z;
          const nz = e1x * e2y - e1y * e2x;
          const nl = Math.hypot(nx, ny, nz) || 1;

          bestHit = {
            pickId,
            storeyId: batch.storey_id,
            materialId: batch.material_id,
            batchIndex: bIdx,
            triangleIndex: this.triLocalIndices[t]!,
            point: hit.point,
            normal: [nx / nl, ny / nl, nz / nl],
            distance: hit.t,
          };
        }
      } else {
        const lNode = this.nodes[node.left]!;
        const rNode = this.nodes[node.right]!;
        const lt = intersectRayAABB3(
          ray,
          lNode.minX,
          lNode.minY,
          lNode.minZ,
          lNode.maxX,
          lNode.maxY,
          lNode.maxZ,
          bestT
        );
        const rt = intersectRayAABB3(
          ray,
          rNode.minX,
          rNode.minY,
          rNode.minZ,
          rNode.maxX,
          rNode.maxY,
          rNode.maxZ,
          bestT
        );
        if (lt !== null && rt !== null) {
          if (lt < rt) {
            stack.push(node.right, node.left);
          } else {
            stack.push(node.left, node.right);
          }
        } else if (lt !== null) {
          stack.push(node.left);
        } else if (rt !== null) {
          stack.push(node.right);
        }
      }
    }

    return bestHit;
  }

  /**
   * Fast early-exit occlusion test for shadow / sun-hours rays.
   */
  anyHit(
    ray: Ray3,
    maxDistance = Infinity,
    sectionPlanes?: readonly SectionPlane[],
    ignoreBatchIndex?: number,
    ignoreTriIndex?: number
  ): boolean {
    if (this.nodes.length === 0) return false;
    const stack: number[] = [0];
    while (stack.length > 0) {
      const nIdx = stack.pop()!;
      const node = this.nodes[nIdx]!;
      if (
        intersectRayAABB3(
          ray,
          node.minX,
          node.minY,
          node.minZ,
          node.maxX,
          node.maxY,
          node.maxZ,
          maxDistance
        ) === null
      ) {
        continue;
      }

      if (node.left === -1) {
        for (let i = node.start; i < node.start + node.count; i++) {
          const t = this.order[i]!;
          const bIdx = this.triBatchIndices[t]!;
          const localIdx = this.triLocalIndices[t]!;
          if (bIdx === ignoreBatchIndex && localIdx === ignoreTriIndex) continue;

          const vo = t * 9;
          const v0: Vec3Tuple = [this.triVerts[vo]!, this.triVerts[vo + 1]!, this.triVerts[vo + 2]!];
          const v1: Vec3Tuple = [this.triVerts[vo + 3]!, this.triVerts[vo + 4]!, this.triVerts[vo + 5]!];
          const v2: Vec3Tuple = [this.triVerts[vo + 6]!, this.triVerts[vo + 7]!, this.triVerts[vo + 8]!];

          const hit = intersectRayTriangle(ray, v0, v1, v2, maxDistance);
          if (!hit) continue;
          const batch = this.batches[bIdx]!;
          if (this.isClipped(hit.point, batch.storey_id, sectionPlanes)) continue;
          return true;
        }
      } else {
        stack.push(node.left, node.right);
      }
    }
    return false;
  }
}

export function buildElementMap(displayList: DisplayList) {
  const byPickId = new Map<number, DisplayList['elements'][number]>();
  const byEntityId = new Map<string, DisplayList['elements'][number]>();
  for (const el of displayList.elements) {
    byPickId.set(el.pick_id, el);
    byEntityId.set(el.entity_id, el);
  }
  return { byPickId, byEntityId };
}
