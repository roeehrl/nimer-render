import type { Batch2D, CompareConfig, DisplayList, Vec4Tuple } from '../types.js';
import type { CameraController } from '../camera.js';

export const DEFAULT_BEFORE_GHOST_BLUE: Vec4Tuple = [0.145, 0.388, 0.922, 0.72]; // #2563EB dashed ghost
export const DEFAULT_AFTER_SOLID_HIGHLIGHT: Vec4Tuple = [0.059, 0.463, 0.431, 1.0]; // #0F766E crisp corrected

export interface ScissorRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Computes un-mirrored scissor rectangles (in physical canvas pixels from top-left)
 * for `before` and `after` passes in `swipe` compare mode.
 */
export function computeSwipeScissorRects(
  viewportWidth: number,
  viewportHeight: number,
  config: Pick<CompareConfig, 'swipePosition' | 'swipeAxis'>
): { before: ScissorRect; after: ScissorRect; dividerPx: number } {
  const t = Math.max(0, Math.min(1, config.swipePosition));
  if (config.swipeAxis === 'horizontal') {
    const splitY = Math.round(viewportHeight * t);
    return {
      before: { x: 0, y: 0, width: viewportWidth, height: splitY },
      after: { x: 0, y: splitY, width: viewportWidth, height: Math.max(0, viewportHeight - splitY) },
      dividerPx: splitY,
    };
  }
  const splitX = Math.round(viewportWidth * t);
  return {
    before: { x: 0, y: 0, width: splitX, height: viewportHeight },
    after: { x: splitX, y: 0, width: Math.max(0, viewportWidth - splitX), height: viewportHeight },
    dividerPx: splitX,
  };
}

/**
 * Builds the `overlay` compare display batches (DESIGN.md §11 & prompt §2):
 * - Original (`before`) entities appear as a **dashed blue ghost** (`beforeGhostColor`, dashed pattern).
 * - Current (`after`) corrected entities appear **solid** on top, with changed elements tinted or emphasized.
 */
export function buildOverlayCompareBatches2D(
  beforeList: DisplayList,
  afterList: DisplayList,
  config: CompareConfig,
  dashLengthWorld = 0.25,
  gapLengthWorld = 0.15
): {
  ghostBatches: Batch2D[];
  afterBatches: Batch2D[];
  diffSummary: { removedEntityIds: string[]; addedEntityIds: string[]; commonEntityIds: string[] };
} {
  const beforePickToEntity = new Map<number, string>();
  const beforeEntities = new Set<string>();
  for (const el of beforeList.elements) {
    beforePickToEntity.set(el.pick_id, el.entity_id);
    beforeEntities.add(el.entity_id);
  }

  const afterPickToEntity = new Map<number, string>();
  const afterEntities = new Set<string>();
  for (const el of afterList.elements) {
    afterPickToEntity.set(el.pick_id, el.entity_id);
    afterEntities.add(el.entity_id);
  }

  const removedEntityIds: string[] = [];
  const commonEntityIds: string[] = [];
  for (const id of beforeEntities) {
    if (afterEntities.has(id)) commonEntityIds.push(id);
    else removedEntityIds.push(id);
  }
  const addedEntityIds: string[] = [];
  for (const id of afterEntities) {
    if (!beforeEntities.has(id)) addedEntityIds.push(id);
  }

  const changedSet = config.changedEntityIds;
  const ghostColor = config.beforeGhostColor ?? DEFAULT_BEFORE_GHOST_BLUE;
  const afterHighlight = config.afterHighlightColor ?? DEFAULT_AFTER_SOLID_HIGHLIGHT;

  const ghostBatches: Batch2D[] = beforeList.batches_2d
    .filter((b) => !b.is_wipeout)
    .map((b, idx) => {
      const segCount = Math.floor(b.lines_xy.length / 4);
      const colors = new Float32Array(segCount * 4);
      const dashes = new Float32Array(segCount * 4);

      for (let i = 0; i < segCount; i++) {
        const pid = b.pick_ids[i] ?? 0;
        const entId = beforePickToEntity.get(pid);
        const isDiff =
          !changedSet ||
          (entId !== undefined && (changedSet.has(entId) || !afterEntities.has(entId)));
        const alpha = isDiff ? ghostColor[3] : ghostColor[3] * 0.28;
        colors[i * 4] = ghostColor[0];
        colors[i * 4 + 1] = ghostColor[1];
        colors[i * 4 + 2] = ghostColor[2];
        colors[i * 4 + 3] = alpha;

        dashes[i * 4] = dashLengthWorld;
        dashes[i * 4 + 1] = gapLengthWorld;
        dashes[i * 4 + 2] = 0;
        dashes[i * 4 + 3] = 1;
      }

      const ghostArcs = b.arcs.map((a) => ({
        ...a,
        color_rgba: [...ghostColor] as Vec4Tuple,
        dash_length: dashLengthWorld,
        gap_length: gapLengthWorld,
        pick_id: 0,
      }));

      return {
        ...b,
        batch_id: `compare_ghost_${idx}_${b.layer_id}`,
        style: 'compare_before_ghost',
        draw_order: -10000 + (b.draw_order ?? idx),
        line_colors: colors,
        dash_params: dashes,
        arcs: ghostArcs,
        triangles_xy: new Float32Array(0),
        triangle_colors: new Float32Array(0),
        pick_ids: new Uint32Array(segCount), // ghost is non-interactive reference
      };
    });

  const afterBatches: Batch2D[] = afterList.batches_2d.map((b, idx) => {
    if (!changedSet && addedEntityIds.length === 0) {
      return b;
    }
    const segCount = Math.floor(b.lines_xy.length / 4);
    const colors = new Float32Array(b.line_colors);
    const widths = new Float32Array(b.line_widths);
    for (let i = 0; i < segCount; i++) {
      const pid = b.pick_ids[i] ?? 0;
      const entId = afterPickToEntity.get(pid);
      const isModifiedOrAdded =
        entId !== undefined && ((changedSet?.has(entId) ?? false) || !beforeEntities.has(entId));
      if (isModifiedOrAdded) {
        colors[i * 4] = afterHighlight[0];
        colors[i * 4 + 1] = afterHighlight[1];
        colors[i * 4 + 2] = afterHighlight[2];
        colors[i * 4 + 3] = afterHighlight[3];
        widths[i] = Math.max((widths[i] ?? 1) * 1.35, 2.0);
      }
    }
    return {
      ...b,
      batch_id: b.batch_id ?? `compare_after_${idx}_${b.layer_id}`,
      line_colors: colors,
      line_widths: widths,
    };
  });

  return {
    ghostBatches,
    afterBatches,
    diffSummary: { removedEntityIds, addedEntityIds, commonEntityIds },
  };
}

/**
 * Links two `CameraController` instances for `side_by_side` compare mode so panning/zooming/orbiting
 * either side keeps both views synchronized identically.
 */
export function linkSideBySideCameras(
  primaryCamera: CameraController,
  secondaryCamera: CameraController
): () => void {
  return primaryCamera.linkWith(secondaryCamera);
}
