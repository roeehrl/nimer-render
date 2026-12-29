import { describe, expect, it } from 'vitest';
import {
  type ArcPrimitive2D,
  buildOverlayCompareBatches2D,
  CameraController,
  computeSwipeScissorRects,
  type DisplayList,
  evaluateArcCoverage2D,
  evaluateProceduralHatch2D,
  expandComplexLinetypeMarkers,
  expandShxStrokeGlyphsToBatch,
  linkSideBySideCameras,
  Mat4,
  Picker2D,
  sortBatchesByDrawOrder,
  tessellateThickPolyline2D,
  ViewerEngine,
} from '../src/index.js';

describe('2D CAD Render Passes, Analytical Curves, Fast BVH Picking & RTL Non-Mirroring', () => {
  it('never mirrors 2D drawings or 3D models even when mounted inside an RTL Hebrew page', () => {
    const attrs = new Map<string, string>();
    const fakeCanvas = {
      style: { direction: 'rtl' },
      setAttribute: (k: string, v: string) => attrs.set(k, v),
    } as unknown as HTMLCanvasElement;

    const viewer = new ViewerEngine({
      canvas: fakeCanvas,
      initialCamera: { mode: '2d', target: [0, 0, 0], orthoHeight: 20 },
    });
    viewer.resize(1000, 500);

    // Canvas forces physical LTR coordinate frame
    expect(attrs.get('dir')).toBe('ltr');
    expect(fakeCanvas.style.direction).toBe('ltr');

    // +X world coordinate always projects to the right of center (> 500px), +Y above center (< 250px)
    const originScreen = viewer.camera.worldToScreen([0, 0, 0]);
    const eastScreen = viewer.camera.worldToScreen([5, 0, 0]);
    const northScreen = viewer.camera.worldToScreen([0, 5, 0]);
    expect(originScreen.x).toBeCloseTo(500, 3);
    expect(originScreen.y).toBeCloseTo(250, 3);
    expect(eastScreen.x).toBeGreaterThan(originScreen.x);
    expect(northScreen.y).toBeLessThan(originScreen.y);

    // 3D view matrix rotation determinant is strictly +1 (right-handed, never mirrored)
    const cam3d = new CameraController({
      mode: '3d',
      position: [15, -15, 12],
      target: [0, 0, 0],
      up: [0, 0, 1],
    });
    expect(Mat4.determinant3x3(cam3d.getViewMatrix())).toBeCloseTo(1.0, 5);
    viewer.dispose();
  });

  it('evaluates analytical GPU arcs & rotated ellipses smoothly at 1,000,000x zoom without facet aliasing', () => {
    const doorSwingArc: ArcPrimitive2D = {
      center: [10, 20],
      radius_x: 0.9,
      radius_y: 0.9,
      rotation_rad: 0,
      start_angle_rad: 0,
      end_angle_rad: Math.PI * 0.5,
      stroke_width: 2.0,
      world_space_width: false,
      color_rgba: [0, 0, 0, 1],
      pick_id: 7,
    };

    // Extreme 1,000,000x zoom: 1 pixel = 1e-6 metres!
    // If an arc were faceted into 32 chords, chord sagitta error = R*(1 - cos(pi/64)) = 0.00108 m = 1,080 pixels off!
    // With our analytical implicit evaluator, the point at 45 degrees (pi/4) has exact distance = 0 -> coverage = 1.0!
    const wupp = 1e-6;
    const midAngle = Math.PI * 0.25;
    const exactArcX = 10 + 0.9 * Math.cos(midAngle);
    const exactArcY = 20 + 0.9 * Math.sin(midAngle);

    const onCurveAlpha = evaluateArcCoverage2D(exactArcX, exactArcY, doorSwingArc, wupp);
    expect(onCurveAlpha).toBeCloseTo(1.0, 5);

    // 5 pixels away from exact analytical radius -> coverage drops cleanly to 0
    const offCurveAlpha = evaluateArcCoverage2D(
      10 + (0.9 + 5 * wupp) * Math.cos(midAngle),
      20 + (0.9 + 5 * wupp) * Math.sin(midAngle),
      doorSwingArc,
      wupp
    );
    expect(offCurveAlpha).toBe(0);

    // Outside sweep angle (e.g. 180 deg) -> coverage is 0
    expect(evaluateArcCoverage2D(10 - 0.9, 20, doorSwingArc, wupp)).toBe(0);
  });

  it('tessellates thick polylines with miter and bevel joins and expands complex text linetypes', () => {
    const lCorner: [number, number][] = [
      [0, 0],
      [5, 0],
      [5, 5],
    ];
    const mitered = tessellateThickPolyline2D(lCorner, {
      strokeWidth: 0.4,
      joinStyle: 'miter',
      miterLimit: 4.0,
      color: [0.1, 0.1, 0.1, 1],
      pickId: 55,
    });
    const beveled = tessellateThickPolyline2D(lCorner, {
      strokeWidth: 0.4,
      joinStyle: 'bevel',
      color: [0.1, 0.1, 0.1, 1],
      pickId: 55,
    });

    // Mitered 90-deg corner has 2 segment quads (4 tris) + bevel wedge (1 tri) + miter tip (1 tri) = 6 tris
    expect(mitered.trianglesXY.length / 6).toBe(6);
    expect(beveled.trianglesXY.length / 6).toBe(5);

    const markers = expandComplexLinetypeMarkers(
      [
        [0, 0],
        [10, 0],
      ],
      {
        periodWorld: 3.0,
        textCodepoints: [0x05d2, 0x05d6], // "גז"
        glyphAdvanceWorld: 0.25,
        glyphSizeWorld: 0.3,
        color: [0, 0, 0, 1],
        pickId: 88,
      }
    );
    expect(markers.length).toBe(6); // 3 placements * 2 Hebrew letters
  });

  it('evaluates procedural architectural hatches, CAD draw-order wipeout sorting, and SHX stroke glyphs', () => {
    const concreteCov = evaluateProceduralHatch2D(
      0.0,
      0.0,
      {
        pattern: 'concrete',
        angle_rad: 0,
        spacing: 0.2,
        line_width: 0.02,
        color_rgba: [0.3, 0.3, 0.3, 1],
      },
      0.005
    );
    expect(concreteCov).toBeGreaterThanOrEqual(0);
    expect(concreteCov).toBeLessThanOrEqual(1);

    const sorted = sortBatchesByDrawOrder([
      {
        layer_id: 'TEXT_ON_TOP',
        style: 's',
        draw_order: 30,
        lines_xy: new Float32Array(0),
        line_colors: new Float32Array(0),
        line_widths: new Float32Array(0),
        dash_params: new Float32Array(0),
        arcs: [],
        triangles_xy: new Float32Array(0),
        triangle_colors: new Float32Array(0),
        glyphs: [],
        pick_ids: new Uint32Array(0),
      },
      {
        layer_id: 'BASE_WALLS',
        style: 's',
        draw_order: 10,
        lines_xy: new Float32Array(0),
        line_colors: new Float32Array(0),
        line_widths: new Float32Array(0),
        dash_params: new Float32Array(0),
        arcs: [],
        triangles_xy: new Float32Array(0),
        triangle_colors: new Float32Array(0),
        glyphs: [],
        pick_ids: new Uint32Array(0),
      },
      {
        layer_id: 'WIPEOUT_MASK',
        style: 'wipeout',
        draw_order: 20,
        is_wipeout: true,
        lines_xy: new Float32Array(0),
        line_colors: new Float32Array(0),
        line_widths: new Float32Array(0),
        dash_params: new Float32Array(0),
        arcs: [],
        triangles_xy: new Float32Array([0, 0, 1, 0, 1, 1]),
        triangle_colors: new Float32Array(0),
        glyphs: [],
        pick_ids: new Uint32Array([999]),
      },
    ]);
    expect(sorted.map((b) => b.layer_id)).toEqual(['BASE_WALLS', 'WIPEOUT_MASK', 'TEXT_ON_TOP']);

    const shxBatch = expandShxStrokeGlyphsToBatch([
      {
        origin: [5, 10],
        size: [0.5, 0.8],
        rotation_rad: 0,
        uv_rect: [0, 0, 1, 1],
        color_rgba: [0, 0, 0, 1],
        stroke_outline: new Float32Array([0, 0, 1, 0, 1, 0, 1, 1]),
        pick_id: 301,
      },
    ]);
    expect(shxBatch.lines_xy.length).toBe(8); // 2 stroke segments
    expect(shxBatch.pick_ids[0]).toBe(301);
  });

  it('performs sub-4ms BVH point picking & window/crossing marquee selection on 25,000 CAD segments', () => {
    const count = 25_000;
    const lines = new Float32Array(count * 4);
    const colors = new Float32Array(count * 4);
    const widths = new Float32Array(count);
    const dashes = new Float32Array(count * 4);
    const picks = new Uint32Array(count);
    const elements = [];

    for (let i = 0; i < count; i++) {
      const gx = (i % 250) * 2.0;
      const gy = Math.floor(i / 250) * 2.0;
      lines[i * 4] = gx;
      lines[i * 4 + 1] = gy;
      lines[i * 4 + 2] = gx + 1.2;
      lines[i * 4 + 3] = gy;
      widths[i] = 1;
      picks[i] = i + 1;
      if (i === 12345) {
        elements.push({
          pick_id: i + 1,
          entity_id: 'target-line-12345',
          label: 'L12345',
          kind: 'line',
          storey_id: null,
          bbox: { min: [gx, gy, 0] as [number, number, number], max: [gx + 1.2, gy, 0] as [number, number, number] },
          source: 'drawing' as const,
          locked: false,
        });
      }
    }

    const dl: DisplayList = {
      version_hash: 'bench',
      bounds: { min: [0, 0, 0], max: [500, 200, 0] },
      batches_2d: [
        {
          layer_id: '0',
          style: 'continuous',
          lines_xy: lines,
          line_colors: colors,
          line_widths: widths,
          dash_params: dashes,
          arcs: [],
          triangles_xy: new Float32Array(0),
          triangle_colors: new Float32Array(0),
          glyphs: [],
          pick_ids: picks,
        },
      ],
      batches_3d: [],
      elements,
    };

    const picker = new Picker2D(dl);
    const targetX = (12345 % 250) * 2.0 + 0.6;
    const targetY = Math.floor(12345 / 250) * 2.0;

    const t0 = performance.now();
    const hit = picker.pickWorldPoint(targetX, targetY + 0.02, 0.1);
    const elapsedMs = performance.now() - t0;

    expect(hit?.pickId).toBe(12346);
    expect(hit?.entityId).toBe('target-line-12345');
    expect(elapsedMs).toBeLessThan(4.0);

    // CAD Window (left->right) vs Crossing (right->left) selection
    const cam = new CameraController({ mode: '2d', target: [5, 5, 0], orthoHeight: 20 });
    cam.setViewport(800, 800);
    // Segment at i=0 goes from (0,0) to (1.2,0). Let's drag a box from x=0.5 to x=2.0, y=-1 to y=1:
    // Segment (0,0)->(1.2,0) partially overlaps [0.5..2.0], so Window excludes it while Crossing includes it!
    const sLeft = cam.worldToScreen([0.5, 1, 0]);
    const sRight = cam.worldToScreen([1.8, -1, 0]);

    const winSel = picker.selectScreenMarquee([sLeft.x, sLeft.y], [sRight.x, sRight.y], cam);
    expect(winSel.mode).toBe('window');
    expect(winSel.pickIds).not.toContain(1);

    const crossSel = picker.selectScreenMarquee([sRight.x, sLeft.y], [sLeft.x, sRight.y], cam);
    expect(crossSel.mode).toBe('crossing');
    expect(crossSel.pickIds).toContain(1);
  });

  it('supports swipe scissor, dashed-blue ghost overlay compare, and linked side-by-side cameras', () => {
    const rects = computeSwipeScissorRects(1000, 600, {
      swipePosition: 0.4,
      swipeAxis: 'vertical',
    });
    expect(rects.before.width).toBe(400);
    expect(rects.after.x).toBe(400);
    expect(rects.after.width).toBe(600);

    const makeList = (entityId: string, x1: number): DisplayList => ({
      version_hash: entityId,
      bounds: { min: [0, 0, 0], max: [10, 10, 0] },
      batches_2d: [
        {
          layer_id: 'WALL',
          style: 'solid',
          lines_xy: new Float32Array([0, 0, x1, 0]),
          line_colors: new Float32Array([0, 0, 0, 1]),
          line_widths: new Float32Array([2]),
          dash_params: new Float32Array(4),
          arcs: [],
          triangles_xy: new Float32Array(0),
          triangle_colors: new Float32Array(0),
          glyphs: [],
          pick_ids: new Uint32Array([1]),
        },
      ],
      batches_3d: [],
      elements: [
        {
          pick_id: 1,
          entity_id: entityId,
          label: 'W1',
          kind: 'wall',
          storey_id: null,
          bbox: { min: [0, 0, 0], max: [x1, 0, 0] },
          source: 'drawing',
          locked: false,
        },
      ],
    });

    const before = makeList('w1', 4.0);
    const after = makeList('w1', 4.2);
    const overlay = buildOverlayCompareBatches2D(before, after, {
      mode: 'overlay',
      swipePosition: 0.5,
      swipeAxis: 'vertical',
      beforeGhostColor: [0.145, 0.388, 0.922, 0.72],
      afterHighlightColor: [0.059, 0.463, 0.431, 1.0],
      changedEntityIds: new Set(['w1']),
    });

    // Ghost batch uses dashed pattern and blue tint
    expect(overlay.ghostBatches[0]!.dash_params[0]).toBeGreaterThan(0);
    expect(overlay.ghostBatches[0]!.line_colors[2]).toBeCloseTo(0.922, 2);
    // After batch highlights modified wall W1 with thicker stroke
    expect(overlay.afterBatches[0]!.line_widths[0]).toBeGreaterThan(2.0);

    const camA = new CameraController({ mode: '2d', target: [0, 0, 0], orthoHeight: 10 });
    const camB = new CameraController({ mode: '2d', target: [99, 99, 0], orthoHeight: 50 });
    const unlink = linkSideBySideCameras(camA, camB);
    expect(camB.getState().target).toEqual([0, 0, 0]);

    camA.panByPixels(100, -50);
    expect(camB.getState().target).toEqual(camA.getState().target);
    unlink();
  });
});
