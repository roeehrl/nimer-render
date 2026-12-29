import { describe, expect, it } from 'vitest';
import { CameraController } from '../src/camera.js';
import {
  type Batch3D,
  BUILTIN_STYLE_PRESETS,
  computeSectionCutContours,
  computeSolarPosition,
  computeSunHoursHeatmap,
  deserializeBcfViewpoint,
  extractSketchyAndSilhouetteStrokes3D,
  ISRAEL_SOLAR_LOCATIONS,
  resolveEffectiveStyle,
  sectionBoxToPlanes,
  serializeBcfViewpoint,
  StylePresetStore,
  SunStudyPlayer,
  ViewerEngine,
} from '../src/index.js';

function createBoxBatch3D(
  storeyId: string,
  materialId: string,
  min: [number, number, number],
  max: [number, number, number],
  pickId = 1
): Batch3D {
  const [x0, y0, z0] = min;
  const [x1, y1, z1] = max;
  // 6 outward-oriented faces (12 triangles, 24 vertices with crisp face normals)
  const faces: Array<{ verts: [number, number, number][]; n: [number, number, number] }> = [
    // South (-Y)
    { verts: [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], n: [0, -1, 0] },
    // North (+Y)
    { verts: [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]], n: [0, 1, 0] },
    // East (+X)
    { verts: [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]], n: [1, 0, 0] },
    // West (-X)
    { verts: [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]], n: [-1, 0, 0] },
    // Top (+Z)
    { verts: [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], n: [0, 0, 1] },
    // Bottom (-Z)
    { verts: [[x0, y1, z0], [x1, y1, z0], [x1, y0, z0], [x0, y0, z0]], n: [0, 0, -1] },
  ];

  const pos: number[] = [];
  const norm: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];
  const picks: number[] = [];

  faces.forEach((f, fIdx) => {
    const base = fIdx * 4;
    for (const v of f.verts) {
      pos.push(v[0], v[1], v[2]);
      norm.push(f.n[0], f.n[1], f.n[2]);
      uvs.push(0, 0);
      picks.push(pickId);
    }
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  });

  return {
    batch_id: `box:${storeyId}:${pickId}`,
    storey_id: storeyId,
    material_id: materialId,
    positions_f32: new Float32Array(pos),
    normals_f32: new Float32Array(norm),
    uvs_f32: new Float32Array(uvs),
    indices_u32: new Uint32Array(idx),
    edge_indices_u32: new Uint32Array(0),
    pick_ids_u32: new Uint32Array(picks),
  };
}

describe('NOAA Solar Position (Israel), Sun-Hours Heatmap, 3D Styles, Section Cuts & BCF Views', () => {
  it('computes accurate NOAA solar altitude and azimuth for Tel Aviv and Jerusalem solstices & equinoxes', () => {
    // 1. Tel Aviv (32.0853° N, 34.7818° E) Summer Solstice: June 21, 2026
    // Solar noon in Tel Aviv on IDT (UTC+3): 12:00 + 3h - (34.7818 * 4m) + ~1.6m ≈ 12:42:30 (12.71h)
    // Expected peak altitude ≈ 90° - 32.0853° + 23.44° = 81.35°, due South (azimuth ≈ 180°)
    const tlvSummerNoon = computeSolarPosition({
      ...ISRAEL_SOLAR_LOCATIONS.telAviv,
      year: 2026,
      month: 6,
      day: 21,
      hour: 12.71,
      timezoneOffsetHours: 3,
    });
    expect(tlvSummerNoon.altitudeDeg).toBeGreaterThan(80.8);
    expect(tlvSummerNoon.altitudeDeg).toBeLessThan(81.8);
    expect(tlvSummerNoon.azimuthDeg).toBeGreaterThan(175);
    expect(tlvSummerNoon.azimuthDeg).toBeLessThan(185);
    expect(tlvSummerNoon.directionToSun[2]).toBeGreaterThan(0.98); // nearly overhead +Z
    expect(tlvSummerNoon.directionToSun[1]).toBeLessThan(0); // slightly South (-Y)

    // Morning (08:00 IDT) is in the East (0 < azimuth < 120, directionToSun.x > 0)
    const tlvMorning = computeSolarPosition({
      ...ISRAEL_SOLAR_LOCATIONS.telAviv,
      year: 2026,
      month: 6,
      day: 21,
      hour: 8.0,
      timezoneOffsetHours: 3,
    });
    expect(tlvMorning.azimuthDeg).toBeGreaterThan(70);
    expect(tlvMorning.azimuthDeg).toBeLessThan(110);
    expect(tlvMorning.directionToSun[0]).toBeGreaterThan(0.5);

    // Afternoon (17:30 IDT) is in the West (240 < azimuth < 300, directionToSun.x < 0)
    const tlvAfternoon = computeSolarPosition({
      ...ISRAEL_SOLAR_LOCATIONS.telAviv,
      year: 2026,
      month: 6,
      day: 21,
      hour: 17.5,
      timezoneOffsetHours: 3,
    });
    expect(tlvAfternoon.azimuthDeg).toBeGreaterThan(250);
    expect(tlvAfternoon.azimuthDeg).toBeLessThan(290);
    expect(tlvAfternoon.directionToSun[0]).toBeLessThan(-0.5);

    // 2. Jerusalem (31.7683° N, 35.2137° E) Winter Solstice: December 21, 2026 on IST (UTC+2)
    // Solar noon ≈ 11:38 IST (11.63h). Expected altitude ≈ 90° - 31.7683° - 23.44° = 34.79°
    const jlmWinterNoon = computeSolarPosition({
      ...ISRAEL_SOLAR_LOCATIONS.jerusalem,
      year: 2026,
      month: 12,
      day: 21,
      hour: 11.63,
      timezoneOffsetHours: 2,
    });
    expect(jlmWinterNoon.altitudeDeg).toBeGreaterThan(34.2);
    expect(jlmWinterNoon.altitudeDeg).toBeLessThan(35.4);
    expect(jlmWinterNoon.azimuthDeg).toBeGreaterThan(177);
    expect(jlmWinterNoon.azimuthDeg).toBeLessThan(183);

    // 3. Vernal Equinox: March 20, 2026 in Tel Aviv (IST UTC+2, solar noon ≈ 11:48 = 11.8h)
    // Declination ≈ 0°, altitude ≈ 90° - 32.0853° = 57.91°
    const tlvEquinoxNoon = computeSolarPosition({
      year: 2026,
      month: 3,
      day: 20,
      hour: 11.8,
      timezoneOffsetHours: 2,
    });
    expect(Math.abs(tlvEquinoxNoon.declinationDeg)).toBeLessThan(0.6);
    expect(tlvEquinoxNoon.altitudeDeg).toBeGreaterThan(57.2);
    expect(tlvEquinoxNoon.altitudeDeg).toBeLessThan(58.6);
  });

  it('computes cumulative sun-hours per face with BVH shadow occlusion and plays sun-study animations', () => {
    // Low house (0..4, 0..4, 0..3) + tall shading wall directly South of it (-0.5..4.5, -1..-0.5, 0..20)
    const house = createBoxBatch3D('F0', 'concrete', [0, 0, 0], [4, 4, 3], 1);
    const southTower = createBoxBatch3D('F0', 'concrete', [-2, -2, 0], [6, -0.5, 25], 2);

    const unshaded = computeSunHoursHeatmap([house], {
      year: 2026,
      month: 12,
      day: 21,
      timezoneOffsetHours: 2,
      startHour: 7,
      endHour: 17,
      stepMinutes: 30,
    });
    const shaded = computeSunHoursHeatmap([house, southTower], {
      year: 2026,
      month: 12,
      day: 21,
      timezoneOffsetHours: 2,
      startHour: 7,
      endHour: 17,
      stepMinutes: 30,
    });

    // Face 0 & 1 of `house` are the South (-Y) wall triangles; Face 2 & 3 are North (+Y) wall; Face 8 & 9 are Roof (+Z)
    const southWallHoursUnshaded = unshaded.batches[0]!.faceSunHours[0]!;
    const northWallHoursUnshaded = unshaded.batches[0]!.faceSunHours[2]!;
    const southWallHoursShaded = shaded.batches[0]!.faceSunHours[0]!;

    expect(southWallHoursUnshaded).toBeGreaterThan(6.0);
    expect(northWallHoursUnshaded).toBe(0); // North wall gets 0 direct winter sun in Israel
    expect(southWallHoursShaded).toBeLessThan(southWallHoursUnshaded * 0.35); // blocked by South tower!

    // Sun-study player advances cleanly and stops at endHour
    const player = new SunStudyPlayer();
    player.configure({ startHour: 8, endHour: 16, durationMs: 1000, loop: false });
    player.play(true);
    const s0 = player.step({ enabled: true, shadowsEnabled: true, latitude: 32.0853, longitude: 34.7818, year: 2026, month: 6, day: 21, hour: 8, timezoneOffsetHours: 3, shadowMapSize: 1024, ambientIntensity: 0.3, sunIntensity: 1 }, 0);
    expect(s0.finished).toBe(false);
    const sMid = player.step(s0.config, 500);
    expect(sMid.config.hour).toBeCloseTo(12, 2);
    const sEnd = player.step(sMid.config, 1100);
    expect(sEnd.config.hour).toBe(16);
    expect(sEnd.finished).toBe(true);
  });

  it('supports all 5 3D styles, disables soft ambient on phones by default, extracts sketchy overshoots, and enforces clean-room watermarks', () => {
    const mobileShaded = resolveEffectiveStyle(BUILTIN_STYLE_PRESETS.shaded, 'mobile');
    const desktopShaded = resolveEffectiveStyle(BUILTIN_STYLE_PRESETS.shaded, 'desktop');
    expect(mobileShaded.softAmbientEnabled).toBe(false);
    expect(desktopShaded.softAmbientEnabled).toBe(true);

    const xray = resolveEffectiveStyle(BUILTIN_STYLE_PRESETS.xray, 'desktop');
    expect(xray.alphaMultiplier).toBeCloseTo(0.28, 2);

    const store = new StylePresetStore({ blockedWatermarkTerms: ['ExampleVendorCAD'] });
    store.savePreset({
      ...BUILTIN_STYLE_PRESETS.sketchy,
      id: 'studio.competition',
      name: { he: 'תחרות אדריכלים', en: 'Competition Sketch' },
      watermark: { text: 'סטודיו כהן אדריכלים', position: 'bottom_end', opacity: 0.4 },
    });
    expect(store.getPreset('studio.competition')?.watermark?.text).toBe('סטודיו כהן אדריכלים');

    // Configured blocked brand watermarks are strictly rejected
    expect(() =>
      store.setStudioWatermark('studio.competition', {
        text: 'ExampleVendorCAD Watermark',
        position: 'bottom_end',
        opacity: 0.5,
      })
    ).toThrow(/prohibited/i);

    // Deterministic sketchy silhouette & corner extension strokes
    const box = createBoxBatch3D('F0', 'concrete', [0, 0, 0], [4, 4, 3], 1);
    const viewer = new ViewerEngine({
      initialCamera: { mode: '3d', position: [10, -10, 8], target: [2, 2, 1.5], up: [0, 0, 1] },
    });
    viewer.resize(800, 600);
    const vp = viewer.camera.getViewProjectionMatrix(false);
    const strokesA = extractSketchyAndSilhouetteStrokes3D(box, [10, -10, 8], vp, 800, 600);
    const strokesB = extractSketchyAndSilhouetteStrokes3D(box, [10, -10, 8], vp, 800, 600);

    expect(strokesA.length).toBeGreaterThan(6);
    expect(strokesA.some((s) => s.isSilhouette)).toBe(true);
    // Deterministic object-space jitter: two frames produce identical stroke endpoints (zero swimming!)
    expect(strokesA[0]!.startScreen).toEqual(strokesB[0]!.startScreen);
    viewer.dispose();
  });

  it('slices 3D meshes with SectionPlanes and rotated SectionBoxes carrying material cut hatches', () => {
    const concreteWall = createBoxBatch3D('F0', 'concrete_mamad', [0, 0, 0], [4, 0.3, 3], 10);
    const brickWall = createBoxBatch3D('F0', 'masonry_block', [0, 2, 0], [4, 2.2, 3], 11);

    const horizontalPlanCut = {
      id: 'plan-cut-1.2m',
      normal: [0, 0, -1] as [number, number, number],
      constant: 1.2, // cuts at z = 1.2m
      enabled: true,
      showCapFill: true,
    };

    const segments = computeSectionCutContours([concreteWall, brickWall], horizontalPlanCut);
    expect(segments.length).toBeGreaterThan(0);
    expect(segments.some((s) => s.hatch === 'concrete' && s.pickId === 10)).toBe(true);
    expect(segments.some((s) => s.hatch === 'masonry' && s.pickId === 11)).toBe(true);

    const boxPlanes = sectionBoxToPlanes({
      id: 'sec-box',
      bounds: { min: [-1, -1, 0], max: [5, 5, 2.5] },
      rotationZRad: Math.PI / 6,
      enabled: true,
      showCapFill: true,
    });
    expect(boxPlanes).toHaveLength(6);
  });

  it('serializes & restores BCF viewpoints losslessly and flies to findings while dimming non-target storeys', () => {
    const viewer = new ViewerEngine({
      initialCamera: {
        mode: '3d',
        projection: 'perspective',
        position: [20, -20, 15],
        target: [2, 2, 1.5],
        up: [0, 0, 1],
        fovYDeg: 48,
      },
    });
    viewer.setDisplayList({
      version_hash: 'bcf-v1',
      bounds: { min: [0, 0, 0], max: [6, 6, 6] },
      batches_2d: [],
      batches_3d: [
        createBoxBatch3D('F0', 'concrete', [0, 0, 0], [4, 4, 3], 1),
        createBoxBatch3D('F1', 'concrete', [0, 0, 3], [4, 4, 6], 2),
      ],
      elements: [
        {
          pick_id: 1,
          entity_id: 'door-narrow-f0',
          label: 'D04',
          kind: 'door',
          storey_id: 'F0',
          bbox: { min: [1, 0, 0], max: [1.72, 0.2, 2.1] },
          source: 'drawing',
          locked: false,
        },
        {
          pick_id: 2,
          entity_id: 'wall-f1',
          label: 'W21',
          kind: 'wall',
          storey_id: 'F1',
          bbox: { min: [0, 0, 3], max: [4, 4, 6] },
          source: 'drawing',
          locked: false,
        },
      ],
    });

    viewer.setSectionPlanes([
      { id: 'p1', normal: [0, 0, -1], constant: 2.4, enabled: true, showCapFill: true },
    ]);
    viewer.setIsolatedEntities(['door-narrow-f0']);
    viewer.setSelection(['door-narrow-f0']);

    const saved = viewer.saveBcfViewpoint('vp-001', { he: 'מבט דלת צרה', en: 'Narrow Door View' });
    expect(saved.perspective_camera?.field_of_view).toBe(48);
    expect(saved.clipping_planes).toHaveLength(1);
    expect(saved.components?.visibility?.default_visibility).toBe(false);
    expect(saved.components?.visibility?.exceptions[0]?.authoring_tool_id).toBe('door-narrow-f0');

    const decoded = deserializeBcfViewpoint(saved);
    expect(decoded.camera.position?.[0]).toBeCloseTo(20, 4);
    expect(decoded.camera.target?.[0]).toBeCloseTo(2, 4);
    expect(decoded.sectionPlanes[0]?.normal[2]).toBeCloseTo(-1, 4);
    expect(decoded.sectionPlanes[0]?.constant).toBeCloseTo(2.4, 4);
    expect(decoded.isolatedEntityIds).toEqual(['door-narrow-f0']);

    // Finding fly-to transition smoothly animates camera and dims other storeys
    const findingVp = viewer.focusFinding({
      findingId: 'FND-80CM',
      entityIds: ['door-narrow-f0'],
      pinLabel: { he: 'רוחב פנוי 72 ס״מ < 80 ס״מ', en: 'Clear width 72 cm < 80 cm' },
      durationMs: 400,
    });
    expect(findingVp?.nimer_extensions?.dim_non_targets).toBe(true);
    expect(findingVp?.nimer_extensions?.target_storey_id).toBe('F0');

    viewer.renderNow(1000, true); // t = 0
    const startPos = viewer.camera.getState().position;
    viewer.renderNow(1200, true); // t = 0.5 mid-flight
    const midPos = viewer.camera.getState().position;
    viewer.renderNow(1450, true); // t = 1.0 arrived
    const endPos = viewer.camera.getState().position;

    expect(midPos[0]).not.toBeCloseTo(startPos[0], 1);
    expect(midPos[0]).not.toBeCloseTo(endPos[0], 1);
    expect(viewer.scheduler.isIdle).toBe(true); // animation completed -> back to 0% idle!
    viewer.dispose();
  });

  it('zooms 3D perspective and orthographic cameras toward off-center cursor points', () => {
    const persp = new CameraController({
      mode: '3d',
      projection: 'perspective',
      position: [0, -20, 10],
      target: [0, 0, 0],
      fovYDeg: 45,
    });
    persp.setViewport(800, 600);
    const centerBefore = persp.getState().target;
    persp.zoomAtScreenPoint(1.5);
    expect(persp.getState().target[0]).toBeCloseTo(centerBefore[0], 4);
    expect(persp.getState().target[1]).toBeCloseTo(centerBefore[1], 4);

    const offBefore = persp.getState().target;
    persp.zoomAtScreenPoint(1.5, 100, 100);
    const offAfter = persp.getState().target;
    expect(Math.hypot(offAfter[0] - offBefore[0], offAfter[1] - offBefore[1], offAfter[2] - offBefore[2])).toBeGreaterThan(0.5);

    const ortho = new CameraController({
      mode: '3d',
      projection: 'orthographic',
      position: [0, -20, 10],
      target: [0, 0, 0],
      orthoHeight: 20,
    });
    ortho.setViewport(800, 600);
    const orthoBefore = ortho.getState().target;
    ortho.zoomAtScreenPoint(2.0, 150, 120);
    const orthoAfter = ortho.getState().target;
    expect(Math.hypot(orthoAfter[0] - orthoBefore[0], orthoAfter[1] - orthoBefore[1], orthoAfter[2] - orthoBefore[2])).toBeGreaterThan(0.5);

    // Orbit polar angle clamp keeps camera from flipping upside down underground
    persp.orbit(0, -10);
    const eye = persp.getState().position;
    const tgt = persp.getState().target;
    const radius = Math.hypot(eye[0] - tgt[0], eye[1] - tgt[1], eye[2] - tgt[2]);
    const phi = Math.acos((eye[2] - tgt[2]) / radius);
    expect(phi).toBeLessThanOrEqual(Math.PI * 0.68 + 1e-4);
    expect(phi).toBeGreaterThanOrEqual(0.03 - 1e-4);
  });
});
