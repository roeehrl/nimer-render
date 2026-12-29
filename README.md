# nimer-render

**WebGPU and WebGL2 2D/3D architectural CAD renderer with section cuts, solar shadows, sketchy styles, optional Three.js bridge, and multi-window sync.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)

`nimer-render` is the standalone open-source TypeScript rendering, interaction, and multi-window synchronization engine of the **Nimer** CAD & 3D engine suite. It consumes coarse typed `DisplayList` buffers produced by `nimer-geom` (or per-storey `.glb` meshes via its optional Three.js adapter) and renders crisp 2D technical drawings and 3D architectural models across desktop browsers, tablets, and mobile WebViews.

---

## Key Capabilities

- **Equal WebGPU + WebGL2 Pipelines with Live Context Recovery**:
  - Zero-dependency WGSL (`WebGPUBackend`) and GLSL ES 3.00 (`WebGL2Backend`) pipelines behind one `ViewerEngine`.
  - Automatic capability negotiation (`WebGPU` → `WebGL2` → `2d-fallback` / `server-picture`) and live `uncapturederror` / `device.lost` / `webglcontextlost` recovery that rebuilds GPU buffers on WebGL2 at the exact same camera, selection, style, and section cut without losing user work.
  - **Strict draw-on-demand (`RenderScheduler`)**: `0%` CPU/GPU idle work when nothing moves; incremental `applyDisplayListPatch` updates only modified batches.
- **Interchangeable Three.js Adapter (`nimer-render/three`)**:
  - Optional MIT `three` peer bridge (`ThreeStage2Backend`) with built-in binary `.glb` storey parsing (converting glTF Y-up to canonical building Z-up), element index mapping, 3D BVH raycasting, section clipping planes, and solar directional shadows behind the exact same `ViewerEngine` contract.
- **2D Technical CAD Render Passes**:
  - Instanced batched lines & polylines with true world-space or screen-space line weights, miter/bevel vertex joins, dashed patterns, and periodic inline text/shape linetypes.
  - **Analytical GPU arcs, circles, and rotated ellipses** evaluated implicitly in the fragment shader—smooth at `1,000,000×` zoom without polyline facet aliasing.
  - Procedural architectural hatches (`concrete`, `masonry`, `diagonal_45`, `cross_45`, `insulation`, `earth`, `steel`, `timber`, `partition`), filled polygons, and CAD `draw_order`-respecting **Wipeout** masks.
  - Pre-shaped SDF and vector SHX stroke glyph batches + `< 4 ms` 2D BVH hit-testing (`window` left-to-right and `crossing` right-to-left marquee selection).
  - Before/after **Compare** modes: interactive `swipe` scissor divider, dashed-blue original ghost + solid corrected `overlay`, and linked `side_by_side` cameras.
- **3D Architectural Styles, Section Cuts, Solar Shadows & BCF Views**:
  - Five visual styles: `shaded`, `white` (architectural clay model), `hidden_line`, `xray`, and `sketchy` (silhouette/profile edges, architectural corner overshoots, depth cueing, deterministic object-space stroke jitter, saved presets, and studio watermarks). Soft ambient light defaults off on mobile phones.
  - Interactive **Section Planes & rotated 6-plane Section Boxes** with stencil-capped hatched cut fills carrying each cut element's material hatch.
  - **NOAA Astronomical Solar Position & Cumulative Sun-Hours Analysis**: exact solar altitude, azimuth, and Z-up sun vector by `(latitude, longitude, date, hour, timezone)`—defaulting to Israel `(32.0853° N, 34.7818° E)`—plus animated sun-study playback and BVH-accelerated per-face sun-hours heatmaps.
  - **BCF 2.1 / 3.0 Saved Viewpoints**: lossless perspective/orthographic camera, clipping plane, pin, and hide/isolate serialization, plus smooth cubic ease-in-out finding fly-to transitions that dim non-target storeys.
- **RTL UI Safe — Never Mirrors Geometry**:
  - Enforces physical un-mirrored world-to-screen projection (`+X` East/right, `+Y` North/up, `+Z` elevation) regardless of RTL Hebrew UI chrome, while rendering companion pins, callouts, and dimension badges as ordinary HTML elements (`dir="auto"`, `unicode-bidi: plaintext`) so browser HarfBuzz shapes Hebrew natively.
- **Companion Marks, Concurrent Dual Cursor & Multi-Window Sync**:
  - Temporary marks (`outline`, `arrow`, `numbered_pin`, `callout`, `measured_dimension`, `tinted_region`, `ghost_shape`) and stored annotations (`pinned_comment`, `markup_cloud`, `sheet_note`).
  - Concurrent **Assistant Cursor** with distinct badge & tool previews: steers the view when following, automatically disengages camera-follow the instant the user moves the view without pausing the run, and re-engages when **Follow** is pressed.
  - **Multi-Window Synchronization** (`SharedWorker` primary + `BroadcastChannel` deterministic leader-election & journaled failover): shares one live document and author-scoped undo log across monitors while keeping each window's camera, active sheet, full-screen/clean-screen mode (`F11` / `F10`), and optional unlinked selection independent.
- **Unified Mouse, Touch & Stylus / Pen Input**:
  - Simultaneous pen drawing while two fingers pan and pinch-zoom the sheet, 2-finger tap undo, long-press context menu, wider touch snap radius (`26 px`) with offset magnifier lens & multi-snap disambiguation list, and `Esc` tool-first cancellation.

---

## Architecture

```text
                       DisplayList / DisplayListPatch / .glb Storeys
                                            │
                                            ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────┐
 │                                    ViewerEngine                                     │
 │  CameraController (Z-up, un-mirrored)  │  RenderPassRegistry  │  RenderScheduler    │
 │  Picker2D (Bvh2D) & Bvh3D (<4ms)       │  BCF Viewpoints      │  NOAA Solar Engine  │
 └───────────────┬────────────────────────┴──────────┬───────────┴──────────┬──────────┘
                 │                                   │                      │
     ┌───────────▼───────────┐           ┌───────────▼───────────┐  ┌───────▼──────────┐
     │     WebGPUBackend     │           │     WebGL2Backend     │  │ThreeStage2Backend│
     │ WGSL 2D/3D + Stencil  │──failover▶│ GLSL ES 3.00 Equal    │  │ .glb + Three.js  │
     │ + Depth32 Shadow Map  │           │ Feature Fallback      │  │ Three.js Bridge  │
     └───────────────────────┘           └───────────────────────┘  └──────────────────┘
                 │
 ┌───────────────▼─────────────────────────────────────────────────────────────────────┐
 │  CompanionMarkLayer (HarfBuzz HTML DOM) │ AssistantCursor │ GestureAndSnapController│
 │  MultiWindowDocumentNode (SharedWorker Hub primary / BroadcastChannel Failover)     │
 └─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Performance & Size Budgets

| Metric | Target Budget | Measured (`v0.2.0`) |
| --- | --- | --- |
| Core viewer bundle (minified + gzipped, `three` external) | `< 450 KB` | **`~48.4 KB`** (`49,590 bytes`) |
| Runtime dependencies (core) | `0` | **`0`** |
| Idle frame CPU/GPU work when nothing moves | `0%` | **`0` scheduled `rAF` callbacks** |
| 2D / 3D BVH point pick & snap query (25k–300k primitives) | `< 4 ms` / `< 8 ms` | **`< 1.5 ms`** |

---

## Installation

```bash
npm install nimer-render
# Optional: install `three` (MIT) only if using the optional `.glb` bridge (`nimer-render/three`)
npm install three
```

---

## Quick Start

### 1. Unified 2D / 3D Viewer with Automatic WebGPU -> WebGL2 Negotiation

```ts
import { ViewerEngine, type DisplayList } from 'nimer-render';

const canvas = document.getElementById('cad-canvas') as HTMLCanvasElement;
const overlay = document.getElementById('cad-dom-overlay') as HTMLDivElement;

const viewer = new ViewerEngine({
  canvas,
  domOverlayContainer: overlay,
  preferredBackend: 'auto', // WebGPU primary -> equal-feature WebGL2 fallback
  deviceClass: 'desktop',
  initialStyle: 'shaded',
});

const status = await viewer.init();
console.log(status.mode, status.message.he);

viewer.resize(canvas.clientWidth, canvas.clientHeight, window.devicePixelRatio);
viewer.setDisplayList(displayList, true);

// Interactive section plane with stencil-capped material hatch fill
viewer.setSectionPlanes([
  { id: 'plan-cut', normal: [0, 0, -1], constant: 1.2, enabled: true, showCapFill: true },
]);

// Configure solar shadows (defaults to Israel: 32.0853° N, 34.7818° E)
const sun = viewer.setSolarConfig({ year: 2026, month: 12, day: 21, hour: 13.5, timezoneOffsetHours: 2 });
console.log(`Sun altitude: ${sun.altitudeDeg.toFixed(1)}°, azimuth: ${sun.azimuthDeg.toFixed(1)}°`);
```

### 2. Optional `.glb` Storey Bridge (`nimer-render/three`)

```ts
import * as THREE from 'three';
import { ViewerEngine } from 'nimer-render';
import { ThreeStage2Backend } from 'nimer-render/three';

const stage2 = new ThreeStage2Backend({ three: THREE, canvas });
const viewer = new ViewerEngine({ preferredBackend: 'custom', customBackend: stage2 });
await viewer.init();

const glbBytes = await (await fetch('/api/reviews/123/model/storeys/F0.glb')).arrayBuffer();
const mergedDisplayList = stage2.loadStoreyGlb('F0', glbBytes, elementIndex);
viewer.setDisplayList(mergedDisplayList, true);
```

### 3. Multi-Window Synchronization (`SharedWorker` + `BroadcastChannel` Failover)

```ts
import { MultiWindowDocumentNode, MemoryJournalStorage } from 'nimer-render';

const node = new MultiWindowDocumentNode({
  windowId: crypto.randomUUID(),
  documentId: 'project-review-42',
  initialCamera: viewer.camera.getState(),
  sharedWorker: typeof SharedWorker !== 'undefined' ? new SharedWorker('/sync-worker.js') : null,
  journalStorage: new MemoryJournalStorage(),
});

viewer.attachMultiWindowNode(node);
```

---

## Development & Verification

```bash
npm install
npm run typecheck   # Strict TypeScript check
npm run build       # Builds ESM, CJS, and .d.ts bundles into dist/
npm test            # Runs Vitest suite including <450 KB gzipped bundle budget check
npm run check       # Runs typecheck + build + test
```

---

## Safety & Warranty Notice

This software is provided **"AS IS"** without warranty of any kind ([DISCLAIMER.md](./DISCLAIMER.md)). It is not licensed architectural, structural, fire-safety, shelter, or building-code compliance software; outputs must not be used for construction, permitting, or life-safety decisions without independent verification by a licensed professional. Always keep backups of original files and verify outputs in your target software.

---

## Clean-Room & License

Licensed under the **Apache License, Version 2.0** ([LICENSE](./LICENSE)) and [NOTICE](./NOTICE).

`nimer-render` is developed under strict clean-room rules ([CONTRIBUTING.md](./CONTRIBUTING.md)):
- Zero copyleft or proprietary dependencies.
- All shaders, spatial data structures, solar equations, BCF serializers, and multi-window protocols are original clean-room implementations tested exclusively against synthetically generated geometry fixtures.
