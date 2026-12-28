# Architecture of `nimer-render`

This document details the internal data structures, GPU pipelines, coordinate invariants, recovery state machines, and synchronization protocols of `nimer-render`.

---

## 1. Coarse Display-List Boundary & Incremental Patching

Crossing frequently between JavaScript and WebAssembly is expensive. `nimer-render` enforces a coarse data boundary (`src/types.ts`):

- **`DisplayList`**:
  - `batches_2d`: grouped by `(layer_id, style)` holding flat `Float32Array` / `Uint32Array` buffers for line segments (`lines_xy`, `line_colors`, `line_widths`, `dash_params`), analytical curves (`arcs`), filled/hatched/wipeout triangles (`triangles_xy`, `triangle_colors`), pre-shaped glyphs (`glyphs`), and `pick_ids`.
  - `batches_3d`: grouped by `(storey_id, material_id)` holding flat `positions_f32`, `normals_f32`, `uvs_f32`, `indices_u32`, `edge_indices_u32`, `pick_ids_u32`, and section `cut_hatch` metadata.
  - `elements`: compact element metadata (`pick_id`, `entity_id`, `label`, `kind`, `storey_id`, `bbox`, `source`, `locked`).
- **`DisplayListPatch`**:
  - Replaces or removes only the specific `(layer_id, style)` or `(storey_id, material_id)` batches touched by an edit. `WebGPUBackend`, `WebGL2Backend`, and `ThreeStage2Backend` cache GPU buffers by batch key so untouched layers and storeys remain resident in VRAM without re-upload.

---

## 2. Coordinate System & RTL Non-Mirroring Invariant

Architectural plans and 3D building models must **never** be mirrored when the surrounding application UI switches to right-to-left (RTL) Hebrew:

1. **2D World Space**: Right-handed planar coordinates (`+X` right, `+Y` up).
2. **3D World Space**: Right-handed Z-up coordinates in metres (`+X` East, `+Y` North, `+Z` Up).
3. **glTF / `.glb` Boundary**: Standard glTF 2.0 files are Y-up (`+X` right, `+Y` up, `+Z` forward). `parseStoreyGlbToBatches` performs the orthogonal basis turn `(x, y, z)_glTF -> (x, -z, y)_Zup` once at load time (`buildGlbFromBatch3D` applies the exact inverse on export).
4. **Canvas & DOM Overlay Isolation**:
   - `ViewerEngine` sets `dir="ltr"` and `style.direction = "ltr"` on the rendering canvas and the `CompanionMarkLayer` positioning root so physical pixel `x = 0` is always the left edge of the viewport.
   - Individual HTML pin/callout/dimension badges set `dir="auto"` and `unicode-bidi: plaintext` so browser HarfBuzz shapes Hebrew, mixed numbers, and punctuation naturally without mirroring world coordinates.
   - CAD marquee selection always uses physical left-to-right drag for `window` (contained) and right-to-left drag for `crossing` (intersecting).

---

## 3. Equal WebGPU & WebGL2 Backends + Context-Loss Failover

`WebGPUBackend` (`src/backends/webgpu.ts`) and `WebGL2Backend` (`src/backends/webgl2.ts`) implement `RenderBackend` (`src/backends/interface.ts`) with full feature parity:

| Feature | `WebGPUBackend` (WGSL) | `WebGL2Backend` (GLSL ES 3.00) |
| --- | --- | --- |
| Clip-space depth range | `[0, 1]` (`perspectiveZO` / `orthoZO`) | `[-1, 1]` (`perspectiveNO` / `orthoNO`) |
| 2D instanced lines & dashes | `stepMode: 'instance'`, 56-byte stride | `drawArraysInstanced`, `vertexAttribDivisor(1)` |
| 2D analytical arcs/ellipses | Implicit ellipse gradient SDF + `fwidth` AA | Identical implicit gradient SDF + `fwidth` AA |
| 2D procedural hatches & wipeouts | Draw-order sorted fragment pattern generator | Draw-order sorted fragment pattern generator |
| 3D section cuts & hatched caps | `depth24plus-stencil8` (`increment-wrap` / `decrement-wrap`) | `STENCIL_TEST` (`INCR_WRAP` / `DECR_WRAP`) |
| Solar directional shadows | `depth32float` light render pass | Fitted orthographic solar light view-projection |

### Live Context Recovery Flow

`ViewerEngine` retains the authoritative `DisplayList`, `CameraState`, selection set, visibility/isolate sets, section planes, compare state, and style preset in host memory. If `GPUDevice.lost` resolves, an `uncapturederror` event fires on WebGPU, or `webglcontextlost` fires on WebGL2:
1. Dead GPU handles on the lost backend are disposed.
2. `ViewerEngine` instantiates and initializes `WebGL2Backend`, re-uploads the retained `DisplayList` buffers, restores the exact `CameraState` and selection, and flushes an immediate frame.
3. If no 3D graphics context can be created on the device, `ViewerEngine` switches to `2d-fallback` (or `server-picture` on constrained phones) and emits a bilingual `FallbackNotice`.

---

## 4. Draw-on-Demand Scheduler

`RenderScheduler` (`src/registry.ts`) maintains a set of `DirtyFlag`s (`camera`, `geometry`, `style`, `section`, `solar`, `selection`, `compare`, `overlay`).
- Multiple synchronous mutations coalesce into a single `requestAnimationFrame`.
- Once `flushNow` completes and `activeAnimations === 0`, **no further `requestAnimationFrame` is requested** (`scheduler.isIdle === true`), achieving `0%` CPU/GPU background usage.
- Bounded animations (`CameraFlyTransition` and `SunStudyPlayer`) acquire an animation lease via `beginAnimation()` and release it on their final sample without re-dirtying the scheduler mid-frame.

---

## 5. Spatial Indexing (`Bvh2D` & `Bvh3D`)

- **`Bvh2D` (`src/math/bvh.ts`)**: Flat index-reordered binary BVH split along longest centroid extent (`leafSize <= 8`) over 2D segments, analytical arcs/ellipses, triangles, and glyph bounds. Supports sub-4ms point picking, `window` / `crossing` box queries, and prioritized object snaps (`endpoint > midpoint > center > nearest`).
- **`Bvh3D` (`src/math/bvh.ts`)**: Flat `Float32Array` triangle BVH (`9 floats/tri`) with ordered front-to-back child slab traversal, Möller–Trumbore ray-triangle intersection, per-plane section clipping (`dot(n, p) + c < 0`), storey/element hide & isolate filtering, and early-exit `anyHit` shadow occlusion rays.

---

## 6. NOAA Astronomical Solar Position & Sun-Hours Integration

`src/solar/noaa.ts` implements the NOAA solar position equations from Julian Century $T$:
- Computes geometric mean longitude $L_0$, mean anomaly $M$, orbital eccentricity $e$, equation of center $C$, nutation-corrected obliquity $\varepsilon$, solar declination $\delta$, equation of time, true solar time, hour angle, atmospheric-refraction-corrected altitude, and true-North clockwise azimuth.
- Maps `(altitude, azimuth)` directly into Z-up building space:
  $$\vec{s} = (\cos(\text{alt})\sin(\text{az}),\; \cos(\text{alt})\cos(\text{az}),\; \sin(\text{alt}))$$
- `computeSunHoursHeatmap` (`src/solar/sunStudy.ts`) precomputes above-horizon sun vectors across `[startHour, endHour]` at `stepMinutes` intervals and traces `Bvh3D.anyHit` shadow rays from each face's normal-offset centroid to integrate direct unobstructed sun-hours per face.

---

## 7. Multi-Window Synchronization & Failover Protocol

`src/multiwindow/syncBus.ts` enables detached panels and multi-monitor views (e.g., 2D floor plan on Monitor 1, full-screen 3D model on Monitor 2) over a single live document:

1. **`SharedWorkerSyncHub` (Primary)**: Holds one `AuthoritativeDocumentCore` in a browser `SharedWorker`. Every window connects via `MessagePort`, receives `SNAPSHOT_SYNC`, and broadcasts `OPERATION_COMMITTED` deltas. When a detached window sends `GOODBYE`, any panels detached to that window automatically return to the docked panel list.
2. **`BroadcastChannel` + Leader Election (Fallback)**: Where `SharedWorker` is unavailable, windows elect the earliest `(openedAtMs, windowId)` peer as leader. Peers exchange `HELLO` announcements on join so newcomers immediately learn the active leader. The leader persists every committed operation to `JournalStorageAdapter`. On graceful `GOODBYE` or missed `HEARTBEAT` timeout (`checkLeaderHealth`), the next highest-priority window hydrates from the persisted operation log and assumes leadership with zero lost transactions.
3. **Author-Scoped Undo**: Operations carry `author: 'user' | 'assistant'` and optional `runId`. User undo (`requestUndo('user')`) skips assistant operations so user undo never reverts assistant changes unexpectedly; `requestUndo('assistant', runId)` appends a single inverse transaction undoing all steps of that assistant run atomically.
