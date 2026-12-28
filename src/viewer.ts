import type {
  BackendKind,
  CompareConfig,
  DeviceClass,
  DisplayList,
  DisplayListPatch,
  ElementIndexEntry,
  FallbackNotice,
  PickResult,
  RenderStyle3D,
  SavedStylePreset,
  SectionBox,
  SectionPlane,
  SolarConfig,
  SolarPosition,
  Vec2Tuple,
} from './types.js';
import {
  type BackendFrameStats,
  batchKey2D,
  batchKey3D,
  type RenderBackend,
} from './backends/interface.js';
import { WebGPUBackend, type WebGPUBackendOptions } from './backends/webgpu.js';
import { WebGL2Backend, type WebGL2BackendOptions } from './backends/webgl2.js';
import { CameraController, type CameraState } from './camera.js';
import {
  type BcfPinMarker,
  type BcfViewpoint,
  buildFindingFocusViewpoint,
  CameraFlyTransition,
  deserializeBcfViewpoint,
  serializeBcfViewpoint,
} from './bcf.js';
import { buildElementMap, Bvh3D } from './math/bvh.js';
import {
  createDefaultPassRegistry,
  type DirtyFlag,
  type FrameSchedulerHooks,
  RenderPassRegistry,
  RenderScheduler,
} from './registry.js';
import { DEFAULT_AFTER_SOLID_HIGHLIGHT, DEFAULT_BEFORE_GHOST_BLUE, Picker2D } from './passes2d/index.js';
import { BUILTIN_STYLE_PRESETS, sectionBoxToPlanes, StylePresetStore } from './passes3d/index.js';
import {
  computeSolarPosition,
  computeSunHoursHeatmap,
  createDefaultSolarConfig,
  type SunHoursAnalysisResult,
  type SunHoursOptions,
  SunStudyPlayer,
} from './solar/index.js';
import { AssistantCursorController, CompanionMarkLayer } from './overlays/index.js';
import { GestureAndSnapController, type GestureCallbacks } from './input/gestures.js';
import type { MultiWindowDocumentNode } from './multiwindow/syncBus.js';

export interface ViewerEngineOptions {
  canvas?: HTMLCanvasElement | OffscreenCanvas | null;
  domOverlayContainer?: HTMLElement | null;
  preferredBackend?: 'auto' | 'webgpu' | 'webgl2' | 'custom';
  /** Inject a custom backend (e.g., `ThreeStage2Backend` for Stage 2, or mock GPU backend in tests). */
  customBackend?: RenderBackend | null;
  /** Optional factory used to create WebGPU backend (supports mock WebGPU devices in unit tests). */
  createWebGPUBackend?: () => RenderBackend;
  /** Optional factory used to create WebGL2 fallback backend (supports mock WebGL2 contexts in unit tests). */
  createWebGL2Backend?: () => RenderBackend;
  webgpuOptions?: WebGPUBackendOptions;
  webgl2Options?: WebGL2BackendOptions;
  deviceClass?: DeviceClass;
  weakDeviceServerPictures?: boolean;
  initialCamera?: Partial<CameraState>;
  initialStyle?: RenderStyle3D;
  solar?: Partial<SolarConfig>;
  schedulerHooks?: FrameSchedulerHooks;
  gestureCallbacks?: GestureCallbacks;
}

const EMPTY_DISPLAY_LIST: DisplayList = {
  version_hash: 'empty',
  bounds: { min: [-5, -5, 0], max: [5, 5, 3] },
  batches_2d: [],
  batches_3d: [],
  elements: [],
};

/**
 * Unified 2D & 3D Architectural CAD Viewer & Editor Render Engine (`ViewerEngine`).
 *
 * Key Guarantees (DESIGN.md §§7, 8, 9, 15, 17, 18):
 * 1. Automatic capability negotiation (`WebGPU` primary -> equal-feature `WebGL2` fallback ->
 *    graceful `2d-fallback` / `server-picture` notice when 3D graphics are unavailable).
 * 2. Live context-loss recovery (`device.lost`, `uncapturederror`, `webglcontextlost`):
 *    rebuilds all GPU buffers on `WebGL2Backend` at the exact same camera, selection, section planes,
 *    style, and compare state with zero lost user work!
 * 3. Strict draw-on-demand (`0%` CPU/GPU idle work when nothing changes).
 * 4. Never mirrors the 2D drawing or 3D model when UI chrome is RTL Hebrew.
 * 5. Unified 2D, 3D, and list selection (`"Two selections are one"`).
 */
export class ViewerEngine {
  readonly camera: CameraController;
  readonly passRegistry: RenderPassRegistry;
  readonly styleStore: StylePresetStore;
  readonly marks: CompanionMarkLayer;
  readonly assistantCursor: AssistantCursorController;
  readonly gestures: GestureAndSnapController;
  readonly scheduler: RenderScheduler;
  readonly sunStudy: SunStudyPlayer;

  private readonly options: ViewerEngineOptions;
  private backend: RenderBackend | null = null;
  private detachBackendLoss: (() => void) | null = null;
  private fallbackNotice: FallbackNotice = {
    mode: 'webgpu',
    reasonCode: 'ok',
    message: {
      he: 'מנוע תצוגה פעיל',
      en: 'Graphics engine active',
    },
  };

  private displayList: DisplayList = EMPTY_DISPLAY_LIST;
  private picker2D: Picker2D = new Picker2D(EMPTY_DISPLAY_LIST);
  private bvh3D: Bvh3D = new Bvh3D([]);
  private elementByPickId = new Map<number, ElementIndexEntry>();
  private elementByEntityId = new Map<string, ElementIndexEntry>();

  private activeStylePreset: SavedStylePreset;
  private readonly deviceClass: DeviceClass;
  private sectionPlanes: SectionPlane[] = [];
  private activeSectionBox: SectionBox | null = null;

  private solarConfig: SolarConfig;
  private solarPosition: SolarPosition;

  private compareConfig: CompareConfig = {
    mode: 'off',
    swipePosition: 0.5,
    swipeAxis: 'vertical',
    beforeDisplayList: null,
    beforeGhostColor: DEFAULT_BEFORE_GHOST_BLUE,
    afterHighlightColor: DEFAULT_AFTER_SOLID_HIGHLIGHT,
  };

  private readonly selectedEntityIds = new Set<string>();
  private readonly selectedPickIds = new Set<number>();
  private readonly hiddenEntityIds = new Set<string>();
  private readonly hiddenPickIds = new Set<number>();
  private isolatedEntityIds: Set<string> | null = null;
  private isolatedPickIds: Set<number> | null = null;
  private readonly hiddenLayers = new Set<string>();
  private readonly hiddenStoreys = new Set<string>();

  private dimNonTargets = false;
  private dimOpacity = 0.18;
  private targetStoreyId: string | null = null;
  private activePins: BcfPinMarker[] = [];

  private readonly flyTransition = new CameraFlyTransition();
  private endFlyAnimation: (() => void) | null = null;
  private endSunAnimation: (() => void) | null = null;

  private lastFrameStats: BackendFrameStats | null = null;
  private executingFrame = false;
  private recoveryCount = 0;
  private multiWindowUnsub: (() => void) | null = null;
  private readonly selectionListeners = new Set<(entityIds: string[]) => void>();
  private readonly recoveryListeners = new Set<(notice: FallbackNotice) => void>();

  constructor(options: ViewerEngineOptions = {}) {
    this.options = options;
    this.deviceClass = options.deviceClass ?? 'desktop';

    // Enforce un-mirrored canvas element even inside RTL Hebrew document (DESIGN.md §8)
    if (options.canvas && 'setAttribute' in options.canvas) {
      options.canvas.setAttribute('dir', 'ltr');
      if ('style' in options.canvas && options.canvas.style) {
        options.canvas.style.direction = 'ltr';
      }
    }

    this.camera = new CameraController(options.initialCamera);
    this.passRegistry = createDefaultPassRegistry();
    this.styleStore = new StylePresetStore();
    this.activeStylePreset =
      BUILTIN_STYLE_PRESETS[options.initialStyle ?? 'shaded'];

    this.solarConfig = createDefaultSolarConfig(options.solar);
    this.solarPosition = computeSolarPosition(this.solarConfig);
    this.sunStudy = new SunStudyPlayer();

    this.scheduler = new RenderScheduler(
      (dirtyFlags, ts) => this.executeFrame(dirtyFlags, ts),
      options.schedulerHooks
    );

    this.camera.onChange(() => {
      if (!this.executingFrame) {
        this.scheduler.invalidate('camera');
      }
    });

    this.marks = new CompanionMarkLayer(() => this.scheduler.invalidate('overlay'));
    if (options.domOverlayContainer) {
      this.marks.mountDomContainer(options.domOverlayContainer);
    }

    this.assistantCursor = new AssistantCursorController({
      onInvalidate: () => this.scheduler.invalidate('overlay'),
    });

    this.gestures = new GestureAndSnapController(this.camera, {
      ...options.gestureCallbacks,
      onUserCameraInput: () => {
        this.cancelFlyTransition();
        this.assistantCursor.notifyUserCameraInteraction();
        options.gestureCallbacks?.onUserCameraInput?.();
      },
      querySnaps: (sx, sy, radiusPx) => {
        if (options.gestureCallbacks?.querySnaps) {
          return options.gestureCallbacks.querySnaps(sx, sy, radiusPx);
        }
        return this.picker2D.querySnapsAtScreen(sx, sy, this.camera, radiusPx, this.hiddenLayers);
      },
      onSelectTap: (ev) => {
        const hit = this.pickAtScreen(ev.screenX, ev.screenY);
        if (hit?.entityId) {
          if (ev.shiftKey) {
            const next = new Set(this.selectedEntityIds);
            if (next.has(hit.entityId)) next.delete(hit.entityId);
            else next.add(hit.entityId);
            this.setSelection(Array.from(next));
          } else {
            this.setSelection([hit.entityId]);
          }
        } else if (!ev.shiftKey) {
          this.setSelection([]);
        }
        options.gestureCallbacks?.onSelectTap?.(ev);
      },
    });
  }

  /**
   * Negotiates graphics backend (`WebGPU` -> `WebGL2` -> `2d-fallback` / `server-picture`)
   * and uploads any already-loaded `DisplayList`.
   */
  async init(): Promise<FallbackNotice> {
    if (this.options.weakDeviceServerPictures) {
      this.fallbackNotice = {
        mode: 'server-picture',
        reasonCode: 'weak_mobile_server_pictures',
        message: {
          he: 'המכשיר מציג תמונות ותכניות שהוכנו בשרת לחיסכון בזיכרון',
          en: 'Showing server-prepared pictures and plans for low-memory device',
        },
      };
      return this.fallbackNotice;
    }

    const pref = this.options.preferredBackend ?? 'auto';

    if (pref === 'custom' || this.options.customBackend) {
      if (!this.options.customBackend) {
        throw new Error('preferredBackend is "custom" but no customBackend was provided.');
      }
      await this.mountBackend(this.options.customBackend);
      this.fallbackNotice = {
        mode: this.options.customBackend.kind,
        reasonCode: 'ok',
        message: { he: 'מנוע תצוגה מותאם פעיל', en: 'Custom backend active' },
      };
      return this.fallbackNotice;
    }

    if (pref === 'auto' || pref === 'webgpu') {
      try {
        const gpuBackend =
          this.options.createWebGPUBackend?.() ??
          new WebGPUBackend({
            canvas: this.options.canvas,
            ...this.options.webgpuOptions,
          });
        await this.mountBackend(gpuBackend);
        this.fallbackNotice = {
          mode: 'webgpu',
          reasonCode: 'ok',
          message: { he: 'תצוגת WebGPU פעילה', en: 'WebGPU backend active' },
        };
        return this.fallbackNotice;
      } catch {
        if (pref === 'webgpu' && !this.options.createWebGL2Backend && !this.options.webgl2Options && !this.options.canvas) {
          // Still attempt WebGL2 fallback per DESIGN.md §8 ("a device that fails on one moves to the other")
        }
      }
    }

    try {
      const glBackend =
        this.options.createWebGL2Backend?.() ??
        new WebGL2Backend({
          canvas: this.options.canvas,
          ...this.options.webgl2Options,
        });
      await this.mountBackend(glBackend);
      this.fallbackNotice = {
        mode: 'webgl2',
        reasonCode: pref === 'webgl2' ? 'ok' : 'webgpu_unavailable_using_webgl2',
        message: {
          he: 'תצוגת WebGL2 פעילה בתאימות מלאה',
          en: 'WebGL2 equal-feature backend active',
        },
      };
      return this.fallbackNotice;
    } catch {
      // DESIGN.md §8: "When 3D cannot start, the 2D plan opens and says why"
      this.camera.setState({ mode: '2d' });
      this.fallbackNotice = {
        mode: '2d-fallback',
        reasonCode: 'no_3d_graphics_2d_only',
        message: {
          he: 'תצוגת תלת־ממד אינה זמינה במכשיר זה; התכנית הדו־ממדית נפתחה',
          en: '3D graphics unavailable on this device; opened 2D plan view',
        },
      };
      return this.fallbackNotice;
    }
  }

  private async mountBackend(nextBackend: RenderBackend): Promise<void> {
    this.detachBackendLoss?.();
    this.backend?.dispose();
    this.backend = nextBackend;

    await nextBackend.init();
    const vp = this.camera.getViewport();
    nextBackend.resize(vp.width, vp.height);

    if (this.displayList !== EMPTY_DISPLAY_LIST) {
      nextBackend.syncDisplayList(this.displayList);
    }

    this.detachBackendLoss = nextBackend.onContextLost((reason) => {
      void this.recoverFromContextLoss(reason);
    });
    this.scheduler.invalidate('geometry');
  }

  /**
   * Live Graphics Context-Loss Recovery (`DESIGN.md` §8 & §15):
   * "A device loses its graphics -> The view restarts, on WebGL2 if needed, at the same place. No work is lost."
   */
  private async recoverFromContextLoss(_reason: string): Promise<void> {
    const savedCamera = this.camera.getState();
    const savedSelection = Array.from(this.selectedEntityIds);

    try {
      const glFallback =
        this.options.createWebGL2Backend?.() ??
        new WebGL2Backend({
          canvas: this.options.canvas,
          ...this.options.webgl2Options,
        });
      await this.mountBackend(glFallback);

      // Restore exact camera & selection without losing a single property
      this.camera.setState(savedCamera);
      this.setSelection(savedSelection);
      this.recoveryCount++;
      this.fallbackNotice = {
        mode: glFallback.kind,
        reasonCode: 'context_lost_recovered_webgl2',
        message: {
          he: 'ההקשר הגרפי שוחזר אוטומטית ב־WebGL2 באותו מיקום ללא אובדן עבודה',
          en: 'Graphics context seamlessly recovered on WebGL2 at the exact same view without data loss',
        },
      };
      this.scheduler.flushNow(Date.now(), true);
      for (const fn of this.recoveryListeners) fn(this.fallbackNotice);
    } catch {
      this.camera.setState({ ...savedCamera, mode: '2d' });
      this.fallbackNotice = {
        mode: '2d-fallback',
        reasonCode: 'no_3d_graphics_2d_only',
        message: {
          he: 'הכרטיס הגרפי התנתק; עברנו לתצוגת תכנית דו־ממדית ללא אובדן עבודה',
          en: 'Graphics device lost; switched to 2D plan view without losing work',
        },
      };
      for (const fn of this.recoveryListeners) fn(this.fallbackNotice);
    }
  }

  getBackendKind(): BackendKind {
    return this.backend?.kind ?? this.fallbackNotice.mode;
  }

  getBackend(): RenderBackend | null {
    return this.backend;
  }

  getFallbackNotice(): FallbackNotice {
    return this.fallbackNotice;
  }

  getRecoveryCount(): number {
    return this.recoveryCount;
  }

  onContextRecovered(fn: (notice: FallbackNotice) => void): () => void {
    this.recoveryListeners.add(fn);
    return () => this.recoveryListeners.delete(fn);
  }

  getLastFrameStats(): BackendFrameStats | null {
    return this.lastFrameStats;
  }

  resize(width: number, height: number, devicePixelRatio = 1): void {
    this.camera.setViewport(width, height);
    this.backend?.resize(width, height, devicePixelRatio);
    this.scheduler.invalidate('camera');
  }

  getDisplayList(): DisplayList {
    return this.displayList;
  }

  /**
   * Replaces the active `DisplayList` and rebuilds spatial BVH indices & GPU buffers.
   */
  setDisplayList(displayList: DisplayList, fitCamera = false): void {
    this.displayList = displayList;
    this.rebuildSpatialIndices();
    this.backend?.syncDisplayList(displayList);
    if (fitCamera) {
      this.camera.fitBounds(displayList.bounds);
    }
    this.scheduler.invalidate('geometry');
  }

  /**
   * Applies an incremental `DisplayListPatch` (`DESIGN.md` §8: "An edit replaces only what it touched"),
   * preserving untouched GPU vertex/index buffers on WebGPU, WebGL2, and Three.js!
   */
  applyDisplayListPatch(patch: DisplayListPatch): DisplayList {
    const remove2D = new Set(patch.remove_batch_2d_keys ?? []);
    const remove3D = new Set(patch.remove_batch_3d_keys ?? []);
    const changed2DKeys = new Set<string>();
    const changed3DKeys = new Set<string>();

    const map2D = new Map<string, DisplayList['batches_2d'][number]>();
    this.displayList.batches_2d.forEach((b, idx) => {
      const k = batchKey2D(b, idx);
      if (!remove2D.has(k)) map2D.set(k, b);
    });
    (patch.upsert_batches_2d ?? []).forEach((b, idx) => {
      const k = batchKey2D(b, idx);
      map2D.set(k, b);
      changed2DKeys.add(k);
    });

    const map3D = new Map<string, DisplayList['batches_3d'][number]>();
    this.displayList.batches_3d.forEach((b, idx) => {
      const k = batchKey3D(b, idx);
      if (!remove3D.has(k)) map3D.set(k, b);
    });
    (patch.upsert_batches_3d ?? []).forEach((b, idx) => {
      const k = batchKey3D(b, idx);
      map3D.set(k, b);
      changed3DKeys.add(k);
    });

    const removePicks = new Set(patch.remove_pick_ids ?? []);
    const elMap = new Map<number, ElementIndexEntry>();
    for (const el of this.displayList.elements) {
      if (!removePicks.has(el.pick_id)) elMap.set(el.pick_id, el);
    }
    for (const el of patch.upsert_elements ?? []) {
      elMap.set(el.pick_id, el);
    }

    this.displayList = {
      version_hash: patch.next_version_hash,
      bounds: patch.bounds ?? this.displayList.bounds,
      batches_2d: Array.from(map2D.values()),
      batches_3d: Array.from(map3D.values()),
      elements: Array.from(elMap.values()),
    };

    this.rebuildSpatialIndices();
    this.backend?.syncDisplayList(this.displayList, changed2DKeys, changed3DKeys);
    this.scheduler.invalidate('geometry');
    return this.displayList;
  }

  private rebuildSpatialIndices(): void {
    const maps = buildElementMap(this.displayList);
    this.elementByPickId = maps.byPickId;
    this.elementByEntityId = maps.byEntityId;
    this.picker2D.rebuild(this.displayList);
    this.bvh3D = new Bvh3D(this.displayList.batches_3d);
    this.syncPickSetsFromEntitySets();
  }

  private syncPickSetsFromEntitySets(): void {
    this.selectedPickIds.clear();
    for (const id of this.selectedEntityIds) {
      const el = this.elementByEntityId.get(id);
      if (el) this.selectedPickIds.add(el.pick_id);
    }
    this.hiddenPickIds.clear();
    for (const id of this.hiddenEntityIds) {
      const el = this.elementByEntityId.get(id);
      if (el) this.hiddenPickIds.add(el.pick_id);
    }
    if (this.isolatedEntityIds) {
      this.isolatedPickIds = new Set<number>();
      for (const id of this.isolatedEntityIds) {
        const el = this.elementByEntityId.get(id);
        if (el) this.isolatedPickIds.add(el.pick_id);
      }
    } else {
      this.isolatedPickIds = null;
    }
  }

  // --- Unified 2D / 3D / List Selection & Visibility ---

  getSelection(): string[] {
    return Array.from(this.selectedEntityIds);
  }

  setSelection(entityIds: Iterable<string>): void {
    this.selectedEntityIds.clear();
    for (const id of entityIds) this.selectedEntityIds.add(id);
    this.syncPickSetsFromEntitySets();
    this.scheduler.invalidate('selection');
    const arr = Array.from(this.selectedEntityIds);
    for (const fn of this.selectionListeners) fn(arr);
  }

  onSelectionChange(fn: (entityIds: string[]) => void): () => void {
    this.selectionListeners.add(fn);
    return () => this.selectionListeners.delete(fn);
  }

  setHiddenEntities(entityIds: Iterable<string>): void {
    this.hiddenEntityIds.clear();
    for (const id of entityIds) this.hiddenEntityIds.add(id);
    this.syncPickSetsFromEntitySets();
    this.scheduler.invalidate('style');
  }

  setIsolatedEntities(entityIds: Iterable<string> | null): void {
    this.isolatedEntityIds = entityIds ? new Set(entityIds) : null;
    this.syncPickSetsFromEntitySets();
    this.scheduler.invalidate('style');
  }

  setLayerVisible(layerId: string, visible: boolean): void {
    if (visible) this.hiddenLayers.delete(layerId);
    else this.hiddenLayers.add(layerId);
    this.scheduler.invalidate('style');
  }

  setStoreyVisible(storeyId: string, visible: boolean): void {
    if (visible) this.hiddenStoreys.delete(storeyId);
    else this.hiddenStoreys.add(storeyId);
    this.scheduler.invalidate('style');
  }

  // --- Unified Fast 2D & 3D Picking (<4ms) ---

  pickAtScreen(screenX: number, screenY: number, tolerancePx = 6): PickResult | null {
    if (this.camera.getState().mode === '2d') {
      return this.picker2D.pickScreenPoint(
        screenX,
        screenY,
        this.camera,
        tolerancePx,
        this.hiddenLayers
      );
    }

    const z01 = this.backend?.zeroToOneDepth ?? false;
    const ray = this.camera.screenToRay(screenX, screenY, z01);
    const hit = this.bvh3D.raycastClosest(ray, {
      sectionPlanes: this.getEffectiveSectionPlanes(),
      hiddenPickIds: this.hiddenPickIds,
      isolatedPickIds: this.isolatedPickIds,
      hiddenStoreys: this.hiddenStoreys,
    });
    if (!hit) return null;
    const element = this.elementByPickId.get(hit.pickId) ?? null;
    return {
      pickId: hit.pickId,
      entityId: element?.entity_id ?? null,
      element,
      worldPoint: hit.point,
      distance: hit.distance,
      primitiveKind: 'mesh3d',
    };
  }

  selectMarquee2D(
    startScreen: Vec2Tuple,
    endScreen: Vec2Tuple,
    explicitMode?: 'window' | 'crossing'
  ): { mode: 'window' | 'crossing'; entityIds: string[] } {
    const res = this.picker2D.selectScreenMarquee(
      startScreen,
      endScreen,
      this.camera,
      explicitMode,
      this.hiddenLayers
    );
    this.setSelection(res.entityIds);
    return { mode: res.mode, entityIds: res.entityIds };
  }

  // --- Styles, Sections, Compare, Solar & BCF Views ---

  setStyle(styleOrPresetId: RenderStyle3D | string): void {
    const preset =
      this.styleStore.getPreset(styleOrPresetId) ??
      this.styleStore.getPreset(`builtin.${styleOrPresetId}`);
    if (!preset) {
      throw new Error(`Unknown 3D style or preset: ${styleOrPresetId}`);
    }
    this.activeStylePreset = preset;
    this.scheduler.invalidate('style');
  }

  getStylePreset(): SavedStylePreset {
    return this.activeStylePreset;
  }

  setSectionPlanes(planes: readonly SectionPlane[]): void {
    this.sectionPlanes = planes.map((p) => ({ ...p, normal: [...p.normal] }));
    this.scheduler.invalidate('section');
  }

  setSectionBox(box: SectionBox | null): void {
    this.activeSectionBox = box ? { ...box, bounds: { min: [...box.bounds.min], max: [...box.bounds.max] } } : null;
    this.scheduler.invalidate('section');
  }

  getEffectiveSectionPlanes(): SectionPlane[] {
    const boxPlanes = this.activeSectionBox ? sectionBoxToPlanes(this.activeSectionBox) : [];
    return [...this.sectionPlanes, ...boxPlanes];
  }

  setCompareConfig(patch: Partial<CompareConfig>): void {
    this.compareConfig = { ...this.compareConfig, ...patch };
    this.scheduler.invalidate('compare');
  }

  getCompareConfig(): Readonly<CompareConfig> {
    return this.compareConfig;
  }

  setSolarConfig(patch: Partial<SolarConfig>): SolarPosition {
    this.solarConfig = { ...this.solarConfig, ...patch };
    this.solarPosition = computeSolarPosition(this.solarConfig);
    this.scheduler.invalidate('solar');
    return this.solarPosition;
  }

  getSolarPosition(): SolarPosition {
    return this.solarPosition;
  }

  startSunStudy(opts: { startHour: number; endHour: number; durationMs?: number; loop?: boolean }): void {
    this.sunStudy.configure(opts);
    this.sunStudy.play(true);
    this.endSunAnimation?.();
    this.endSunAnimation = this.scheduler.beginAnimation();
  }

  stopSunStudy(): void {
    this.sunStudy.pause();
    this.endSunAnimation?.();
    this.endSunAnimation = null;
  }

  analyzeSunHours(options: Omit<SunHoursOptions, 'sectionPlanes'> & { respectSections?: boolean }): SunHoursAnalysisResult {
    return computeSunHoursHeatmap(this.displayList.batches_3d, {
      ...options,
      sectionPlanes: options.respectSections ? this.getEffectiveSectionPlanes() : undefined,
    });
  }

  saveBcfViewpoint(guid: string, name?: { he: string; en: string }): BcfViewpoint {
    return serializeBcfViewpoint({
      guid,
      name,
      camera: this.camera.getState(),
      aspectRatio: this.camera.getViewport().aspect,
      sectionPlanes: this.getEffectiveSectionPlanes(),
      selectedEntityIds: this.selectedEntityIds,
      hiddenEntityIds: this.hiddenEntityIds,
      isolatedEntityIds: this.isolatedEntityIds,
      pins: this.activePins,
      style: this.activeStylePreset.baseStyle,
      dimNonTargets: this.dimNonTargets,
      dimOpacity: this.dimOpacity,
      targetStoreyId: this.targetStoreyId,
    });
  }

  applyBcfViewpoint(viewpoint: BcfViewpoint, animateDurationMs = 0): void {
    const parsed = deserializeBcfViewpoint(viewpoint);
    this.sectionPlanes = parsed.sectionPlanes;
    this.activeSectionBox = null;
    this.setHiddenEntities(parsed.hiddenEntityIds);
    this.setIsolatedEntities(parsed.isolatedEntityIds);
    this.setSelection(parsed.selectedEntityIds);
    this.activePins = parsed.pins;
    this.dimNonTargets = parsed.dimNonTargets;
    this.dimOpacity = parsed.dimOpacity;
    this.targetStoreyId = parsed.targetStoreyId;
    if (parsed.style) {
      this.setStyle(parsed.style);
    }

    // Sync BCF pins into HarfBuzz HTML companion mark layer
    for (const pin of parsed.pins) {
      this.marks.upsertMark({
        id: `bcf:${pin.id}`,
        kind: 'callout',
        persistence: 'temporary',
        author: 'assistant',
        points: [[pin.location.x, pin.location.y, pin.location.z]],
        text: pin.label.he || pin.label.en,
      });
    }

    const curCam = this.camera.getState();
    const targetCam: CameraState = {
      ...curCam,
      ...parsed.camera,
      position: parsed.camera.position ?? curCam.position,
      target: parsed.camera.target ?? curCam.target,
      up: parsed.camera.up ?? curCam.up,
    };

    if (animateDurationMs > 0) {
      this.flyTransition.start(curCam, targetCam, animateDurationMs);
      this.endFlyAnimation?.();
      this.endFlyAnimation = this.scheduler.beginAnimation();
    } else {
      this.cancelFlyTransition();
      this.camera.setState(targetCam);
    }
    this.scheduler.invalidate('camera');
  }

  /**
   * Flies smoothly to a finding's target element(s) and dims non-target storeys/elements
   * (`DESIGN.md` §8: "Choosing a finding flies to it and dims the rest").
   */
  focusFinding(params: {
    findingId: string;
    entityIds: string[];
    pinLabel: { he: string; en: string };
    durationMs?: number;
  }): BcfViewpoint | null {
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    let storeyId: string | null = null;

    for (const id of params.entityIds) {
      const el = this.elementByEntityId.get(id);
      if (!el) continue;
      storeyId = storeyId ?? el.storey_id;
      minX = Math.min(minX, el.bbox.min[0]);
      minY = Math.min(minY, el.bbox.min[1]);
      minZ = Math.min(minZ, el.bbox.min[2]);
      maxX = Math.max(maxX, el.bbox.max[0]);
      maxY = Math.max(maxY, el.bbox.max[1]);
      maxZ = Math.max(maxZ, el.bbox.max[2]);
    }

    if (minX === Infinity) return null;
    const cur = this.camera.getState();
    const viewDir: [number, number, number] = [
      cur.position[0] - cur.target[0],
      cur.position[1] - cur.target[1],
      cur.position[2] - cur.target[2],
    ];

    const vp = buildFindingFocusViewpoint({
      findingId: params.findingId,
      targetBounds: { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
      targetEntityIds: params.entityIds,
      targetStoreyId: storeyId,
      pinLabel: params.pinLabel,
      currentViewDir: viewDir,
    });
    this.applyBcfViewpoint(vp, params.durationMs ?? 450);
    return vp;
  }

  clearFindingDimming(): void {
    this.dimNonTargets = false;
    this.targetStoreyId = null;
    this.scheduler.invalidate('style');
  }

  private cancelFlyTransition(): void {
    if (this.flyTransition.isActive) {
      this.flyTransition.cancel();
    }
    this.endFlyAnimation?.();
    this.endFlyAnimation = null;
  }

  /**
   * Connects this `ViewerEngine` to a `MultiWindowDocumentNode` so shared document edits &
   * linked selections synchronize live across monitors while keeping this window's camera independent!
   */
  attachMultiWindowNode(node: MultiWindowDocumentNode): () => void {
    this.multiWindowUnsub?.();
    let syncingSelection = false;

    const pullFromNode = () => {
      const snap = node.getDocumentSnapshot();
      if (snap.displayList && snap.displayList.version_hash !== this.displayList.version_hash) {
        this.setDisplayList(snap.displayList, false);
      }
      if (!syncingSelection) {
        syncingSelection = true;
        try {
          this.setSelection(node.getEffectiveSelection());
        } finally {
          syncingSelection = false;
        }
      }
    };

    const unsubNode = node.onChange(pullFromNode);
    const unsubSel = this.onSelectionChange((ids) => {
      if (syncingSelection) return;
      syncingSelection = true;
      try {
        node.setSelection(ids);
      } finally {
        syncingSelection = false;
      }
    });

    pullFromNode();
    const cleanup = () => {
      unsubNode();
      unsubSel();
    };
    this.multiWindowUnsub = cleanup;
    return cleanup;
  }

  /**
   * Renders immediately if dirty (or unconditionally if `force = true`).
   */
  renderNow(timestampMs = Date.now(), force = false): BackendFrameStats | null {
    this.scheduler.flushNow(timestampMs, force);
    return this.lastFrameStats;
  }

  private executeFrame(_dirtyFlags: ReadonlySet<DirtyFlag>, timestampMs: number): void {
    this.executingFrame = true;
    try {
      if (this.flyTransition.isActive) {
        const step = this.flyTransition.sample(timestampMs);
        this.camera.setState(step.camera);
        if (step.done) {
          this.endFlyAnimation?.();
          this.endFlyAnimation = null;
        }
      }

      if (this.sunStudy.isPlaying) {
        const step = this.sunStudy.step(this.solarConfig, timestampMs);
        this.solarConfig = step.config;
        this.solarPosition = step.position;
        if (step.finished) {
          this.endSunAnimation?.();
          this.endSunAnimation = null;
        }
      }

      const camMode = this.camera.getState().mode;
      const activePasses = this.passRegistry.resolvePipeline(
        camMode,
        this.activeStylePreset.baseStyle
      );

      if (this.backend) {
        this.lastFrameStats = this.backend.renderFrame({
          camera: this.camera,
          displayList: this.displayList,
          activePasses,
          stylePreset: this.activeStylePreset,
          deviceClass: this.deviceClass,
          sectionPlanes: this.getEffectiveSectionPlanes(),
          solarConfig: this.solarConfig,
          solarPosition: this.solarPosition,
          compareConfig: this.compareConfig,
          selectedPickIds: this.selectedPickIds,
          hiddenPickIds: this.hiddenPickIds,
          isolatedPickIds: this.isolatedPickIds,
          hiddenLayers: this.hiddenLayers,
          hiddenStoreys: this.hiddenStoreys,
          dimNonTargets: this.dimNonTargets,
          dimOpacity: this.dimOpacity,
          targetStoreyId: this.targetStoreyId,
        });
      }

      const z01 = this.backend?.zeroToOneDepth ?? false;
      this.marks.project(this.camera, z01);
    } finally {
      this.executingFrame = false;
    }
  }

  dispose(): void {
    this.multiWindowUnsub?.();
    this.detachBackendLoss?.();
    this.cancelFlyTransition();
    this.stopSunStudy();
    this.scheduler.dispose();
    this.marks.mountDomContainer(null);
    this.backend?.dispose();
    this.backend = null;
    this.selectionListeners.clear();
    this.recoveryListeners.clear();
  }
}
