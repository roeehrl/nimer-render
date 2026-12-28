import type { Vec2Tuple } from '../types.js';
import type { CameraController } from '../camera.js';
import type { SnapCandidate2D } from '../math/bvh.js';
import type { FullScreenMode } from '../multiwindow/syncBus.js';

export type InputDeviceKind = 'mouse' | 'touch' | 'pen';

export interface PointerInputEvent {
  pointerId: number;
  pointerType: InputDeviceKind;
  x: number;
  y: number;
  /** 0 = primary/left, 1 = middle, 2 = right */
  button?: number;
  buttons?: number;
  pressure?: number;
  shiftKey?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  timestampMs: number;
}

export interface WheelInputEvent {
  x: number;
  y: number;
  deltaY: number;
  timestampMs: number;
}

export interface KeyInputEvent {
  key: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
}

export interface MagnifierLensState {
  visible: boolean;
  pointerType: InputDeviceKind;
  /** Raw finger / pen contact position in canvas CSS pixels. */
  contactScreen: Vec2Tuple;
  /** Offset lens position above contact so finger/thumb never occludes the crosshair. */
  lensCenterScreen: Vec2Tuple;
  worldPoint: Vec2Tuple;
  zoomFactor: number;
  snapRadiusPx: number;
  activeSnap: SnapCandidate2D | null;
  /** Multiple nearby snaps so the user can choose from a disambiguation list (DESIGN.md §9). */
  nearbySnaps: SnapCandidate2D[];
}

export interface GestureCallbacks {
  onSelectTap?: (ev: { screenX: number; screenY: number; pointerType: InputDeviceKind; shiftKey: boolean }) => void;
  onToolPointerDown?: (ev: {
    screenX: number;
    screenY: number;
    world2D: Vec2Tuple;
    pointerType: InputDeviceKind;
    toolId: string;
    snap: SnapCandidate2D | null;
  }) => void;
  onToolPointerMove?: (ev: {
    screenX: number;
    screenY: number;
    world2D: Vec2Tuple;
    pointerType: InputDeviceKind;
    toolId: string;
    snap: SnapCandidate2D | null;
  }) => void;
  onToolPointerUp?: (ev: {
    screenX: number;
    screenY: number;
    world2D: Vec2Tuple;
    pointerType: InputDeviceKind;
    toolId: string;
    snap: SnapCandidate2D | null;
  }) => void;
  onToolCancel?: (toolId: string) => void;
  onTwoFingerTapUndo?: () => void;
  onContextMenu?: (ev: { screenX: number; screenY: number; pointerType: InputDeviceKind }) => void;
  onMagnifierChange?: (state: MagnifierLensState) => void;
  onFullScreenModeChange?: (mode: FullScreenMode) => void;
  onUserCameraInput?: () => void;
  querySnaps?: (screenX: number, screenY: number, radiusPx: number) => SnapCandidate2D[];
}

interface TrackedTouch {
  pointerId: number;
  startX: number;
  startY: number;
  x: number;
  y: number;
  downMs: number;
  maxTravelPx: number;
}

/**
 * Unified Mouse, Touch & Pen Gesture + Snap Magnifier State Machine (DESIGN.md §9 & §18):
 * - Idle (`activeToolId === null`): 1-finger drag orbits in 3D / pans in 2D; tap selects.
 * - Tool running (`activeToolId !== null`): 1-finger or pen works the tool; palette view-turn button turns view.
 * - Simultaneous Pen + Touch: Pen draws/drives the active tool WHILE 2 fingers pan & pinch-zoom the sheet!
 * - 2-finger tap -> Undo.
 * - Long press (>= 450 ms stationary) -> Context Menu (matching mouse right-click).
 * - Adaptive snap catch radius (`touch = 26 px`, `pen = 12 px`, `mouse = 8 px`) + Magnifier Lens emitter.
 * - Fullscreen / Clean-screen keyboard shortcuts (`F11`, `Ctrl/Cmd+Shift+F`, `F10`, `Esc` cancels tool first!).
 */
export class GestureAndSnapController {
  private readonly camera: CameraController;
  private readonly callbacks: GestureCallbacks;

  private activeToolId: string | null = null;
  private paletteViewTurnMode = false;
  private fullScreenMode: FullScreenMode = 'normal';

  private readonly snapRadiiPx: Record<InputDeviceKind, number> = {
    mouse: 8,
    pen: 12,
    touch: 26,
  };
  private readonly longPressThresholdMs: number;

  // Independent pen & mouse vs touch tracking so pen draws concurrently with 2-finger pan/zoom!
  private activePen: {
    pointerId: number;
    startX: number;
    startY: number;
    x: number;
    y: number;
    downMs: number;
    maxTravelPx: number;
    longPressFired: boolean;
  } | null = null;

  private activeMouse: {
    pointerId: number;
    button: number;
    startX: number;
    startY: number;
    x: number;
    y: number;
    maxTravelPx: number;
  } | null = null;

  private readonly touches = new Map<number, TrackedTouch>();
  private twoFingerGesture: {
    active: boolean;
    prevCenterX: number;
    prevCenterY: number;
    prevSpan: number;
    maxFingerCount: number;
    downMs: number;
    maxTravelPx: number;
    hadTwoSimultaneous: boolean;
  } | null = null;

  private singleTouchLongPressFired = false;

  constructor(
    camera: CameraController,
    callbacks: GestureCallbacks = {},
    options?: {
      longPressThresholdMs?: number;
      snapRadiiPx?: Partial<Record<InputDeviceKind, number>>;
    }
  ) {
    this.camera = camera;
    this.callbacks = callbacks;
    this.longPressThresholdMs = options?.longPressThresholdMs ?? 450;
    if (options?.snapRadiiPx) {
      Object.assign(this.snapRadiiPx, options.snapRadiiPx);
    }
  }

  getActiveTool(): string | null {
    return this.activeToolId;
  }

  setActiveTool(toolId: string | null): void {
    this.activeToolId = toolId;
    if (!toolId) {
      this.paletteViewTurnMode = false;
    }
  }

  setPaletteViewTurnMode(enabled: boolean): void {
    this.paletteViewTurnMode = enabled;
  }

  getFullScreenMode(): FullScreenMode {
    return this.fullScreenMode;
  }

  setFullScreenMode(mode: FullScreenMode): void {
    if (this.fullScreenMode !== mode) {
      this.fullScreenMode = mode;
      this.callbacks.onFullScreenModeChange?.(mode);
    }
  }

  getSnapRadiusPx(pointerType: InputDeviceKind): number {
    return this.snapRadiiPx[pointerType];
  }

  handlePointerDown(ev: PointerInputEvent): void {
    if (ev.pointerType === 'mouse') {
      const btn = ev.button ?? 0;
      if (btn === 2) {
        this.callbacks.onContextMenu?.({
          screenX: ev.x,
          screenY: ev.y,
          pointerType: 'mouse',
        });
        return;
      }
      this.activeMouse = {
        pointerId: ev.pointerId,
        button: btn,
        startX: ev.x,
        startY: ev.y,
        x: ev.x,
        y: ev.y,
        maxTravelPx: 0,
      };
      if (btn === 0 && this.activeToolId && !this.paletteViewTurnMode) {
        const snap = this.updateMagnifierAndSnap(ev.x, ev.y, 'mouse', false);
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerDown?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'mouse',
          toolId: this.activeToolId,
          snap,
        });
      }
      return;
    }

    if (ev.pointerType === 'pen') {
      this.activePen = {
        pointerId: ev.pointerId,
        startX: ev.x,
        startY: ev.y,
        x: ev.x,
        y: ev.y,
        downMs: ev.timestampMs,
        maxTravelPx: 0,
        longPressFired: false,
      };
      if (this.activeToolId && !this.paletteViewTurnMode) {
        const snap = this.updateMagnifierAndSnap(ev.x, ev.y, 'pen', true);
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerDown?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'pen',
          toolId: this.activeToolId,
          snap,
        });
      }
      return;
    }

    // Touch input
    this.touches.set(ev.pointerId, {
      pointerId: ev.pointerId,
      startX: ev.x,
      startY: ev.y,
      x: ev.x,
      y: ev.y,
      downMs: ev.timestampMs,
      maxTravelPx: 0,
    });

    if (this.touches.size === 1) {
      this.singleTouchLongPressFired = false;
      this.twoFingerGesture = {
        active: false,
        prevCenterX: ev.x,
        prevCenterY: ev.y,
        prevSpan: 0,
        maxFingerCount: 1,
        downMs: ev.timestampMs,
        maxTravelPx: 0,
        hadTwoSimultaneous: false,
      };

      // Only start single-finger tool action if pen is NOT already driving the tool
      if (this.activeToolId && !this.paletteViewTurnMode && !this.activePen) {
        const snap = this.updateMagnifierAndSnap(ev.x, ev.y, 'touch', true);
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerDown?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'touch',
          toolId: this.activeToolId,
          snap,
        });
      }
    } else if (this.touches.size === 2) {
      // Transition to 2-finger pan/pinch!
      // If a single finger (NOT pen!) had tentatively touched down on an active tool, cancel that tentative finger stroke
      // while leaving any active PEN stroke completely uninterrupted!
      if (this.activeToolId && !this.paletteViewTurnMode && !this.activePen) {
        this.hideMagnifier('touch');
      }
      const [t0, t1] = Array.from(this.touches.values());
      const cx = (t0!.x + t1!.x) * 0.5;
      const cy = (t0!.y + t1!.y) * 0.5;
      const span = Math.hypot(t1!.x - t0!.x, t1!.y - t0!.y);
      this.twoFingerGesture = {
        active: true,
        prevCenterX: cx,
        prevCenterY: cy,
        prevSpan: Math.max(1, span),
        maxFingerCount: Math.max(2, this.twoFingerGesture?.maxFingerCount ?? 2),
        downMs: this.twoFingerGesture?.downMs ?? ev.timestampMs,
        maxTravelPx: this.twoFingerGesture?.maxTravelPx ?? 0,
        hadTwoSimultaneous: true,
      };
    } else if (this.twoFingerGesture) {
      this.twoFingerGesture.maxFingerCount = Math.max(
        this.twoFingerGesture.maxFingerCount,
        this.touches.size
      );
    }
  }

  handlePointerMove(ev: PointerInputEvent): void {
    if (ev.pointerType === 'mouse') {
      if (!this.activeMouse || this.activeMouse.pointerId !== ev.pointerId) {
        // Hover snap update with mouse
        if (this.activeToolId) {
          this.updateMagnifierAndSnap(ev.x, ev.y, 'mouse', false);
        }
        return;
      }
      const dx = ev.x - this.activeMouse.x;
      const dy = ev.y - this.activeMouse.y;
      this.activeMouse.x = ev.x;
      this.activeMouse.y = ev.y;
      this.activeMouse.maxTravelPx = Math.max(
        this.activeMouse.maxTravelPx,
        Math.hypot(ev.x - this.activeMouse.startX, ev.y - this.activeMouse.startY)
      );

      if (this.activeMouse.button === 1 || ev.shiftKey) {
        this.callbacks.onUserCameraInput?.();
        this.camera.panByPixels(dx, dy);
        return;
      }

      if (this.activeToolId && !this.paletteViewTurnMode) {
        const snap = this.updateMagnifierAndSnap(ev.x, ev.y, 'mouse', false);
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerMove?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'mouse',
          toolId: this.activeToolId,
          snap,
        });
      } else {
        this.driveSinglePointerViewTurn(dx, dy);
      }
      return;
    }

    if (ev.pointerType === 'pen') {
      if (!this.activePen || this.activePen.pointerId !== ev.pointerId) return;
      const dx = ev.x - this.activePen.x;
      const dy = ev.y - this.activePen.y;
      this.activePen.x = ev.x;
      this.activePen.y = ev.y;
      this.activePen.maxTravelPx = Math.max(
        this.activePen.maxTravelPx,
        Math.hypot(ev.x - this.activePen.startX, ev.y - this.activePen.startY)
      );

      if (
        !this.activePen.longPressFired &&
        this.activePen.maxTravelPx <= 10 &&
        ev.timestampMs - this.activePen.downMs >= this.longPressThresholdMs
      ) {
        this.activePen.longPressFired = true;
        this.callbacks.onContextMenu?.({ screenX: ev.x, screenY: ev.y, pointerType: 'pen' });
        return;
      }

      if (this.activeToolId && !this.paletteViewTurnMode) {
        const snap = this.updateMagnifierAndSnap(ev.x, ev.y, 'pen', true);
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerMove?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'pen',
          toolId: this.activeToolId,
          snap,
        });
      } else {
        this.driveSinglePointerViewTurn(dx, dy);
      }
      return;
    }

    // Touch move
    const t = this.touches.get(ev.pointerId);
    if (!t) return;
    const dx = ev.x - t.x;
    const dy = ev.y - t.y;
    t.x = ev.x;
    t.y = ev.y;
    const travel = Math.hypot(ev.x - t.startX, ev.y - t.startY);
    t.maxTravelPx = Math.max(t.maxTravelPx, travel);
    if (this.twoFingerGesture) {
      this.twoFingerGesture.maxTravelPx = Math.max(this.twoFingerGesture.maxTravelPx, travel);
    }

    if (this.touches.size >= 2 && this.twoFingerGesture) {
      const [t0, t1] = Array.from(this.touches.values());
      const cx = (t0!.x + t1!.x) * 0.5;
      const cy = (t0!.y + t1!.y) * 0.5;
      const span = Math.max(1, Math.hypot(t1!.x - t0!.x, t1!.y - t0!.y));

      const panDx = cx - this.twoFingerGesture.prevCenterX;
      const panDy = cy - this.twoFingerGesture.prevCenterY;
      const zoomRatio = span / Math.max(1, this.twoFingerGesture.prevSpan);

      this.twoFingerGesture.prevCenterX = cx;
      this.twoFingerGesture.prevCenterY = cy;
      this.twoFingerGesture.prevSpan = span;

      this.callbacks.onUserCameraInput?.();
      if (Math.abs(panDx) > 0.01 || Math.abs(panDy) > 0.01) {
        this.camera.panByPixels(panDx, panDy);
      }
      if (Math.abs(zoomRatio - 1.0) > 1e-3) {
        this.camera.zoomAtScreenPoint(zoomRatio, cx, cy);
      }

      // If pen is simultaneously down and drawing, re-emit its new world coordinates as sheet moves beneath it!
      if (this.activePen && this.activeToolId && !this.paletteViewTurnMode) {
        const snap = this.updateMagnifierAndSnap(this.activePen.x, this.activePen.y, 'pen', true);
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(this.activePen.x, this.activePen.y);
        this.callbacks.onToolPointerMove?.({
          screenX: this.activePen.x,
          screenY: this.activePen.y,
          world2D,
          pointerType: 'pen',
          toolId: this.activeToolId,
          snap,
        });
      }
      return;
    }

    if (this.touches.size === 1 && !this.twoFingerGesture?.hadTwoSimultaneous) {
      if (
        !this.singleTouchLongPressFired &&
        t.maxTravelPx <= 10 &&
        ev.timestampMs - t.downMs >= this.longPressThresholdMs
      ) {
        this.singleTouchLongPressFired = true;
        this.hideMagnifier('touch');
        this.callbacks.onContextMenu?.({ screenX: ev.x, screenY: ev.y, pointerType: 'touch' });
        return;
      }

      if (this.singleTouchLongPressFired) return;

      if (this.activeToolId && !this.paletteViewTurnMode && !this.activePen) {
        const snap = this.updateMagnifierAndSnap(ev.x, ev.y, 'touch', true);
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerMove?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'touch',
          toolId: this.activeToolId,
          snap,
        });
      } else if (!this.activePen) {
        this.driveSinglePointerViewTurn(dx, dy);
      }
    }
  }

  /**
   * Checks stationary hold time at `nowMs` so callers can trigger long-press even when no move event fires.
   */
  pollLongPress(nowMs: number): boolean {
    if (
      this.activePen &&
      !this.activePen.longPressFired &&
      this.activePen.maxTravelPx <= 10 &&
      nowMs - this.activePen.downMs >= this.longPressThresholdMs
    ) {
      this.activePen.longPressFired = true;
      this.hideMagnifier('pen');
      this.callbacks.onContextMenu?.({
        screenX: this.activePen.x,
        screenY: this.activePen.y,
        pointerType: 'pen',
      });
      return true;
    }

    if (
      this.touches.size === 1 &&
      !this.twoFingerGesture?.hadTwoSimultaneous &&
      !this.singleTouchLongPressFired
    ) {
      const t = Array.from(this.touches.values())[0]!;
      if (t.maxTravelPx <= 10 && nowMs - t.downMs >= this.longPressThresholdMs) {
        this.singleTouchLongPressFired = true;
        this.hideMagnifier('touch');
        this.callbacks.onContextMenu?.({
          screenX: t.x,
          screenY: t.y,
          pointerType: 'touch',
        });
        return true;
      }
    }
    return false;
  }

  handlePointerUp(ev: PointerInputEvent): void {
    if (ev.pointerType === 'mouse') {
      if (!this.activeMouse || this.activeMouse.pointerId !== ev.pointerId) return;
      const wasTap = this.activeMouse.maxTravelPx <= 5 && this.activeMouse.button === 0;
      this.activeMouse = null;

      if (this.activeToolId && !this.paletteViewTurnMode) {
        const snap = this.updateMagnifierAndSnap(ev.x, ev.y, 'mouse', false);
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerUp?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'mouse',
          toolId: this.activeToolId,
          snap,
        });
      } else if (wasTap) {
        this.callbacks.onSelectTap?.({
          screenX: ev.x,
          screenY: ev.y,
          pointerType: 'mouse',
          shiftKey: Boolean(ev.shiftKey),
        });
      }
      return;
    }

    if (ev.pointerType === 'pen') {
      if (!this.activePen || this.activePen.pointerId !== ev.pointerId) return;
      const penState = this.activePen;
      this.activePen = null;
      this.hideMagnifier('pen');

      if (penState.longPressFired) return;

      if (this.activeToolId && !this.paletteViewTurnMode) {
        const snaps = this.callbacks.querySnaps?.(ev.x, ev.y, this.snapRadiiPx.pen) ?? [];
        const snap = snaps[0] ?? null;
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerUp?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'pen',
          toolId: this.activeToolId,
          snap,
        });
      } else if (penState.maxTravelPx <= 6) {
        this.callbacks.onSelectTap?.({
          screenX: ev.x,
          screenY: ev.y,
          pointerType: 'pen',
          shiftKey: Boolean(ev.shiftKey),
        });
      }
      return;
    }

    // Touch release
    const released = this.touches.get(ev.pointerId);
    if (!released) return;
    this.touches.delete(ev.pointerId);

    if (this.touches.size === 0) {
      this.hideMagnifier('touch');
      const g = this.twoFingerGesture;
      this.twoFingerGesture = null;

      // Two-finger tap -> Undo (DESIGN.md §9)
      if (
        g &&
        g.hadTwoSimultaneous &&
        g.maxFingerCount === 2 &&
        ev.timestampMs - g.downMs <= 300 &&
        g.maxTravelPx <= 18
      ) {
        this.callbacks.onTwoFingerTapUndo?.();
        return;
      }

      if (g?.hadTwoSimultaneous || this.singleTouchLongPressFired) {
        return;
      }

      if (this.activeToolId && !this.paletteViewTurnMode && !this.activePen) {
        const snaps = this.callbacks.querySnaps?.(ev.x, ev.y, this.snapRadiiPx.touch) ?? [];
        const snap = snaps[0] ?? null;
        const world2D = snap ? snap.point : this.camera.screenToWorld2D(ev.x, ev.y);
        this.callbacks.onToolPointerUp?.({
          screenX: ev.x,
          screenY: ev.y,
          world2D,
          pointerType: 'touch',
          toolId: this.activeToolId,
          snap,
        });
      } else if (released.maxTravelPx <= 10) {
        this.callbacks.onSelectTap?.({
          screenX: ev.x,
          screenY: ev.y,
          pointerType: 'touch',
          shiftKey: Boolean(ev.shiftKey),
        });
      }
    }
  }

  handleWheel(ev: WheelInputEvent): void {
    this.callbacks.onUserCameraInput?.();
    const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
    this.camera.zoomAtScreenPoint(factor, ev.x, ev.y);
  }

  /**
   * Keyboard shortcuts for Full Screen (`F11` / `Ctrl/Cmd+Shift+F`), Clean Screen (`F10`),
   * and `Escape` (`DESIGN.md` §9: "Esc cancels the running tool first, and leaves only when no tool is running").
   */
  handleKeyDown(ev: KeyInputEvent): boolean {
    if (
      ev.key === 'F11' ||
      ((ev.ctrlKey || ev.metaKey) && ev.shiftKey && ev.key.toLowerCase() === 'f')
    ) {
      this.setFullScreenMode(this.fullScreenMode === 'normal' ? 'fullscreen' : 'normal');
      return true;
    }

    if (ev.key === 'F10') {
      this.setFullScreenMode(
        this.fullScreenMode === 'clean_screen' ? 'fullscreen' : 'clean_screen'
      );
      return true;
    }

    if (ev.key === 'Escape') {
      if (this.activeToolId !== null) {
        const cancelled = this.activeToolId;
        this.activeToolId = null;
        this.paletteViewTurnMode = false;
        this.callbacks.onToolCancel?.(cancelled);
        return true;
      }
      if (this.fullScreenMode !== 'normal') {
        this.setFullScreenMode('normal');
        return true;
      }
    }
    return false;
  }

  private driveSinglePointerViewTurn(dx: number, dy: number): void {
    if (Math.abs(dx) < 0.01 && Math.abs(dy) < 0.01) return;
    this.callbacks.onUserCameraInput?.();
    if (this.camera.getState().mode === '3d') {
      this.camera.orbit(dx * 0.0075, dy * 0.0075);
    } else {
      this.camera.panByPixels(dx, dy);
    }
  }

  private updateMagnifierAndSnap(
    screenX: number,
    screenY: number,
    pointerType: InputDeviceKind,
    showLens: boolean
  ): SnapCandidate2D | null {
    const radiusPx = this.snapRadiiPx[pointerType];
    const nearbySnaps = this.callbacks.querySnaps?.(screenX, screenY, radiusPx) ?? [];
    const activeSnap = nearbySnaps[0] ?? null;
    const worldPoint = activeSnap ? activeSnap.point : this.camera.screenToWorld2D(screenX, screenY);

    if (this.callbacks.onMagnifierChange) {
      const yOffset = pointerType === 'touch' ? -72 : pointerType === 'pen' ? -48 : 0;
      this.callbacks.onMagnifierChange({
        visible: showLens,
        pointerType,
        contactScreen: [screenX, screenY],
        lensCenterScreen: [screenX, Math.max(36, screenY + yOffset)],
        worldPoint,
        zoomFactor: pointerType === 'touch' ? 2.5 : 2.0,
        snapRadiusPx: radiusPx,
        activeSnap,
        nearbySnaps,
      });
    }
    return activeSnap;
  }

  private hideMagnifier(pointerType: InputDeviceKind): void {
    this.callbacks.onMagnifierChange?.({
      visible: false,
      pointerType,
      contactScreen: [0, 0],
      lensCenterScreen: [0, 0],
      worldPoint: [0, 0],
      zoomFactor: 1,
      snapRadiusPx: this.snapRadiiPx[pointerType],
      activeSnap: null,
      nearbySnaps: [],
    });
  }
}
