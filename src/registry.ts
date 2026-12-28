import type { RenderStyle3D } from './types.js';

export type DirtyFlag =
  | 'camera'
  | 'geometry'
  | 'style'
  | 'section'
  | 'solar'
  | 'selection'
  | 'compare'
  | 'overlay';

export interface RenderPassDescriptor {
  id: string;
  dimension: '2d' | '3d' | 'both';
  /** Execution order (ascending). */
  order: number;
  inputs: readonly string[];
  outputs: readonly string[];
  /** Which 3D styles activate this pass (if `dimension` includes `'3d'`). Empty/omitted = all styles. */
  styles3D?: readonly RenderStyle3D[];
  description: {
    he: string;
    en: string;
  };
}

/**
 * Registry of render passes per DESIGN.md §7:
 * "Render passes: Inputs, outputs, order. A style is a list of passes."
 */
export class RenderPassRegistry {
  private readonly passes = new Map<string, RenderPassDescriptor>();

  register(descriptor: RenderPassDescriptor): void {
    this.passes.set(descriptor.id, descriptor);
  }

  unregister(id: string): boolean {
    return this.passes.delete(id);
  }

  get(id: string): RenderPassDescriptor | undefined {
    return this.passes.get(id);
  }

  listAll(): RenderPassDescriptor[] {
    return Array.from(this.passes.values()).sort((a, b) => a.order - b.order);
  }

  resolvePipeline(mode: '2d' | '3d', style3D: RenderStyle3D): RenderPassDescriptor[] {
    return this.listAll().filter((p) => {
      if (p.dimension !== 'both' && p.dimension !== mode) return false;
      if (mode === '3d' && p.styles3D && p.styles3D.length > 0) {
        return p.styles3D.includes(style3D);
      }
      return true;
    });
  }
}

export function createDefaultPassRegistry(): RenderPassRegistry {
  const reg = new RenderPassRegistry();

  // 2D Passes
  reg.register({
    id: '2d.hatch_and_fill',
    dimension: '2d',
    order: 100,
    inputs: ['batches_2d.triangles_xy', 'batches_2d.hatch', 'camera'],
    outputs: ['color_buffer', 'pick_buffer'],
    description: {
      he: 'מילוי מצולעים, קווקווים פרוצדורליים ומיסוך Wipeout לפי סדר שרטוט',
      en: 'Filled polygons, procedural hatch shaders, and draw-order wipeout masks',
    },
  });
  reg.register({
    id: '2d.lines',
    dimension: '2d',
    order: 200,
    inputs: ['batches_2d.lines_xy', 'batches_2d.dash_params', 'camera'],
    outputs: ['color_buffer', 'pick_buffer'],
    description: {
      he: 'קווים ופולילקווים בעובי אמיתי, חיבורי פינות וסוגי קו מרוסקים/טקסטואליים',
      en: 'Instanced batched lines and polylines with true line weights, joins, and dashed/text linetypes',
    },
  });
  reg.register({
    id: '2d.analytical_curves',
    dimension: '2d',
    order: 300,
    inputs: ['batches_2d.arcs', 'camera'],
    outputs: ['color_buffer', 'pick_buffer'],
    description: {
      he: 'קשתות, מעגלים ואליפסות אנליטיים חדים בכל רמת תקריב',
      en: 'Analytical GPU arc, circle, and ellipse SDF pass smooth at arbitrary zoom',
    },
  });
  reg.register({
    id: '2d.glyph_text',
    dimension: '2d',
    order: 400,
    inputs: ['batches_2d.glyphs', 'glyph_atlas', 'camera'],
    outputs: ['color_buffer', 'pick_buffer'],
    description: {
      he: 'טקסט SDF וקווי מתאר SHX עם תמיכה בעברית דו־כיוונית',
      en: 'SDF and SHX outline glyph batch pass',
    },
  });
  reg.register({
    id: '2d.compare',
    dimension: '2d',
    order: 500,
    inputs: ['before_display_list', 'current_display_list', 'compare_config'],
    outputs: ['color_buffer'],
    description: {
      he: 'השוואת לפני ואחרי: מחיצה נגררת, שכבת רפאים מקווקוות או תצוגה כפולה',
      en: 'Compare pass: swipe divider, dashed blue ghost overlay, or linked side-by-side',
    },
  });

  // 3D Passes
  reg.register({
    id: '3d.solar_shadow_map',
    dimension: '3d',
    order: 100,
    inputs: ['batches_3d', 'solar_position', 'section_planes'],
    outputs: ['shadow_depth_texture'],
    styles3D: ['shaded', 'white', 'sketchy'],
    description: {
      he: 'מפת צללים כיוונית לפי מיקום השמש האסטרונומי',
      en: 'Directional solar shadow depth map pass',
    },
  });
  reg.register({
    id: '3d.opaque_and_style',
    dimension: '3d',
    order: 200,
    inputs: ['batches_3d', 'shadow_depth_texture', 'section_planes', 'camera'],
    outputs: ['color_buffer', 'normal_depth_buffer', 'stencil_buffer', 'pick_buffer'],
    styles3D: ['shaded', 'white', 'hidden_line', 'sketchy'],
    description: {
      he: 'רינדור גופים תלת־ממדיים בסגנון מוצלל, מודל לבן, קו נסתר או סקיצה',
      en: '3D opaque surface pass for shaded, white clay, hidden-line, and sketchy base',
    },
  });
  reg.register({
    id: '3d.xray_translucent',
    dimension: '3d',
    order: 250,
    inputs: ['batches_3d', 'section_planes', 'camera'],
    outputs: ['color_buffer', 'pick_buffer'],
    styles3D: ['xray'],
    description: {
      he: 'תצוגת רנטגן שקופה למחצה עם קווי שלד מלאים',
      en: 'X-ray translucent ghost pass with unoccluded structural edges',
    },
  });
  reg.register({
    id: '3d.section_caps',
    dimension: '3d',
    order: 300,
    inputs: ['stencil_buffer', 'section_planes', 'batches_3d.cut_hatch'],
    outputs: ['color_buffer'],
    description: {
      he: 'מילוי מישורי חתך עם קווקוו החומר של כל אלמנט חתוך',
      en: 'Stencil-capped section plane fills carrying element material hatches',
    },
  });
  reg.register({
    id: '3d.feature_and_sketchy_edges',
    dimension: '3d',
    order: 400,
    inputs: ['normal_depth_buffer', 'batches_3d.edge_indices_u32', 'sketchy_config'],
    outputs: ['color_buffer'],
    styles3D: ['white', 'hidden_line', 'xray', 'sketchy'],
    description: {
      he: 'קווי צללית, פרופילים, הארכות קו בפינות ודעיכת עומק',
      en: 'Silhouette/profile edges, corner line extensions, and depth-cued strokes',
    },
  });

  // Shared Overlays
  reg.register({
    id: 'shared.selection_and_overlays',
    dimension: 'both',
    order: 900,
    inputs: ['selection_set', 'companion_marks', 'assistant_cursor'],
    outputs: ['color_buffer', 'dom_overlay'],
    description: {
      he: 'הדגשת בחירה, סימוני העוזר בתוויות HTML לעברית וסמן העוזר המקבילי',
      en: 'Selection outlines, HarfBuzz-shaped HTML companion marks, and concurrent assistant cursor',
    },
  });

  return reg;
}

export interface FrameSchedulerHooks {
  requestFrame?: (cb: (timestampMs: number) => void) => number;
  cancelFrame?: (handle: number) => void;
}

/**
 * Strict Draw-on-Demand Scheduler (DESIGN.md §7 & §8):
 * "Work when nothing moves: None."
 * Never spins an idle `requestAnimationFrame` loop! Only schedules a frame when at least
 * one dirty flag is marked or a bounded transition (fly-to / sun-study) is active.
 */
export class RenderScheduler {
  private readonly dirty = new Set<DirtyFlag>();
  private pendingHandle: number | null = null;
  private activeAnimations = 0;
  private renderedFrames = 0;
  private readonly reqFrame: (cb: (ts: number) => void) => number;
  private readonly canFrame: (id: number) => void;
  private readonly onRenderFrame: (dirtyFlags: ReadonlySet<DirtyFlag>, timestampMs: number) => void;

  constructor(
    onRenderFrame: (dirtyFlags: ReadonlySet<DirtyFlag>, timestampMs: number) => void,
    hooks?: FrameSchedulerHooks
  ) {
    this.onRenderFrame = onRenderFrame;
    this.reqFrame =
      hooks?.requestFrame ??
      (typeof globalThis.requestAnimationFrame === 'function'
        ? (cb) => globalThis.requestAnimationFrame(cb)
        : (cb) => setTimeout(() => cb(Date.now()), 16) as unknown as number);
    this.canFrame =
      hooks?.cancelFrame ??
      (typeof globalThis.cancelAnimationFrame === 'function'
        ? (id) => globalThis.cancelAnimationFrame(id)
        : (id) => clearTimeout(id));
  }

  get frameCount(): number {
    return this.renderedFrames;
  }

  /**
   * True when zero frames are scheduled and zero animations are running (0% CPU/GPU idle work).
   */
  get isIdle(): boolean {
    return this.pendingHandle === null && this.dirty.size === 0 && this.activeAnimations === 0;
  }

  invalidate(flag: DirtyFlag = 'camera'): void {
    this.dirty.add(flag);
    this.scheduleIfNeeded();
  }

  beginAnimation(): () => void {
    this.activeAnimations++;
    this.dirty.add('camera');
    this.scheduleIfNeeded();
    let ended = false;
    return () => {
      if (ended) return;
      ended = true;
      this.activeAnimations = Math.max(0, this.activeAnimations - 1);
    };
  }

  private scheduleIfNeeded(): void {
    if (this.pendingHandle !== null) return;
    this.pendingHandle = this.reqFrame((ts) => {
      this.pendingHandle = null;
      this.flushNow(ts);
      if (this.activeAnimations > 0) {
        this.dirty.add('camera');
        this.scheduleIfNeeded();
      }
    });
  }

  /**
   * Synchronously renders if dirty (or unconditionally if `force = true`), cancelling any queued rAF.
   */
  flushNow(timestampMs = Date.now(), force = false): boolean {
    if (this.pendingHandle !== null) {
      this.canFrame(this.pendingHandle);
      this.pendingHandle = null;
    }
    if (!force && this.dirty.size === 0) {
      return false;
    }
    const snapshot = new Set(this.dirty);
    if (snapshot.size === 0) snapshot.add('camera');
    this.dirty.clear();
    this.renderedFrames++;
    this.onRenderFrame(snapshot, timestampMs);
    return true;
  }

  dispose(): void {
    if (this.pendingHandle !== null) {
      this.canFrame(this.pendingHandle);
      this.pendingHandle = null;
    }
    this.dirty.clear();
    this.activeAnimations = 0;
  }
}
