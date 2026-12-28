import type { Vec2Tuple, Vec3Tuple, Vec4Tuple } from '../types.js';
import type { CameraController } from '../camera.js';

/**
 * Temporary companion mark kinds (`editor_mark`) and stored annotation kinds (`editor_annotate`)
 * per DESIGN.md §8 & §17.
 */
export type TemporaryMarkKind =
  | 'outline'
  | 'arrow'
  | 'numbered_pin'
  | 'callout'
  | 'measured_dimension'
  | 'tinted_region'
  | 'ghost_shape';

export type StoredAnnotationKind = 'pinned_comment' | 'markup_cloud' | 'sheet_note';

export type CompanionMarkKind = TemporaryMarkKind | StoredAnnotationKind;

export interface CompanionMark {
  id: string;
  kind: CompanionMarkKind;
  /** `temporary` marks come from `editor_mark`; `stored` annotations come from `editor_annotate`. */
  persistence: 'temporary' | 'stored';
  author: 'assistant' | 'user' | 'guide';
  /** World-space anchor points (Z=0 for 2D sheets; Z-up metres for 3D models). Never mirrored! */
  points: Vec3Tuple[];
  color?: Vec4Tuple;
  /** Optional pin number for `numbered_pin`. */
  pinNumber?: number;
  /** Bilingual or plain text label shaped natively by browser HarfBuzz via DOM overlay. */
  text?: string;
  /** Optional formatted measurement value (e.g. `"72 ס״מ (נדרש 80 ס״מ)"`). */
  dimensionText?: string;
  entityId?: string;
  dashed?: boolean;
}

export interface ProjectedVectorStroke {
  markId: string;
  kind: CompanionMarkKind;
  polylineScreen: Vec2Tuple[];
  closed: boolean;
  filled: boolean;
  dashed: boolean;
  color: Vec4Tuple;
  strokeWidthPx: number;
}

export interface DomLabelDescriptor {
  markId: string;
  kind: CompanionMarkKind;
  screenX: number;
  screenY: number;
  text: string;
  badgeNumber?: number;
  /** Always `'auto'` so Hebrew shapes RTL via HarfBuzz while numbers/English runs shape LTR. */
  dir: 'auto';
  unicodeBidi: 'plaintext';
  accentRgba: Vec4Tuple;
  visible: boolean;
}

const DEFAULT_MARK_COLOR: Vec4Tuple = [0.486, 0.227, 0.929, 1.0]; // #7C3AED companion violet

/**
 * Generates scalloped CAD revision-cloud arcs approximated cleanly in screen coordinates
 * around a bounding polygon for `markup_cloud` annotations.
 */
function buildRevisionCloudScreenPoints(corners: readonly Vec2Tuple[], chordPx = 16): Vec2Tuple[] {
  if (corners.length < 2) return [...corners];
  const out: Vec2Tuple[] = [];
  const n = corners.length;
  for (let i = 0; i < n; i++) {
    const a = corners[i]!;
    const b = corners[(i + 1) % n]!;
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dist = Math.hypot(dx, dy);
    if (dist < 1) continue;
    const steps = Math.max(1, Math.round(dist / chordPx));
    const nx = -dy / dist;
    const ny = dx / dist;
    const bulge = chordPx * 0.38;

    for (let s = 0; s < steps; s++) {
      const t0 = s / steps;
      const t1 = (s + 0.5) / steps;
      const p0: Vec2Tuple = [a[0] + dx * t0, a[1] + dy * t0];
      const pm: Vec2Tuple = [
        a[0] + dx * t1 + nx * bulge,
        a[1] + dy * t1 + ny * bulge,
      ];
      out.push(p0, pm);
    }
  }
  return out;
}

/**
 * Manages temporary companion marks (`editor_mark`) and stored annotations (`editor_annotate`).
 * Projects world anchors without mirroring while emitting HarfBuzz-ready HTML/DOM labels
 * (`DESIGN.md` §8: "Pins and labels that are not part of the drawing are ordinary page text,
 * so the browser shapes the Hebrew").
 */
export class CompanionMarkLayer {
  private readonly marks = new Map<string, CompanionMark>();
  private mountedContainer: HTMLElement | null = null;
  private readonly domNodes = new Map<string, HTMLElement>();
  private readonly onInvalidate?: () => void;

  constructor(onInvalidate?: () => void) {
    this.onInvalidate = onInvalidate;
  }

  upsertMark(mark: CompanionMark): void {
    this.marks.set(mark.id, {
      ...mark,
      points: mark.points.map((p) => [...p] as Vec3Tuple),
      color: mark.color ? ([...mark.color] as Vec4Tuple) : undefined,
    });
    this.onInvalidate?.();
  }

  removeMark(id: string): boolean {
    const existed = this.marks.delete(id);
    if (existed) {
      this.removeDomNode(id);
      this.onInvalidate?.();
    }
    return existed;
  }

  clearTemporaryMarks(author?: CompanionMark['author']): number {
    let removed = 0;
    for (const [id, m] of this.marks) {
      if (m.persistence === 'temporary' && (!author || m.author === author)) {
        this.marks.delete(id);
        this.removeDomNode(id);
        removed++;
      }
    }
    if (removed > 0) this.onInvalidate?.();
    return removed;
  }

  clearStoredAnnotations(): number {
    let removed = 0;
    for (const [id, m] of this.marks) {
      if (m.persistence === 'stored') {
        this.marks.delete(id);
        this.removeDomNode(id);
        removed++;
      }
    }
    if (removed > 0) this.onInvalidate?.();
    return removed;
  }

  listMarks(): CompanionMark[] {
    return Array.from(this.marks.values());
  }

  /**
   * Projects all active marks through `camera` (un-mirrored!) into vector strokes + HTML label descriptors.
   */
  project(
    camera: CameraController,
    zeroToOneDepth = false
  ): {
    strokes: ProjectedVectorStroke[];
    labels: DomLabelDescriptor[];
  } {
    const strokes: ProjectedVectorStroke[] = [];
    const labels: DomLabelDescriptor[] = [];

    for (const mark of this.marks.values()) {
      if (mark.points.length === 0) continue;
      const color = mark.color ?? DEFAULT_MARK_COLOR;
      const projected = mark.points.map((pt) => camera.worldToScreen(pt, zeroToOneDepth));
      const anyVisible = projected.some((p) => p.visible);
      const pts2d: Vec2Tuple[] = projected.map((p) => [p.x, p.y]);

      switch (mark.kind) {
        case 'outline':
        case 'ghost_shape': {
          strokes.push({
            markId: mark.id,
            kind: mark.kind,
            polylineScreen: pts2d,
            closed: pts2d.length >= 3,
            filled: false,
            dashed: mark.kind === 'ghost_shape' || Boolean(mark.dashed),
            color,
            strokeWidthPx: mark.kind === 'outline' ? 2.5 : 1.75,
          });
          break;
        }
        case 'tinted_region': {
          strokes.push({
            markId: mark.id,
            kind: mark.kind,
            polylineScreen: pts2d,
            closed: true,
            filled: true,
            dashed: false,
            color: [color[0], color[1], color[2], Math.min(color[3], 0.22)],
            strokeWidthPx: 1.5,
          });
          break;
        }
        case 'arrow': {
          if (pts2d.length >= 2) {
            strokes.push({
              markId: mark.id,
              kind: 'arrow',
              polylineScreen: pts2d,
              closed: false,
              filled: false,
              dashed: Boolean(mark.dashed),
              color,
              strokeWidthPx: 2.25,
            });
            const tip = pts2d[pts2d.length - 1]!;
            const prev = pts2d[pts2d.length - 2]!;
            const ang = Math.atan2(tip[1] - prev[1], tip[0] - prev[0]);
            const headLen = 11;
            const wing1: Vec2Tuple = [
              tip[0] - headLen * Math.cos(ang - 0.45),
              tip[1] - headLen * Math.sin(ang - 0.45),
            ];
            const wing2: Vec2Tuple = [
              tip[0] - headLen * Math.cos(ang + 0.45),
              tip[1] - headLen * Math.sin(ang + 0.45),
            ];
            strokes.push({
              markId: `${mark.id}:head`,
              kind: 'arrow',
              polylineScreen: [wing1, tip, wing2],
              closed: false,
              filled: false,
              dashed: false,
              color,
              strokeWidthPx: 2.25,
            });
          }
          break;
        }
        case 'measured_dimension': {
          if (pts2d.length >= 2) {
            const p0 = pts2d[0]!;
            const p1 = pts2d[1]!;
            strokes.push({
              markId: mark.id,
              kind: 'measured_dimension',
              polylineScreen: [p0, p1],
              closed: false,
              filled: false,
              dashed: false,
              color,
              strokeWidthPx: 1.8,
            });
            const midX = (p0[0] + p1[0]) * 0.5;
            const midY = (p0[1] + p1[1]) * 0.5;
            const labelText = mark.dimensionText ?? mark.text ?? '';
            if (labelText) {
              labels.push({
                markId: mark.id,
                kind: mark.kind,
                screenX: midX,
                screenY: midY - 10,
                text: labelText,
                dir: 'auto',
                unicodeBidi: 'plaintext',
                accentRgba: color,
                visible: anyVisible,
              });
            }
          }
          break;
        }
        case 'markup_cloud': {
          strokes.push({
            markId: mark.id,
            kind: 'markup_cloud',
            polylineScreen: buildRevisionCloudScreenPoints(pts2d),
            closed: true,
            filled: false,
            dashed: false,
            color,
            strokeWidthPx: 2.0,
          });
          break;
        }
        case 'numbered_pin':
        case 'callout':
        case 'pinned_comment':
        case 'sheet_note': {
          if (mark.kind === 'callout' && pts2d.length >= 2) {
            strokes.push({
              markId: `${mark.id}:leader`,
              kind: 'callout',
              polylineScreen: [pts2d[0]!, pts2d[1]!],
              closed: false,
              filled: false,
              dashed: false,
              color,
              strokeWidthPx: 1.75,
            });
          }
          break;
        }
      }

      if (
        mark.kind !== 'measured_dimension' &&
        (mark.text !== undefined || mark.pinNumber !== undefined)
      ) {
        const anchor =
          mark.kind === 'callout' && pts2d.length >= 2 ? pts2d[1]! : pts2d[0]!;
        labels.push({
          markId: mark.id,
          kind: mark.kind,
          screenX: anchor[0],
          screenY: anchor[1],
          text: mark.text ?? (mark.pinNumber !== undefined ? String(mark.pinNumber) : ''),
          badgeNumber: mark.pinNumber,
          dir: 'auto',
          unicodeBidi: 'plaintext',
          accentRgba: color,
          visible: anyVisible,
        });
      }
    }

    if (this.mountedContainer) {
      this.syncDomLabels(labels);
    }

    return { strokes, labels };
  }

  /**
   * Attaches an ordinary HTML overlay container above the canvas.
   * Ensures `dir="ltr"` positioning on the overlay coordinate frame (so physical `(x, y)` coordinates
   * are never mirrored by an RTL page!) while setting `dir="auto"` and `unicode-bidi: plaintext`
   * on each label node so browser HarfBuzz shapes Hebrew text naturally right-to-left.
   */
  mountDomContainer(container: HTMLElement | null): void {
    this.clearAllDomNodes();
    this.mountedContainer = container;
    if (container) {
      container.setAttribute('dir', 'ltr');
      container.style.position = 'absolute';
      container.style.inset = '0';
      container.style.pointerEvents = 'none';
      container.style.overflow = 'hidden';
    }
  }

  private syncDomLabels(labels: readonly DomLabelDescriptor[]): void {
    if (!this.mountedContainer || typeof document === 'undefined') return;
    const activeIds = new Set<string>();

    for (const lbl of labels) {
      activeIds.add(lbl.markId);
      let el = this.domNodes.get(lbl.markId);
      if (!el) {
        el = document.createElement('div');
        el.dataset.markId = lbl.markId;
        el.setAttribute('dir', 'auto');
        el.style.position = 'absolute';
        el.style.unicodeBidi = 'plaintext';
        el.style.transform = 'translate(-50%, -100%)';
        el.style.padding = '3px 8px';
        el.style.borderRadius = '6px';
        el.style.fontSize = '12px';
        el.style.fontWeight = '600';
        el.style.whiteSpace = 'pre-wrap';
        el.style.boxShadow = '0 2px 6px rgba(15, 23, 42, 0.18)';
        this.mountedContainer.appendChild(el);
        this.domNodes.set(lbl.markId, el);
      }

      const [r, g, b, a] = lbl.accentRgba;
      const cssColor = `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, ${a})`;
      el.style.left = `${lbl.screenX.toFixed(1)}px`;
      el.style.top = `${lbl.screenY.toFixed(1)}px`;
      el.style.display = lbl.visible ? 'inline-flex' : 'none';
      el.style.backgroundColor = '#FFFFFF';
      el.style.color = '#0F172A';
      el.style.border = `1.5px solid ${cssColor}`;
      el.textContent =
        lbl.badgeNumber !== undefined && lbl.text && lbl.text !== String(lbl.badgeNumber)
          ? `${lbl.badgeNumber} · ${lbl.text}`
          : lbl.text;
    }

    for (const id of Array.from(this.domNodes.keys())) {
      if (!activeIds.has(id)) {
        this.removeDomNode(id);
      }
    }
  }

  private removeDomNode(id: string): void {
    const node = this.domNodes.get(id);
    if (node) {
      node.remove();
      this.domNodes.delete(id);
    }
  }

  private clearAllDomNodes(): void {
    for (const node of this.domNodes.values()) {
      node.remove();
    }
    this.domNodes.clear();
  }
}
