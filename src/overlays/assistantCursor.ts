import type { Vec2Tuple, Vec3Tuple, Vec4Tuple } from '../types.js';
import type { CameraController, CameraState } from '../camera.js';

export type AssistantRunState = 'idle' | 'planned' | 'running' | 'paused' | 'stopped' | 'done' | 'undone';

export interface AssistantToolPreview {
  toolId: string;
  stepLabel: { he: string; en: string };
  rubberBandPoints: Vec3Tuple[];
  ghostOutlinePoints?: Vec3Tuple[];
}

export interface AssistantStepLogEntry {
  stepIndex: number;
  outcome: 'applied' | 'recomputed' | 'skipped';
  message: { he: string; en: string };
}

export interface AssistantCursorSnapshot {
  visible: boolean;
  nameBadge: { he: string; en: string };
  colorRgba: Vec4Tuple;
  worldPosition: Vec3Tuple;
  screenPosition: Vec2Tuple | null;
  followingCamera: boolean;
  runId: string | null;
  runState: AssistantRunState;
  currentStep: number;
  totalSteps: number;
  toolPreview: AssistantToolPreview | null;
  stepNotes: readonly AssistantStepLogEntry[];
}

/**
 * Concurrent Assistant Cursor, Tool Preview & Camera-Follow State Machine (DESIGN.md §14 & §17):
 * - "The person and the assistant work at the same time, on the same draft."
 * - "Typing, drawing or moving the view does not stop the run, and the run does not take the cursor
 *    or the view away from someone who is working: its own cursor has another colour and its name,
 *    and it stops moving the view once the person has moved it, until they press 'follow'."
 * - "Only the Pause button (השהיה) pauses the run."
 */
export class AssistantCursorController {
  private visible = false;
  private nameBadge = { he: 'העוזר', en: 'Assistant' };
  private colorRgba: Vec4Tuple = [0.486, 0.227, 0.929, 1.0]; // distinct violet #7C3AED
  private worldPosition: Vec3Tuple = [0, 0, 0];
  private followingCamera = true;
  private applyingAssistantCamera = false;

  private runId: string | null = null;
  private runState: AssistantRunState = 'idle';
  private currentStep = 0;
  private totalSteps = 0;
  private toolPreview: AssistantToolPreview | null = null;
  private stepNotes: AssistantStepLogEntry[] = [];

  private readonly listeners = new Set<(snap: AssistantCursorSnapshot) => void>();
  private readonly onInvalidate?: () => void;

  constructor(options?: {
    nameBadge?: { he: string; en: string };
    colorRgba?: Vec4Tuple;
    initialFollow?: boolean;
    onInvalidate?: () => void;
  }) {
    if (options?.nameBadge) this.nameBadge = { ...options.nameBadge };
    if (options?.colorRgba) this.colorRgba = [...options.colorRgba];
    if (options?.initialFollow !== undefined) this.followingCamera = options.initialFollow;
    this.onInvalidate = options?.onInvalidate;
  }

  get isFollowingCamera(): boolean {
    return this.followingCamera;
  }

  get state(): AssistantRunState {
    return this.runState;
  }

  onChange(fn: (snap: AssistantCursorSnapshot) => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  startRun(runId: string, totalSteps: number, autoFollow = true): void {
    this.runId = runId;
    this.totalSteps = Math.max(0, totalSteps);
    this.currentStep = 0;
    this.runState = 'running';
    this.visible = true;
    this.followingCamera = autoFollow;
    this.stepNotes = [];
    this.emit();
  }

  /**
   * Explicit Pause button (`השהיה`) action — the ONLY way a run enters `'paused'` (DESIGN.md §14 & §17).
   */
  pauseByButton(): void {
    if (this.runState === 'running') {
      this.runState = 'paused';
      this.emit();
    }
  }

  resumeByButton(): void {
    if (this.runState === 'paused') {
      this.runState = 'running';
      this.emit();
    }
  }

  stopRun(): void {
    if (this.runState === 'running' || this.runState === 'paused' || this.runState === 'planned') {
      this.runState = 'stopped';
      this.toolPreview = null;
      this.emit();
    }
  }

  completeRun(): void {
    this.runState = 'done';
    this.currentStep = this.totalSteps;
    this.toolPreview = null;
    this.emit();
  }

  markRunUndone(): void {
    this.runState = 'undone';
    this.toolPreview = null;
    this.visible = false;
    this.emit();
  }

  /**
   * Moves the assistant's own cursor & active tool preview without touching the user's pointer.
   */
  setCursorAndPreview(
    worldPosition: Vec3Tuple,
    stepIndex?: number,
    preview?: AssistantToolPreview | null
  ): void {
    this.visible = true;
    this.worldPosition = [...worldPosition];
    if (stepIndex !== undefined) this.currentStep = stepIndex;
    if (preview !== undefined) this.toolPreview = preview;
    this.emit();
  }

  /**
   * Records a step outcome, including live recomputation or skipping when the user concurrently edited
   * an entity the step was about to use (`DESIGN.md` §17: "שלב 4 חושב מחדש", "שלב 6 דולג").
   */
  recordStepOutcome(entry: AssistantStepLogEntry): void {
    this.currentStep = Math.max(this.currentStep, entry.stepIndex);
    this.stepNotes.push(entry);
    this.emit();
  }

  /**
   * Called whenever the assistant wants to move the camera to show its current step.
   * Steers `camera` ONLY if `followingCamera` is currently engaged!
   */
  applyAssistantCameraMove(camera: CameraController, nextState: Partial<CameraState>): boolean {
    if (!this.followingCamera) {
      return false;
    }
    this.applyingAssistantCamera = true;
    try {
      camera.setState(nextState);
    } finally {
      this.applyingAssistantCamera = false;
    }
    return true;
  }

  /**
   * Called the instant the user moves their view (pan, orbit, zoom) or types/draws.
   * Moving the view immediately disengages camera follow (`followingCamera = false`)
   * WITHOUT pausing the assistant's run!
   */
  notifyUserCameraInteraction(): void {
    if (this.applyingAssistantCamera) return;
    if (this.followingCamera) {
      this.followingCamera = false;
      this.emit();
    }
  }

  /**
   * User concurrently typed or edited geometry: does NOT pause the run (DESIGN.md §17).
   */
  notifyUserConcurrentEdit(): void {
    // Explicitly preserves `this.runState` ('running' stays 'running').
  }

  /**
   * User explicitly pressed the "Follow" (`מעקב`) button to re-engage camera follow.
   */
  engageFollow(camera?: CameraController): void {
    this.followingCamera = true;
    if (camera) {
      this.applyingAssistantCamera = true;
      try {
        const cur = camera.getState();
        const delta = [
          this.worldPosition[0] - cur.target[0],
          this.worldPosition[1] - cur.target[1],
          this.worldPosition[2] - cur.target[2],
        ] as const;
        camera.setState({
          target: [...this.worldPosition],
          position: [
            cur.position[0] + delta[0],
            cur.position[1] + delta[1],
            cur.position[2] + delta[2],
          ],
        });
      } finally {
        this.applyingAssistantCamera = false;
      }
    }
    this.emit();
  }

  hideCursor(): void {
    this.visible = false;
    this.toolPreview = null;
    this.emit();
  }

  getSnapshot(camera?: CameraController, zeroToOneDepth = false): AssistantCursorSnapshot {
    let screenPosition: Vec2Tuple | null = null;
    if (camera && this.visible) {
      const proj = camera.worldToScreen(this.worldPosition, zeroToOneDepth);
      if (proj.visible) {
        screenPosition = [proj.x, proj.y];
      }
    }
    return {
      visible: this.visible,
      nameBadge: { ...this.nameBadge },
      colorRgba: [...this.colorRgba],
      worldPosition: [...this.worldPosition],
      screenPosition,
      followingCamera: this.followingCamera,
      runId: this.runId,
      runState: this.runState,
      currentStep: this.currentStep,
      totalSteps: this.totalSteps,
      toolPreview: this.toolPreview,
      stepNotes: [...this.stepNotes],
    };
  }

  private emit(): void {
    this.onInvalidate?.();
    const snap = this.getSnapshot();
    for (const fn of this.listeners) fn(snap);
  }
}
