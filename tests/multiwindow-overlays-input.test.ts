import { describe, expect, it } from 'vitest';
import {
  AssistantCursorController,
  type BroadcastChannelLike,
  CameraController,
  CompanionMarkLayer,
  GestureAndSnapController,
  type MagnifierLensState,
  MemoryJournalStorage,
  type MessagePortLike,
  MultiWindowDocumentNode,
  SharedWorkerSyncHub,
  type SyncWireMessage,
} from '../src/index.js';

function createInMemoryMessagePortPair(): [MessagePortLike, MessagePortLike] {
  let portA!: MessagePortLike;
  let portB!: MessagePortLike;
  portA = {
    onmessage: null,
    postMessage(msg: SyncWireMessage) {
      portB.onmessage?.({ data: structuredClone(msg) });
    },
  };
  portB = {
    onmessage: null,
    postMessage(msg: SyncWireMessage) {
      portA.onmessage?.({ data: structuredClone(msg) });
    },
  };
  return [portA, portB];
}

class InMemoryBroadcastBus {
  private readonly channels = new Map<string, Set<BroadcastChannelLike>>();

  createChannel = (name: string): BroadcastChannelLike => {
    let group = this.channels.get(name);
    if (!group) {
      group = new Set();
      this.channels.set(name, group);
    }
    const ch: BroadcastChannelLike = {
      onmessage: null,
      postMessage: (msg: SyncWireMessage) => {
        for (const peer of group!) {
          if (peer !== ch) {
            peer.onmessage?.({ data: structuredClone(msg) });
          }
        }
      },
      close: () => {
        group!.delete(ch);
      },
    };
    group.add(ch);
    return ch;
  };
}

describe('Multi-Window Sync (SharedWorker + BroadcastChannel Failover), Companion Marks, Dual Cursor & Gestures', () => {
  it('synchronizes live edits, author-scoped undo, detached panels, and linked/unlinked selection over SharedWorker', () => {
    const hub = new SharedWorkerSyncHub();
    const [hubPort1, clientPort1] = createInMemoryMessagePortPair();
    const [hubPort2, clientPort2] = createInMemoryMessagePortPair();
    hub.connectPort(hubPort1);
    hub.connectPort(hubPort2);

    const cam2D = new CameraController({ mode: '2d', target: [0, 0, 0], orthoHeight: 20 }).getState();
    const cam3D = new CameraController({ mode: '3d', position: [15, -15, 12], target: [0, 0, 0] }).getState();

    // Monitor 1: 2D Plan; Monitor 2: 3D Model in Full Screen (?full=1)
    const win1 = new MultiWindowDocumentNode({
      windowId: 'win-plan-1',
      documentId: 'doc-42',
      openedAtMs: 1000,
      initialCamera: cam2D,
      initialSheet: 'GroundFloor',
      sharedWorker: { port: clientPort1 },
    });
    const win2 = new MultiWindowDocumentNode({
      windowId: 'win-3d-2',
      documentId: 'doc-42',
      openedAtMs: 1050,
      initialCamera: cam3D,
      initialSheet: '3DModel',
      initialFullScreenUrlSearch: '?full=1',
      sharedWorker: { port: clientPort2 },
    });

    expect(win2.getWindowViewState().fullScreenMode).toBe('fullscreen');
    expect(win1.getWindowViewState().camera.mode).toBe('2d');
    expect(win2.getWindowViewState().camera.mode).toBe('3d');

    // User edit in Window 1 + Assistant 2-step run in Window 2
    win1.submitOperation({
      opId: 'op-u1',
      author: 'user',
      command: 'wall.move',
      forwardPayload: { dx: 0.2 },
      inversePayload: { dx: -0.2 },
      baseVersionHash: 'v0',
      resultVersionHash: 'v1',
      timestampMs: 1100,
    });
    win2.submitOperation({
      opId: 'op-a1',
      author: 'assistant',
      runId: 'run-99',
      command: 'door.widen',
      forwardPayload: { width: 0.85 },
      inversePayload: { width: 0.72 },
      baseVersionHash: 'v1',
      resultVersionHash: 'v2',
      timestampMs: 1200,
    });
    win2.submitOperation({
      opId: 'op-a2',
      author: 'assistant',
      runId: 'run-99',
      command: 'dimension.update',
      forwardPayload: { text: '85' },
      inversePayload: { text: '72' },
      baseVersionHash: 'v2',
      resultVersionHash: 'v3',
      timestampMs: 1210,
    });

    expect(win1.getDocumentSnapshot().operations).toHaveLength(3);
    expect(win2.getDocumentSnapshot().versionHash).toBe('v3');

    // Author-scoped undo: User undo undoes ONLY `op-u1` without taking back the assistant's work!
    win1.requestUndo('user');
    const opsAfterUserUndo = win2.getDocumentSnapshot().operations;
    expect(opsAfterUserUndo).toHaveLength(4);
    expect(opsAfterUserUndo[0]?.undoneBySeq).toBe(4);
    expect(opsAfterUserUndo[1]?.undoneBySeq).toBeUndefined();
    expect(opsAfterUserUndo[2]?.undoneBySeq).toBeUndefined();

    // Assistant run undo: undoes BOTH steps of `run-99` atomically in one action!
    win2.requestUndo('assistant', 'run-99');
    const opsAfterRunUndo = win1.getDocumentSnapshot().operations;
    expect(opsAfterRunUndo).toHaveLength(5);
    expect(opsAfterRunUndo[4]?.isUndoOfSeqs).toEqual([3, 2]);

    // Linked vs Unlinked selection across windows
    win1.setSelection(['wall-w1']);
    expect(win2.getEffectiveSelection()).toEqual(['wall-w1']);

    win2.setSelectionLinked(false);
    win2.setSelection(['door-d4']);
    expect(win2.getEffectiveSelection()).toEqual(['door-d4']);
    expect(win1.getEffectiveSelection()).toEqual(['wall-w1']);

    // Detaching panel to Window 2, then closing Window 2 automatically returns the panel to dock!
    win2.detachPanelToThisWindow('properties');
    expect(win1.getDocumentSnapshot().activeDockedPanels).not.toContain('properties');
    win2.close(true);
    expect(win1.getDocumentSnapshot().activeDockedPanels).toContain('properties');

    win1.close(true);
  });

  it('elects BroadcastChannel leader and performs zero-loss leader takeover on both graceful close and crash', () => {
    const bus = new InMemoryBroadcastBus();
    const journal = new MemoryJournalStorage();
    const cam = new CameraController().getState();

    const winA = new MultiWindowDocumentNode({
      windowId: 'win-A',
      documentId: 'doc-bc',
      openedAtMs: 1000,
      initialCamera: cam,
      createBroadcastChannel: bus.createChannel,
      journalStorage: journal,
      leaderTimeoutMs: 500,
    });
    const winB = new MultiWindowDocumentNode({
      windowId: 'win-B',
      documentId: 'doc-bc',
      openedAtMs: 2000,
      initialCamera: cam,
      createBroadcastChannel: bus.createChannel,
      journalStorage: journal,
      leaderTimeoutMs: 500,
    });
    const winC = new MultiWindowDocumentNode({
      windowId: 'win-C',
      documentId: 'doc-bc',
      openedAtMs: 3000,
      initialCamera: cam,
      createBroadcastChannel: bus.createChannel,
      journalStorage: journal,
      leaderTimeoutMs: 500,
    });

    expect(winA.isLeader).toBe(true);
    expect(winB.isLeader).toBe(false);
    expect(winC.isLeader).toBe(false);

    // Follower winC submits edit -> routed through leader winA -> replicated to all & persisted to journal
    winC.submitOperation({
      opId: 'op-1',
      author: 'user',
      command: 'line.draw',
      forwardPayload: { a: [0, 0], b: [5, 0] },
      inversePayload: null,
      baseVersionHash: 'v0',
      resultVersionHash: 'v1',
      timestampMs: 2100,
    });
    expect(winA.getDocumentSnapshot().versionHash).toBe('v1');
    expect(winB.getDocumentSnapshot().versionHash).toBe('v1');

    // 1. Graceful close of leader winA -> winB seamlessly promotes itself to leader!
    winA.close(true);
    expect(winB.isLeader).toBe(true);
    expect(winC.leaderWindowId).toBe('win-B');
    expect(winB.getDocumentSnapshot().operations).toHaveLength(1);

    // Commit second operation under new leader winB
    winC.submitOperation({
      opId: 'op-2',
      author: 'user',
      command: 'wall.draw',
      forwardPayload: { id: 'w2' },
      inversePayload: null,
      baseVersionHash: 'v1',
      resultVersionHash: 'v2',
      timestampMs: 2500,
    });
    expect(winC.getDocumentSnapshot().versionHash).toBe('v2');

    // 2. Abrupt crash of winB (no GOODBYE) -> winC detects heartbeat timeout and takes over from journal!
    winB.sendHeartbeat(3000);
    winB.close(false);
    expect(winC.checkLeaderHealth(3600)).toBe(true);
    expect(winC.isLeader).toBe(true);
    expect(winC.getDocumentSnapshot().operations).toHaveLength(2);
    expect(winC.getDocumentSnapshot().versionHash).toBe('v2');

    winC.close(true);
  });

  it('projects Hebrew companion marks to HarfBuzz HTML labels and disengages assistant camera-follow on user pan without pausing', () => {
    const cam = new CameraController({ mode: '2d', target: [5, 5, 0], orthoHeight: 10 });
    cam.setViewport(800, 600);

    const marks = new CompanionMarkLayer();
    marks.upsertMark({
      id: 'm-pin',
      kind: 'numbered_pin',
      persistence: 'temporary',
      author: 'assistant',
      points: [[5, 5, 0]],
      pinNumber: 1,
      text: 'רוחב פתח 72 ס״מ — נדרש 80 ס״מ',
    });
    marks.upsertMark({
      id: 'm-arrow',
      kind: 'arrow',
      persistence: 'temporary',
      author: 'assistant',
      points: [
        [3, 5, 0],
        [5, 5, 0],
      ],
    });
    marks.upsertMark({
      id: 'm-cloud',
      kind: 'markup_cloud',
      persistence: 'stored',
      author: 'user',
      points: [
        [2, 2, 0],
        [6, 2, 0],
        [6, 6, 0],
        [2, 6, 0],
      ],
      text: 'תיקון 1',
    });

    const projected = marks.project(cam);
    expect(projected.labels.length).toBe(2);
    const pinLabel = projected.labels.find((l) => l.markId === 'm-pin')!;
    expect(pinLabel.dir).toBe('auto');
    expect(pinLabel.unicodeBidi).toBe('plaintext');
    expect(pinLabel.screenX).toBeCloseTo(400, 1);
    expect(pinLabel.screenY).toBeCloseTo(300, 1);

    // Clearing temporary marks leaves stored annotations intact
    expect(marks.clearTemporaryMarks()).toBe(2);
    expect(marks.listMarks()).toHaveLength(1);
    expect(marks.listMarks()[0]?.id).toBe('m-cloud');

    // Concurrent Assistant Cursor & Camera-Follow Disengagement
    const assistant = new AssistantCursorController();
    assistant.startRun('run-fix-1', 6, true);
    expect(assistant.state).toBe('running');
    expect(assistant.isFollowingCamera).toBe(true);

    // Assistant moves camera -> succeeds while follow is active
    expect(assistant.applyAssistantCameraMove(cam, { target: [10, 10, 0], position: [10, 10, 100] })).toBe(true);
    expect(cam.getState().target[0]).toBe(10);

    // User moves camera or types -> immediately disengages follow, NEVER pauses the run!
    assistant.notifyUserCameraInteraction();
    assistant.notifyUserConcurrentEdit();
    expect(assistant.isFollowingCamera).toBe(false);
    expect(assistant.state).toBe('running');

    // Assistant tries to move camera while disengaged -> ignored so user's view is never hijacked!
    expect(assistant.applyAssistantCameraMove(cam, { target: [99, 99, 0] })).toBe(false);
    expect(cam.getState().target[0]).toBe(10);

    // Record recomputed step note in Hebrew & English
    assistant.recordStepOutcome({
      stepIndex: 4,
      outcome: 'recomputed',
      message: {
        he: 'שלב 4 חושב מחדש: הזזתם את הדלת',
        en: 'Step 4 recomputed: you moved the door',
      },
    });
    expect(assistant.getSnapshot(cam).stepNotes).toHaveLength(1);

    // User presses "Follow" -> re-engages camera follow; only Pause button pauses the run
    assistant.setCursorAndPreview([25, 30, 0], 5);
    assistant.engageFollow(cam);
    expect(assistant.isFollowingCamera).toBe(true);
    expect(cam.getState().target).toEqual([25, 30, 0]);

    assistant.pauseByButton();
    expect(assistant.state).toBe('paused');
    assistant.resumeByButton();
    expect(assistant.state).toBe('running');
  });

  it('disambiguates simultaneous Pen drawing + 2-finger pan/zoom, 2-finger tap undo, long-press menu, wider touch snap & Esc tool/fullscreen order', () => {
    const cam = new CameraController({ mode: '2d', target: [0, 0, 0], orthoHeight: 20 });
    cam.setViewport(800, 800);

    const toolEvents: string[] = [];
    let undoCount = 0;
    let contextMenus = 0;
    let cancelledTool: string | null = null;
    let lastLens: MagnifierLensState | null = null;

    const gestures = new GestureAndSnapController(cam, {
      onToolPointerDown: (e) => toolEvents.push(`down:${e.pointerType}:${e.snap?.kind ?? 'free'}`),
      onToolPointerMove: (e) => toolEvents.push(`move:${e.pointerType}:${e.world2D[0].toFixed(1)}`),
      onToolPointerUp: (e) => toolEvents.push(`up:${e.pointerType}`),
      onToolCancel: (id) => {
        cancelledTool = id;
      },
      onTwoFingerTapUndo: () => {
        undoCount++;
      },
      onContextMenu: () => {
        contextMenus++;
      },
      onMagnifierChange: (s) => {
        lastLens = s;
      },
      querySnaps: (_sx, _sy, radiusPx) =>
        radiusPx >= 20
          ? [
              { kind: 'endpoint', point: [2, 2], distance: 0.1, pickId: 1 },
              { kind: 'midpoint', point: [2.1, 2], distance: 0.2, pickId: 1 },
            ]
          : [],
    });

    // 1. Touch snap uses wider 26px catch radius and emits offset MagnifierLensState with multi-snap list
    gestures.setActiveTool('wall.draw');
    expect(gestures.getSnapRadiusPx('touch')).toBeGreaterThan(gestures.getSnapRadiusPx('mouse') * 2);

    gestures.handlePointerDown({ pointerId: 1, pointerType: 'touch', x: 400, y: 400, timestampMs: 100 });
    expect(toolEvents[0]).toBe('down:touch:endpoint');
    expect(lastLens!.visible).toBe(true);
    expect(lastLens!.lensCenterScreen[1]).toBeLessThan(400); // offset above finger!
    expect(lastLens!.nearbySnaps).toHaveLength(2);
    gestures.handlePointerUp({ pointerId: 1, pointerType: 'touch', x: 400, y: 400, timestampMs: 140 });
    expect(lastLens!.visible).toBe(false);

    // 2. Simultaneous Pen drawing WHILE 2 fingers pan & pinch-zoom the sheet!
    toolEvents.length = 0;
    const orthoBefore = cam.getState().orthoHeight;

    // Pen touches down and starts drawing a wall
    gestures.handlePointerDown({ pointerId: 10, pointerType: 'pen', x: 400, y: 400, timestampMs: 200 });
    gestures.handlePointerMove({ pointerId: 10, pointerType: 'pen', x: 440, y: 400, timestampMs: 220 });

    // While Pen (pointerId 10) is STILL DOWN, two fingers touch and pinch-zoom + pan!
    gestures.handlePointerDown({ pointerId: 21, pointerType: 'touch', x: 200, y: 300, timestampMs: 230 });
    gestures.handlePointerDown({ pointerId: 22, pointerType: 'touch', x: 300, y: 300, timestampMs: 235 });
    gestures.handlePointerMove({ pointerId: 21, pointerType: 'touch', x: 150, y: 320, timestampMs: 260 });
    gestures.handlePointerMove({ pointerId: 22, pointerType: 'touch', x: 350, y: 320, timestampMs: 260 });
    gestures.handlePointerUp({ pointerId: 21, pointerType: 'touch', x: 150, y: 320, timestampMs: 280 });
    gestures.handlePointerUp({ pointerId: 22, pointerType: 'touch', x: 350, y: 320, timestampMs: 280 });

    // Camera zoomed in (`span` grew 100 -> 200) AND Pen continued drawing cleanly and finishes on pen-up!
    expect(cam.getState().orthoHeight).toBeLessThan(orthoBefore);
    gestures.handlePointerMove({ pointerId: 10, pointerType: 'pen', x: 500, y: 400, timestampMs: 300 });
    gestures.handlePointerUp({ pointerId: 10, pointerType: 'pen', x: 500, y: 400, timestampMs: 320 });

    expect(toolEvents[0]).toBe('down:pen:free');
    expect(toolEvents[toolEvents.length - 1]).toBe('up:pen');

    // 3. Two-finger tap -> Undo
    gestures.handlePointerDown({ pointerId: 31, pointerType: 'touch', x: 200, y: 200, timestampMs: 500 });
    gestures.handlePointerDown({ pointerId: 32, pointerType: 'touch', x: 280, y: 200, timestampMs: 510 });
    gestures.handlePointerUp({ pointerId: 31, pointerType: 'touch', x: 202, y: 201, timestampMs: 610 });
    gestures.handlePointerUp({ pointerId: 32, pointerType: 'touch', x: 281, y: 200, timestampMs: 615 });
    expect(undoCount).toBe(1);

    // 4. Long press (>= 450ms stationary) -> Context Menu
    gestures.setActiveTool(null);
    gestures.handlePointerDown({ pointerId: 41, pointerType: 'touch', x: 300, y: 300, timestampMs: 1000 });
    expect(gestures.pollLongPress(1200)).toBe(false);
    expect(gestures.pollLongPress(1460)).toBe(true);
    expect(contextMenus).toBe(1);
    gestures.handlePointerUp({ pointerId: 41, pointerType: 'touch', x: 300, y: 300, timestampMs: 1500 });

    // 5. Fullscreen (F11), Clean Screen (F10), and Esc cancels active tool FIRST before leaving Fullscreen!
    gestures.setActiveTool('line.draw');
    gestures.handleKeyDown({ key: 'F11' });
    expect(gestures.getFullScreenMode()).toBe('fullscreen');

    gestures.handleKeyDown({ key: 'F10' });
    expect(gestures.getFullScreenMode()).toBe('clean_screen');

    // First Esc cancels `line.draw` and stays in clean_screen!
    gestures.handleKeyDown({ key: 'Escape' });
    expect(cancelledTool).toBe('line.draw');
    expect(gestures.getActiveTool()).toBeNull();
    expect(gestures.getFullScreenMode()).toBe('clean_screen');

    // Second Esc (with no tool running) exits full screen back to normal!
    gestures.handleKeyDown({ key: 'Escape' });
    expect(gestures.getFullScreenMode()).toBe('normal');
  });
});
