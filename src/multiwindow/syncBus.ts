import type { DisplayList, SectionPlane } from '../types.js';
import type { CameraState } from '../camera.js';

export type FullScreenMode = 'normal' | 'fullscreen' | 'clean_screen';

export interface DocumentOperationEntry {
  seq: number;
  opId: string;
  author: 'user' | 'assistant';
  /** Groups all steps of an assistant run so one action (`ביטול כל הריצה`) undoes the whole run. */
  runId?: string;
  command: string;
  forwardPayload: unknown;
  inversePayload: unknown;
  baseVersionHash: string;
  resultVersionHash: string;
  undoneBySeq?: number;
  isUndoOfSeqs?: number[];
  timestampMs: number;
}

export interface SharedDocumentSnapshot {
  documentId: string;
  versionHash: string;
  displayList: DisplayList | null;
  operations: DocumentOperationEntry[];
  sharedSelectionEntityIds: string[];
  activeDockedPanels: string[];
  detachedPanelsByWindow: Record<string, string[]>;
}

export interface LocalWindowViewState {
  windowId: string;
  openedAtMs: number;
  camera: CameraState;
  activeSheet: string;
  visibleLayers: Set<string>;
  sectionPlanes: SectionPlane[];
  fullScreenMode: FullScreenMode;
  selectionLinked: boolean;
  localSelectionEntityIds: Set<string>;
  detachedPanels: Set<string>;
}

export type SyncWireMessage =
  | {
      type: 'HELLO';
      windowId: string;
      openedAtMs: number;
      documentId: string;
    }
  | {
      type: 'GOODBYE';
      windowId: string;
      documentId: string;
    }
  | {
      type: 'HEARTBEAT';
      leaderWindowId: string;
      leaderOpenedAtMs: number;
      documentId: string;
      latestSeq: number;
      versionHash: string;
      timestampMs: number;
    }
  | {
      type: 'SNAPSHOT_SYNC';
      fromWindowId: string;
      targetWindowId?: string;
      snapshot: SharedDocumentSnapshot;
    }
  | {
      type: 'SUBMIT_OPERATION';
      fromWindowId: string;
      op: Omit<DocumentOperationEntry, 'seq'>;
      nextDisplayList?: DisplayList | null;
    }
  | {
      type: 'OPERATION_COMMITTED';
      fromWindowId: string;
      entry: DocumentOperationEntry;
      nextDisplayList?: DisplayList | null;
    }
  | {
      type: 'REQUEST_UNDO';
      fromWindowId: string;
      author: 'user' | 'assistant';
      runId?: string;
    }
  | {
      type: 'SELECTION_UPDATED';
      fromWindowId: string;
      entityIds: string[];
    }
  | {
      type: 'PANEL_DETACH';
      fromWindowId: string;
      panelId: string;
    }
  | {
      type: 'PANEL_RETURN';
      fromWindowId: string;
      panelId: string;
    };

export interface BroadcastChannelLike {
  postMessage(message: SyncWireMessage): void;
  onmessage: ((ev: { data: SyncWireMessage }) => void) | null;
  close(): void;
}

export interface MessagePortLike {
  postMessage(message: SyncWireMessage): void;
  onmessage: ((ev: { data: SyncWireMessage }) => void) | null;
  start?: () => void;
  close?: () => void;
}

export interface SharedWorkerLike {
  port: MessagePortLike;
}

export interface JournalStorageAdapter {
  load(documentId: string): SharedDocumentSnapshot | null;
  save(documentId: string, snapshot: SharedDocumentSnapshot): void;
}

/**
 * In-memory journal adapter (and browser `localStorage` adapter factory) so BroadcastChannel
 * leader failover recovers the exact operation log & snapshot when the first window closes!
 */
export class MemoryJournalStorage implements JournalStorageAdapter {
  private readonly store = new Map<string, string>();

  load(documentId: string): SharedDocumentSnapshot | null {
    const raw = this.store.get(documentId);
    if (!raw) return null;
    return deserializeSnapshot(raw);
  }

  save(documentId: string, snapshot: SharedDocumentSnapshot): void {
    this.store.set(documentId, serializeSnapshot(snapshot));
  }
}

export function createLocalStorageJournal(prefix = 'nimer:doc:'): JournalStorageAdapter {
  return {
    load(documentId: string): SharedDocumentSnapshot | null {
      if (typeof localStorage === 'undefined') return null;
      const raw = localStorage.getItem(`${prefix}${documentId}`);
      return raw ? deserializeSnapshot(raw) : null;
    },
    save(documentId: string, snapshot: SharedDocumentSnapshot): void {
      if (typeof localStorage === 'undefined') return;
      localStorage.setItem(`${prefix}${documentId}`, serializeSnapshot(snapshot));
    },
  };
}

function serializeSnapshot(snap: SharedDocumentSnapshot): string {
  // Store lightweight operation log + metadata (typed arrays serialized only when needed or omitted if large; here we preserve metadata & ops cleanly)
  return JSON.stringify({
    documentId: snap.documentId,
    versionHash: snap.versionHash,
    operations: snap.operations,
    sharedSelectionEntityIds: snap.sharedSelectionEntityIds,
    activeDockedPanels: snap.activeDockedPanels,
    detachedPanelsByWindow: snap.detachedPanelsByWindow,
  });
}

function deserializeSnapshot(raw: string): SharedDocumentSnapshot {
  const parsed = JSON.parse(raw) as Omit<SharedDocumentSnapshot, 'displayList'>;
  return {
    ...parsed,
    displayList: null,
  };
}

/**
 * Authoritative Document & Operation Log Core shared identically by `SharedWorkerHub`
 * and `BroadcastChannel` elected leaders (DESIGN.md §9 & §11).
 */
export class AuthoritativeDocumentCore {
  private snapshot: SharedDocumentSnapshot;

  constructor(documentId: string, initial?: Partial<SharedDocumentSnapshot>) {
    this.snapshot = {
      documentId,
      versionHash: initial?.versionHash ?? 'v0',
      displayList: initial?.displayList ?? null,
      operations: initial?.operations ? [...initial.operations] : [],
      sharedSelectionEntityIds: initial?.sharedSelectionEntityIds
        ? [...initial.sharedSelectionEntityIds]
        : [],
      activeDockedPanels: initial?.activeDockedPanels
        ? [...initial.activeDockedPanels]
        : ['layers', 'properties', 'findings', 'companion'],
      detachedPanelsByWindow: initial?.detachedPanelsByWindow
        ? { ...initial.detachedPanelsByWindow }
        : {},
    };
  }

  getSnapshot(): SharedDocumentSnapshot {
    return {
      ...this.snapshot,
      operations: [...this.snapshot.operations],
      sharedSelectionEntityIds: [...this.snapshot.sharedSelectionEntityIds],
      activeDockedPanels: [...this.snapshot.activeDockedPanels],
      detachedPanelsByWindow: { ...this.snapshot.detachedPanelsByWindow },
    };
  }

  replaceSnapshot(next: SharedDocumentSnapshot): void {
    this.snapshot = {
      ...next,
      displayList: next.displayList ?? this.snapshot.displayList,
      operations: [...next.operations],
      sharedSelectionEntityIds: [...next.sharedSelectionEntityIds],
      activeDockedPanels: [...next.activeDockedPanels],
      detachedPanelsByWindow: { ...next.detachedPanelsByWindow },
    };
  }

  commitOperation(
    op: Omit<DocumentOperationEntry, 'seq'>,
    nextDisplayList?: DisplayList | null
  ): DocumentOperationEntry {
    const seq = this.snapshot.operations.length + 1;
    const entry: DocumentOperationEntry = { ...op, seq };
    this.snapshot.operations.push(entry);
    this.snapshot.versionHash = entry.resultVersionHash;
    if (nextDisplayList !== undefined) {
      this.snapshot.displayList = nextDisplayList;
    }
    return entry;
  }

  /**
   * Author-scoped undo (DESIGN.md §9 & §11):
   * - "Undo is by author: a person's undo never takes back the assistant's work by surprise,
   *    and a run of the assistant is one step of its own."
   * - "Undoing a run makes a new version with the inverses; nothing is erased from the record."
   */
  commitUndo(
    author: 'user' | 'assistant',
    runId?: string,
    timestampMs = Date.now()
  ): DocumentOperationEntry | null {
    const targets: DocumentOperationEntry[] = [];

    if (author === 'assistant' && runId) {
      for (let i = this.snapshot.operations.length - 1; i >= 0; i--) {
        const op = this.snapshot.operations[i]!;
        if (op.author === 'assistant' && op.runId === runId && !op.undoneBySeq && !op.isUndoOfSeqs) {
          targets.push(op);
        }
      }
    } else {
      for (let i = this.snapshot.operations.length - 1; i >= 0; i--) {
        const op = this.snapshot.operations[i]!;
        if (op.author === author && !op.undoneBySeq && !op.isUndoOfSeqs) {
          if (author === 'assistant' && op.runId) {
            const targetRun = op.runId;
            for (let j = i; j >= 0; j--) {
              const rOp = this.snapshot.operations[j]!;
              if (rOp.author === 'assistant' && rOp.runId === targetRun && !rOp.undoneBySeq && !rOp.isUndoOfSeqs) {
                targets.push(rOp);
              }
            }
          } else {
            targets.push(op);
          }
          break;
        }
      }
    }

    if (targets.length === 0) return null;

    const seq = this.snapshot.operations.length + 1;
    const targetSeqs = targets.map((t) => t.seq);
    const restoredVersionHash = `${this.snapshot.versionHash}:undo_${seq}`;
    const undoEntry: DocumentOperationEntry = {
      seq,
      opId: `undo-${seq}`,
      author,
      runId: targets[0]?.runId,
      command: targets.length > 1 ? 'assistant.run.undo' : `${targets[0]!.command}.undo`,
      forwardPayload: targets.map((t) => t.inversePayload),
      inversePayload: targets.map((t) => t.forwardPayload).reverse(),
      baseVersionHash: this.snapshot.versionHash,
      resultVersionHash: restoredVersionHash,
      isUndoOfSeqs: targetSeqs,
      timestampMs,
    };

    for (const t of targets) {
      t.undoneBySeq = seq;
    }
    this.snapshot.operations.push(undoEntry);
    this.snapshot.versionHash = restoredVersionHash;
    return undoEntry;
  }

  setSharedSelection(entityIds: readonly string[]): void {
    this.snapshot.sharedSelectionEntityIds = Array.from(new Set(entityIds));
  }

  detachPanel(windowId: string, panelId: string): void {
    this.snapshot.activeDockedPanels = this.snapshot.activeDockedPanels.filter((p) => p !== panelId);
    const list = this.snapshot.detachedPanelsByWindow[windowId] ?? [];
    if (!list.includes(panelId)) {
      this.snapshot.detachedPanelsByWindow[windowId] = [...list, panelId];
    }
  }

  returnPanel(windowId: string, panelId: string): void {
    const list = this.snapshot.detachedPanelsByWindow[windowId] ?? [];
    this.snapshot.detachedPanelsByWindow[windowId] = list.filter((p) => p !== panelId);
    if (!this.snapshot.activeDockedPanels.includes(panelId)) {
      this.snapshot.activeDockedPanels.push(panelId);
    }
  }

  /**
   * When a detached window closes, returns all its detached panels back to their docked place (DESIGN.md §9).
   */
  handleWindowClosed(windowId: string): string[] {
    const panels = this.snapshot.detachedPanelsByWindow[windowId] ?? [];
    delete this.snapshot.detachedPanelsByWindow[windowId];
    for (const p of panels) {
      if (!this.snapshot.activeDockedPanels.includes(p)) {
        this.snapshot.activeDockedPanels.push(p);
      }
    }
    return panels;
  }
}

/**
 * Primary `SharedWorker` Host Hub holding one authoritative `AuthoritativeDocumentCore`
 * across all connected browser windows (`DESIGN.md` §9).
 */
export class SharedWorkerSyncHub {
  private readonly docs = new Map<string, AuthoritativeDocumentCore>();
  private readonly ports = new Map<string, { port: MessagePortLike; documentId: string }>();

  connectPort(port: MessagePortLike): void {
    port.start?.();
    port.onmessage = (ev) => {
      this.handleMessage(port, ev.data);
    };
  }

  private getDoc(documentId: string): AuthoritativeDocumentCore {
    let doc = this.docs.get(documentId);
    if (!doc) {
      doc = new AuthoritativeDocumentCore(documentId);
      this.docs.set(documentId, doc);
    }
    return doc;
  }

  private broadcast(documentId: string, msg: SyncWireMessage): void {
    for (const client of this.ports.values()) {
      if (client.documentId === documentId) {
        client.port.postMessage(msg);
      }
    }
  }

  private handleMessage(port: MessagePortLike, msg: SyncWireMessage): void {
    switch (msg.type) {
      case 'HELLO': {
        this.ports.set(msg.windowId, { port, documentId: msg.documentId });
        const doc = this.getDoc(msg.documentId);
        port.postMessage({
          type: 'SNAPSHOT_SYNC',
          fromWindowId: 'shared-worker',
          targetWindowId: msg.windowId,
          snapshot: doc.getSnapshot(),
        });
        break;
      }
      case 'GOODBYE': {
        this.ports.delete(msg.windowId);
        const doc = this.getDoc(msg.documentId);
        const returned = doc.handleWindowClosed(msg.windowId);
        if (returned.length > 0) {
          this.broadcast(msg.documentId, {
            type: 'SNAPSHOT_SYNC',
            fromWindowId: 'shared-worker',
            snapshot: doc.getSnapshot(),
          });
        }
        break;
      }
      case 'SUBMIT_OPERATION': {
        const client = this.ports.get(msg.fromWindowId);
        if (!client) break;
        const doc = this.getDoc(client.documentId);
        const entry = doc.commitOperation(msg.op, msg.nextDisplayList);
        this.broadcast(client.documentId, {
          type: 'OPERATION_COMMITTED',
          fromWindowId: msg.fromWindowId,
          entry,
          nextDisplayList: msg.nextDisplayList,
        });
        break;
      }
      case 'REQUEST_UNDO': {
        const client = this.ports.get(msg.fromWindowId);
        if (!client) break;
        const doc = this.getDoc(client.documentId);
        const undoEntry = doc.commitUndo(msg.author, msg.runId);
        if (undoEntry) {
          this.broadcast(client.documentId, {
            type: 'OPERATION_COMMITTED',
            fromWindowId: msg.fromWindowId,
            entry: undoEntry,
          });
        }
        break;
      }
      case 'SELECTION_UPDATED': {
        const client = this.ports.get(msg.fromWindowId);
        if (!client) break;
        const doc = this.getDoc(client.documentId);
        doc.setSharedSelection(msg.entityIds);
        this.broadcast(client.documentId, msg);
        break;
      }
      case 'PANEL_DETACH': {
        const client = this.ports.get(msg.fromWindowId);
        if (!client) break;
        const doc = this.getDoc(client.documentId);
        doc.detachPanel(msg.fromWindowId, msg.panelId);
        this.broadcast(client.documentId, {
          type: 'SNAPSHOT_SYNC',
          fromWindowId: 'shared-worker',
          snapshot: doc.getSnapshot(),
        });
        break;
      }
      case 'PANEL_RETURN': {
        const client = this.ports.get(msg.fromWindowId);
        if (!client) break;
        const doc = this.getDoc(client.documentId);
        doc.returnPanel(msg.fromWindowId, msg.panelId);
        this.broadcast(client.documentId, {
          type: 'SNAPSHOT_SYNC',
          fromWindowId: 'shared-worker',
          snapshot: doc.getSnapshot(),
        });
        break;
      }
      default:
        break;
    }
  }
}

function compareLeaderPriority(
  a: { windowId: string; openedAtMs: number },
  b: { windowId: string; openedAtMs: number }
): number {
  if (a.openedAtMs !== b.openedAtMs) return a.openedAtMs - b.openedAtMs;
  return a.windowId < b.windowId ? -1 : a.windowId > b.windowId ? 1 : 0;
}

export interface MultiWindowClientOptions {
  windowId: string;
  documentId: string;
  openedAtMs?: number;
  initialCamera: CameraState;
  initialSheet?: string;
  initialFullScreenUrlSearch?: string;
  /** Primary SharedWorker port if available. */
  sharedWorker?: SharedWorkerLike | null;
  /** Fallback BroadcastChannel factory when SharedWorker is unavailable. */
  createBroadcastChannel?: (channelName: string) => BroadcastChannelLike;
  /** Journal storage for BroadcastChannel leader failover recovery. */
  journalStorage?: JournalStorageAdapter;
  leaderTimeoutMs?: number;
}

/**
 * Per-Window Sync Client (`MultiWindowDocumentNode`) implementing DESIGN.md §9:
 * - Connects to `SharedWorker` primary transport when present, or automatically falls back
 *   to `BroadcastChannel` with deterministic leader election and zero-loss leader takeover
 *   from the saved operation log when the leader window closes!
 * - Keeps independent per-window `camera`, `activeSheet`, `visibleLayers`, `sectionPlanes`,
 *   `fullScreenMode` (`normal | fullscreen | clean_screen`), and optional unlinked selection.
 */
export class MultiWindowDocumentNode {
  readonly windowId: string;
  readonly documentId: string;
  readonly openedAtMs: number;
  readonly transportKind: 'shared-worker' | 'broadcast-channel';

  private readonly core: AuthoritativeDocumentCore;
  private readonly viewState: LocalWindowViewState;
  private readonly port: MessagePortLike | null = null;
  private readonly channel: BroadcastChannelLike | null = null;
  private readonly journal: JournalStorageAdapter | null = null;

  private isLeaderWindow = false;
  private currentLeader: { windowId: string; openedAtMs: number; lastSeenMs: number } | null = null;
  private readonly knownPeers = new Map<string, { windowId: string; openedAtMs: number; lastSeenMs: number }>();
  private readonly leaderTimeoutMs: number;
  private closed = false;

  private readonly listeners = new Set<() => void>();

  constructor(options: MultiWindowClientOptions) {
    this.windowId = options.windowId;
    this.documentId = options.documentId;
    this.openedAtMs = options.openedAtMs ?? Date.now();
    this.leaderTimeoutMs = options.leaderTimeoutMs ?? 1500;

    const initialFull: FullScreenMode =
      options.initialFullScreenUrlSearch?.includes('full=1') ? 'fullscreen' : 'normal';

    this.viewState = {
      windowId: this.windowId,
      openedAtMs: this.openedAtMs,
      camera: { ...options.initialCamera },
      activeSheet: options.initialSheet ?? 'Model',
      visibleLayers: new Set(),
      sectionPlanes: [],
      fullScreenMode: initialFull,
      selectionLinked: true,
      localSelectionEntityIds: new Set(),
      detachedPanels: new Set(),
    };

    this.journal = options.journalStorage ?? null;
    const saved = this.journal?.load(this.documentId) ?? undefined;
    this.core = new AuthoritativeDocumentCore(this.documentId, saved);

    if (options.sharedWorker) {
      this.transportKind = 'shared-worker';
      this.port = options.sharedWorker.port;
      this.port.start?.();
      this.port.onmessage = (ev) => this.onSharedWorkerMessage(ev.data);
      this.port.postMessage({
        type: 'HELLO',
        windowId: this.windowId,
        openedAtMs: this.openedAtMs,
        documentId: this.documentId,
      });
    } else {
      this.transportKind = 'broadcast-channel';
      const channelName = `nimer-doc-sync:${this.documentId}`;
      const factory =
        options.createBroadcastChannel ??
        (typeof BroadcastChannel !== 'undefined'
          ? (name: string) => new BroadcastChannel(name) as unknown as BroadcastChannelLike
          : null);

      this.knownPeers.set(this.windowId, {
        windowId: this.windowId,
        openedAtMs: this.openedAtMs,
        lastSeenMs: Date.now(),
      });

      if (factory) {
        this.channel = factory(channelName);
        this.channel.onmessage = (ev) => this.onBroadcastMessage(ev.data);
        this.electBroadcastLeader();
        this.channel.postMessage({
          type: 'HELLO',
          windowId: this.windowId,
          openedAtMs: this.openedAtMs,
          documentId: this.documentId,
        });
        if (this.isLeaderWindow) {
          this.sendHeartbeat();
        }
      } else {
        this.isLeaderWindow = true;
        this.currentLeader = {
          windowId: this.windowId,
          openedAtMs: this.openedAtMs,
          lastSeenMs: Date.now(),
        };
      }
    }
  }

  get isLeader(): boolean {
    return this.transportKind === 'broadcast-channel' ? this.isLeaderWindow : false;
  }

  get leaderWindowId(): string | null {
    return this.transportKind === 'shared-worker'
      ? 'shared-worker'
      : (this.currentLeader?.windowId ?? null);
  }

  onChange(fn: () => void): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  getDocumentSnapshot(): SharedDocumentSnapshot {
    return this.core.getSnapshot();
  }

  getWindowViewState(): Readonly<LocalWindowViewState> {
    return this.viewState;
  }

  /**
   * Effective selection in this window: shared document selection when `selectionLinked === true`,
   * or independent local selection when unlinked (`DESIGN.md` §9).
   */
  getEffectiveSelection(): string[] {
    if (this.viewState.selectionLinked) {
      return this.core.getSnapshot().sharedSelectionEntityIds;
    }
    return Array.from(this.viewState.localSelectionEntityIds);
  }

  setSelectionLinked(linked: boolean): void {
    this.viewState.selectionLinked = linked;
    if (linked) {
      this.viewState.localSelectionEntityIds = new Set(
        this.core.getSnapshot().sharedSelectionEntityIds
      );
    }
    this.emit();
  }

  setSelection(entityIds: readonly string[]): void {
    if (!this.viewState.selectionLinked) {
      this.viewState.localSelectionEntityIds = new Set(entityIds);
      this.emit();
      return;
    }

    if (this.transportKind === 'shared-worker' && this.port) {
      this.core.setSharedSelection(entityIds);
      this.port.postMessage({
        type: 'SELECTION_UPDATED',
        fromWindowId: this.windowId,
        entityIds: [...entityIds],
      });
      this.emit();
      return;
    }

    this.core.setSharedSelection(entityIds);
    if (this.isLeaderWindow) {
      this.persistJournal();
    }
    this.channel?.postMessage({
      type: 'SELECTION_UPDATED',
      fromWindowId: this.windowId,
      entityIds: [...entityIds],
    });
    this.emit();
  }

  /**
   * Per-window camera, active sheet, visible layers, and full-screen mode stay completely independent
   * across monitors (`DESIGN.md` §9).
   */
  setWindowCamera(camera: CameraState): void {
    this.viewState.camera = { ...camera };
    this.emit();
  }

  setActiveSheet(sheetName: string): void {
    this.viewState.activeSheet = sheetName;
    this.emit();
  }

  setFullScreenMode(mode: FullScreenMode): { urlQueryParam: string } {
    this.viewState.fullScreenMode = mode;
    this.emit();
    return { urlQueryParam: mode === 'normal' ? '' : '?full=1' };
  }

  submitOperation(
    op: Omit<DocumentOperationEntry, 'seq'>,
    nextDisplayList?: DisplayList | null
  ): void {
    if (this.transportKind === 'shared-worker' && this.port) {
      this.port.postMessage({
        type: 'SUBMIT_OPERATION',
        fromWindowId: this.windowId,
        op,
        nextDisplayList,
      });
      return;
    }

    if (this.isLeaderWindow) {
      const entry = this.core.commitOperation(op, nextDisplayList);
      this.persistJournal();
      this.channel?.postMessage({
        type: 'OPERATION_COMMITTED',
        fromWindowId: this.windowId,
        entry,
        nextDisplayList,
      });
      this.emit();
    } else {
      this.channel?.postMessage({
        type: 'SUBMIT_OPERATION',
        fromWindowId: this.windowId,
        op,
        nextDisplayList,
      });
    }
  }

  requestUndo(author: 'user' | 'assistant', runId?: string): void {
    if (this.transportKind === 'shared-worker' && this.port) {
      this.port.postMessage({
        type: 'REQUEST_UNDO',
        fromWindowId: this.windowId,
        author,
        runId,
      });
      return;
    }

    if (this.isLeaderWindow) {
      const entry = this.core.commitUndo(author, runId);
      if (entry) {
        this.persistJournal();
        this.channel?.postMessage({
          type: 'OPERATION_COMMITTED',
          fromWindowId: this.windowId,
          entry,
        });
        this.emit();
      }
    } else {
      this.channel?.postMessage({
        type: 'REQUEST_UNDO',
        fromWindowId: this.windowId,
        author,
        runId,
      });
    }
  }

  detachPanelToThisWindow(panelId: string): void {
    this.viewState.detachedPanels.add(panelId);
    if (this.transportKind === 'shared-worker' && this.port) {
      this.port.postMessage({ type: 'PANEL_DETACH', fromWindowId: this.windowId, panelId });
      return;
    }
    this.core.detachPanel(this.windowId, panelId);
    if (this.isLeaderWindow) this.persistJournal();
    this.channel?.postMessage({ type: 'PANEL_DETACH', fromWindowId: this.windowId, panelId });
    this.emit();
  }

  /**
   * Simulates or checks heartbeat expiry at `nowMs`, triggering automatic BroadcastChannel
   * leader takeover from the saved operation log if the previous leader crashed without `GOODBYE`.
   */
  checkLeaderHealth(nowMs = Date.now()): boolean {
    if (this.transportKind !== 'broadcast-channel' || this.closed) return this.isLeaderWindow;
    if (
      this.currentLeader &&
      this.currentLeader.windowId !== this.windowId &&
      nowMs - this.currentLeader.lastSeenMs > this.leaderTimeoutMs
    ) {
      this.knownPeers.delete(this.currentLeader.windowId);
      this.hydrateFromJournal();
      this.electBroadcastLeader(nowMs);
      if (this.isLeaderWindow) {
        this.core.handleWindowClosed(this.currentLeader?.windowId ?? '');
        this.persistJournal();
        this.broadcastSnapshot();
      }
    }
    return this.isLeaderWindow;
  }

  sendHeartbeat(nowMs = Date.now()): void {
    if (this.transportKind !== 'broadcast-channel' || !this.isLeaderWindow || this.closed) return;
    const snap = this.core.getSnapshot();
    this.channel?.postMessage({
      type: 'HEARTBEAT',
      leaderWindowId: this.windowId,
      leaderOpenedAtMs: this.openedAtMs,
      documentId: this.documentId,
      latestSeq: snap.operations.length,
      versionHash: snap.versionHash,
      timestampMs: nowMs,
    });
  }

  close(graceful = true): void {
    if (this.closed) return;
    this.closed = true;
    if (graceful) {
      if (this.transportKind === 'shared-worker' && this.port) {
        this.port.postMessage({
          type: 'GOODBYE',
          windowId: this.windowId,
          documentId: this.documentId,
        });
      } else if (this.channel) {
        if (this.isLeaderWindow) {
          this.core.handleWindowClosed(this.windowId);
          this.persistJournal();
        }
        this.channel.postMessage({
          type: 'GOODBYE',
          windowId: this.windowId,
          documentId: this.documentId,
        });
      }
    }
    this.port?.close?.();
    this.channel?.close();
    this.listeners.clear();
  }

  private onSharedWorkerMessage(msg: SyncWireMessage): void {
    if (this.closed) return;
    switch (msg.type) {
      case 'SNAPSHOT_SYNC': {
        if (msg.targetWindowId && msg.targetWindowId !== this.windowId) return;
        this.core.replaceSnapshot(msg.snapshot);
        this.emit();
        break;
      }
      case 'OPERATION_COMMITTED': {
        this.applyCommittedEntryLocally(msg.entry, msg.nextDisplayList);
        this.emit();
        break;
      }
      case 'SELECTION_UPDATED': {
        this.core.setSharedSelection(msg.entityIds);
        this.emit();
        break;
      }
      default:
        break;
    }
  }

  private onBroadcastMessage(msg: SyncWireMessage): void {
    if (this.closed) return;
    const now = Date.now();

    switch (msg.type) {
      case 'HELLO': {
        const isNewPeer = !this.knownPeers.has(msg.windowId);
        this.knownPeers.set(msg.windowId, {
          windowId: msg.windowId,
          openedAtMs: msg.openedAtMs,
          lastSeenMs: now,
        });
        this.electBroadcastLeader(now);
        // Announce ourselves back so the newcomer learns every existing peer's `(windowId, openedAtMs)` immediately
        if (isNewPeer && msg.windowId !== this.windowId) {
          this.channel?.postMessage({
            type: 'HELLO',
            windowId: this.windowId,
            openedAtMs: this.openedAtMs,
            documentId: this.documentId,
          });
        }
        if (this.isLeaderWindow) {
          this.sendHeartbeat(now);
          this.channel?.postMessage({
            type: 'SNAPSHOT_SYNC',
            fromWindowId: this.windowId,
            targetWindowId: msg.windowId,
            snapshot: this.core.getSnapshot(),
          });
        }
        break;
      }
      case 'GOODBYE': {
        const wasLeader = this.currentLeader?.windowId === msg.windowId;
        this.knownPeers.delete(msg.windowId);
        if (wasLeader) {
          this.hydrateFromJournal();
        }
        this.electBroadcastLeader(now);
        if (this.isLeaderWindow) {
          this.core.handleWindowClosed(msg.windowId);
          this.persistJournal();
          this.broadcastSnapshot();
        }
        this.emit();
        break;
      }
      case 'HEARTBEAT': {
        this.knownPeers.set(msg.leaderWindowId, {
          windowId: msg.leaderWindowId,
          openedAtMs: msg.leaderOpenedAtMs,
          lastSeenMs: msg.timestampMs,
        });
        this.electBroadcastLeader(msg.timestampMs);
        break;
      }
      case 'SNAPSHOT_SYNC': {
        if (msg.targetWindowId && msg.targetWindowId !== this.windowId) return;
        this.core.replaceSnapshot(msg.snapshot);
        this.emit();
        break;
      }
      case 'SUBMIT_OPERATION': {
        if (!this.isLeaderWindow) return;
        const entry = this.core.commitOperation(msg.op, msg.nextDisplayList);
        this.persistJournal();
        this.channel?.postMessage({
          type: 'OPERATION_COMMITTED',
          fromWindowId: this.windowId,
          entry,
          nextDisplayList: msg.nextDisplayList,
        });
        this.emit();
        break;
      }
      case 'REQUEST_UNDO': {
        if (!this.isLeaderWindow) return;
        const entry = this.core.commitUndo(msg.author, msg.runId);
        if (entry) {
          this.persistJournal();
          this.channel?.postMessage({
            type: 'OPERATION_COMMITTED',
            fromWindowId: this.windowId,
            entry,
          });
          this.emit();
        }
        break;
      }
      case 'OPERATION_COMMITTED': {
        if (msg.fromWindowId === this.windowId && this.isLeaderWindow) return;
        this.applyCommittedEntryLocally(msg.entry, msg.nextDisplayList);
        this.emit();
        break;
      }
      case 'SELECTION_UPDATED': {
        this.core.setSharedSelection(msg.entityIds);
        if (this.isLeaderWindow) this.persistJournal();
        this.emit();
        break;
      }
      case 'PANEL_DETACH': {
        this.core.detachPanel(msg.fromWindowId, msg.panelId);
        if (this.isLeaderWindow) this.persistJournal();
        this.emit();
        break;
      }
      case 'PANEL_RETURN': {
        this.core.returnPanel(msg.fromWindowId, msg.panelId);
        if (this.isLeaderWindow) this.persistJournal();
        this.emit();
        break;
      }
    }
  }

  private applyCommittedEntryLocally(
    entry: DocumentOperationEntry,
    nextDisplayList?: DisplayList | null
  ): void {
    const snap = this.core.getSnapshot();
    if (snap.operations.some((o) => o.seq === entry.seq)) return;
    const ops = [...snap.operations];
    if (entry.isUndoOfSeqs) {
      for (const undoneSeq of entry.isUndoOfSeqs) {
        const target = ops.find((o) => o.seq === undoneSeq);
        if (target) target.undoneBySeq = entry.seq;
      }
    }
    ops.push(entry);
    this.core.replaceSnapshot({
      ...snap,
      versionHash: entry.resultVersionHash,
      displayList: nextDisplayList !== undefined ? nextDisplayList : snap.displayList,
      operations: ops,
    });
  }

  private electBroadcastLeader(nowMs = Date.now()): void {
    this.knownPeers.set(this.windowId, {
      windowId: this.windowId,
      openedAtMs: this.openedAtMs,
      lastSeenMs: nowMs,
    });
    const candidates = Array.from(this.knownPeers.values()).sort(compareLeaderPriority);
    const winner = candidates[0]!;
    this.currentLeader = winner;
    this.isLeaderWindow = winner.windowId === this.windowId;
  }

  private hydrateFromJournal(): void {
    const saved = this.journal?.load(this.documentId);
    if (!saved) return;
    const localSnap = this.core.getSnapshot();
    if (saved.operations.length >= localSnap.operations.length) {
      this.core.replaceSnapshot({
        ...saved,
        displayList: localSnap.displayList,
      });
    }
  }

  private persistJournal(): void {
    this.journal?.save(this.documentId, this.core.getSnapshot());
  }

  private broadcastSnapshot(): void {
    this.channel?.postMessage({
      type: 'SNAPSHOT_SYNC',
      fromWindowId: this.windowId,
      snapshot: this.core.getSnapshot(),
    });
  }

  private emit(): void {
    for (const fn of this.listeners) fn();
  }
}
