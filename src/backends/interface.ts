import type {
  BackendKind,
  Batch2D,
  Batch3D,
  CompareConfig,
  DeviceClass,
  DisplayList,
  SavedStylePreset,
  SectionPlane,
  SolarConfig,
  SolarPosition,
} from '../types.js';
import type { CameraController } from '../camera.js';
import type { RenderPassDescriptor } from '../registry.js';

export interface RenderFrameParams {
  camera: CameraController;
  displayList: DisplayList;
  activePasses: readonly RenderPassDescriptor[];
  stylePreset: SavedStylePreset;
  deviceClass: DeviceClass;
  sectionPlanes: readonly SectionPlane[];
  solarConfig: SolarConfig;
  solarPosition: SolarPosition;
  compareConfig: CompareConfig;
  selectedPickIds: ReadonlySet<number>;
  hiddenPickIds: ReadonlySet<number>;
  isolatedPickIds: ReadonlySet<number> | null;
  hiddenLayers: ReadonlySet<string>;
  hiddenStoreys: ReadonlySet<string>;
  dimNonTargets: boolean;
  dimOpacity: number;
  targetStoreyId: string | null;
}

export interface BackendFrameStats {
  backendKind: BackendKind;
  executedPasses: string[];
  drawCalls: number;
  triangles3D: number;
  segments2D: number;
  arcs2D: number;
  glyphs2D: number;
  sectionCapDraws: number;
  shadowPassExecuted: boolean;
  uploadedBufferCount: number;
}

export function batchKey2D(batch: Batch2D, index: number): string {
  return batch.batch_id ?? `2d:${batch.layer_id}:${batch.style}:${index}`;
}

export function batchKey3D(batch: Batch3D, index: number): string {
  return batch.batch_id ?? `3d:${batch.storey_id}:${batch.material_id}:${index}`;
}

export interface RenderBackend {
  readonly kind: BackendKind;
  /** True for WebGPU ([0..1] NDC Z), false for WebGL2 / Three.js ([-1..1] NDC Z). */
  readonly zeroToOneDepth: boolean;

  init(): Promise<void> | void;
  resize(width: number, height: number, devicePixelRatio?: number): void;

  /**
   * Uploads or incrementally patches GPU buffers for `displayList`.
   * When `changedKeys` is supplied, untouched batches keep their existing GPU buffers!
   */
  syncDisplayList(
    displayList: DisplayList,
    changed2DKeys?: ReadonlySet<string>,
    changed3DKeys?: ReadonlySet<string>
  ): void;

  renderFrame(params: RenderFrameParams): BackendFrameStats;

  onContextLost(listener: (reason: string) => void): () => void;
  simulateContextLoss?(reason?: string): void;
  dispose(): void;
}
