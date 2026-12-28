import type * as THREE_TYPES from 'three';
import type {
  Batch3D,
  BoundingBox3,
  DisplayList,
  ElementIndexEntry,
  PickResult,
  SectionPlane,
  Vec3Tuple,
  Vec4Tuple,
} from '../types.js';
import type { CameraController } from '../camera.js';
import { buildElementMap, Bvh3D } from '../math/bvh.js';
import { resolveEffectiveStyle } from '../passes3d/styles.js';
import {
  type BackendFrameStats,
  batchKey3D,
  type RenderBackend,
  type RenderFrameParams,
} from './interface.js';

export type ThreeModule = typeof THREE_TYPES;

interface GlbJsonHeader {
  meshes?: Array<{
    name?: string;
    primitives: Array<{
      attributes: {
        POSITION?: number;
        NORMAL?: number;
        TEXCOORD_0?: number;
        _PICK_ID?: number;
      };
      indices?: number;
      material?: number;
      extras?: { pick_id?: number; material_id?: string };
    }>;
  }>;
  materials?: Array<{
    name?: string;
    pbrMetallicRoughness?: {
      baseColorFactor?: [number, number, number, number];
      metallicFactor?: number;
      roughnessFactor?: number;
    };
  }>;
  accessors?: Array<{
    bufferView?: number;
    byteOffset?: number;
    componentType: number;
    count: number;
    type: 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4';
  }>;
  bufferViews?: Array<{
    buffer: number;
    byteOffset?: number;
    byteLength: number;
    byteStride?: number;
  }>;
}

const GLB_MAGIC = 0x46546c67; // "glTF"
const CHUNK_JSON = 0x4e4f534a; // "JSON"
const CHUNK_BIN = 0x004e4942; // "BIN\0"

/**
 * Self-contained clean-room glTF 2.0 binary (`.glb`) storey parser (`DESIGN.md` §8:
 * "For the first 3D release the server writes one GLB for each storey and an element index:
 * id, label, type, storey, box, source").
 *
 * Converts standard Y-up glTF 2.0 coordinates `(x, y, z)_glTF` to our canonical Z-up building
 * coordinates `(x, -z, y)_Zup` when `convertYUpToZUp = true` (default), or keeps coordinates
 * as-is when `convertYUpToZUp = false`.
 */
export function parseStoreyGlbToBatches(
  storeyId: string,
  glbArrayBuffer: ArrayBuffer,
  elementIndex: readonly ElementIndexEntry[] = [],
  options?: { convertYUpToZUp?: boolean }
): { batches: Batch3D[]; bounds: BoundingBox3 } {
  const convertYUp = options?.convertYUpToZUp ?? true;
  const view = new DataView(glbArrayBuffer);
  if (glbArrayBuffer.byteLength < 20 || view.getUint32(0, true) !== GLB_MAGIC) {
    throw new Error('Invalid GLB binary header: expected glTF 2.0 magic 0x46546C67.');
  }
  const version = view.getUint32(4, true);
  if (version !== 2) {
    throw new Error(`Unsupported GLB version ${version}; expected glTF 2.0.`);
  }

  let offset = 12;
  let jsonChunk: GlbJsonHeader | null = null;
  let binBytes: Uint8Array | null = null;

  while (offset + 8 <= glbArrayBuffer.byteLength) {
    const chunkLen = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    const dataStart = offset + 8;
    if (chunkType === CHUNK_JSON) {
      const text = new TextDecoder().decode(new Uint8Array(glbArrayBuffer, dataStart, chunkLen));
      jsonChunk = JSON.parse(text) as GlbJsonHeader;
    } else if (chunkType === CHUNK_BIN) {
      binBytes = new Uint8Array(glbArrayBuffer, dataStart, chunkLen);
    }
    offset = dataStart + chunkLen;
  }

  if (!jsonChunk) {
    throw new Error('GLB file is missing required JSON chunk.');
  }

  const bin = binBytes ?? new Uint8Array(0);
  const accessors = jsonChunk.accessors ?? [];
  const bufferViews = jsonChunk.bufferViews ?? [];
  const materials = jsonChunk.materials ?? [];

  const readFloatAccessor = (accIdx: number, components: number): Float32Array => {
    const acc = accessors[accIdx]!;
    const bv = bufferViews[acc.bufferView ?? 0]!;
    const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const stride = bv.byteStride && bv.byteStride > 0 ? bv.byteStride : components * 4;
    const out = new Float32Array(acc.count * components);
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    for (let i = 0; i < acc.count; i++) {
      const row = baseOffset + i * stride;
      for (let c = 0; c < components; c++) {
        out[i * components + c] = dv.getFloat32(row + c * 4, true);
      }
    }
    return out;
  };

  const readUintAccessor = (accIdx: number): Uint32Array => {
    const acc = accessors[accIdx]!;
    const bv = bufferViews[acc.bufferView ?? 0]!;
    const baseOffset = (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
    const out = new Uint32Array(acc.count);
    const dv = new DataView(bin.buffer, bin.byteOffset, bin.byteLength);
    for (let i = 0; i < acc.count; i++) {
      if (acc.componentType === 5125) {
        out[i] = dv.getUint32(baseOffset + i * 4, true);
      } else if (acc.componentType === 5123) {
        out[i] = dv.getUint16(baseOffset + i * 2, true);
      } else {
        out[i] = dv.getUint8(baseOffset + i);
      }
    }
    return out;
  };

  const batches: Batch3D[] = [];
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  const meshes = jsonChunk.meshes ?? [];
  let fallbackPickCursor = 0;

  for (let mIdx = 0; mIdx < meshes.length; mIdx++) {
    const mesh = meshes[mIdx]!;
    for (let pIdx = 0; pIdx < mesh.primitives.length; pIdx++) {
      const prim = mesh.primitives[pIdx]!;
      if (prim.attributes.POSITION === undefined) continue;

      const rawPos = readFloatAccessor(prim.attributes.POSITION, 3);
      const vertCount = Math.floor(rawPos.length / 3);
      const positions = new Float32Array(rawPos.length);

      for (let v = 0; v < vertCount; v++) {
        const gx = rawPos[v * 3]!;
        const gy = rawPos[v * 3 + 1]!;
        const gz = rawPos[v * 3 + 2]!;
        // Y-up glTF (X=right, Y=up, Z=out) -> Z-up building (X=East, Y=North=-Z_gltf, Z=Up=Y_gltf)
        const wx = gx;
        const wy = convertYUp ? -gz : gy;
        const wz = convertYUp ? gy : gz;
        positions[v * 3] = wx;
        positions[v * 3 + 1] = wy;
        positions[v * 3 + 2] = wz;

        if (wx < minX) minX = wx;
        if (wy < minY) minY = wy;
        if (wz < minZ) minZ = wz;
        if (wx > maxX) maxX = wx;
        if (wy > maxY) maxY = wy;
        if (wz > maxZ) maxZ = wz;
      }

      let normals: Float32Array;
      if (prim.attributes.NORMAL !== undefined) {
        const rawNorm = readFloatAccessor(prim.attributes.NORMAL, 3);
        normals = new Float32Array(rawNorm.length);
        for (let v = 0; v < vertCount; v++) {
          const nx = rawNorm[v * 3]!;
          const ny = rawNorm[v * 3 + 1]!;
          const nz = rawNorm[v * 3 + 2]!;
          normals[v * 3] = nx;
          normals[v * 3 + 1] = convertYUp ? -nz : ny;
          normals[v * 3 + 2] = convertYUp ? ny : nz;
        }
      } else {
        normals = new Float32Array(vertCount * 3);
        for (let v = 0; v < vertCount; v++) normals[v * 3 + 2] = 1;
      }

      const uvs =
        prim.attributes.TEXCOORD_0 !== undefined
          ? readFloatAccessor(prim.attributes.TEXCOORD_0, 2)
          : new Float32Array(vertCount * 2);

      let indices: Uint32Array;
      if (prim.indices !== undefined) {
        indices = readUintAccessor(prim.indices);
      } else {
        indices = new Uint32Array(vertCount);
        for (let v = 0; v < vertCount; v++) indices[v] = v;
      }

      let pickIds: Uint32Array;
      if (prim.attributes._PICK_ID !== undefined) {
        pickIds = readUintAccessor(prim.attributes._PICK_ID);
      } else {
        const defaultPick =
          prim.extras?.pick_id ??
          elementIndex[fallbackPickCursor]?.pick_id ??
          mIdx + 1;
        fallbackPickCursor++;
        pickIds = new Uint32Array(vertCount);
        pickIds.fill(defaultPick);
      }

      const matDef = prim.material !== undefined ? materials[prim.material] : undefined;
      const matColor: Vec4Tuple = matDef?.pbrMetallicRoughness?.baseColorFactor
        ? [...matDef.pbrMetallicRoughness.baseColorFactor]
        : [0.85, 0.86, 0.88, 1.0];
      const materialId = prim.extras?.material_id ?? matDef?.name ?? `mat_${prim.material ?? 0}`;

      batches.push({
        batch_id: `glb:${storeyId}:${mIdx}:${pIdx}`,
        storey_id: storeyId,
        material_id: materialId,
        material_color: matColor,
        roughness: matDef?.pbrMetallicRoughness?.roughnessFactor ?? 0.8,
        metalness: matDef?.pbrMetallicRoughness?.metallicFactor ?? 0.05,
        positions_f32: positions,
        normals_f32: normals,
        uvs_f32: uvs,
        indices_u32: indices,
        edge_indices_u32: new Uint32Array(0),
        pick_ids_u32: pickIds,
      });
    }
  }

  if (minX === Infinity) {
    minX = minY = minZ = 0;
    maxX = maxY = maxZ = 1;
  }

  return {
    batches,
    bounds: { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
  };
}

/**
 * Helper to synthesize a valid binary `.glb` buffer from `Batch3D` meshes (useful for server-parity tests
 * and exporting Stage-2 storey `.glb` artifacts!).
 */
export function buildGlbFromBatch3D(
  batch: Batch3D,
  options?: { convertZUpToYUp?: boolean }
): ArrayBuffer {
  const convertToYUp = options?.convertZUpToYUp ?? true;
  const vertCount = Math.floor(batch.positions_f32.length / 3);
  const posOut = new Float32Array(vertCount * 3);
  const normOut = new Float32Array(vertCount * 3);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let v = 0; v < vertCount; v++) {
    const wx = batch.positions_f32[v * 3]!;
    const wy = batch.positions_f32[v * 3 + 1]!;
    const wz = batch.positions_f32[v * 3 + 2]!;
    // Inverse of (gx, -gz, gy): gx = wx, gy = wz, gz = -wy
    const gx = wx;
    const gy = convertToYUp ? wz : wy;
    const gz = convertToYUp ? -wy : wz;
    posOut[v * 3] = gx;
    posOut[v * 3 + 1] = gy;
    posOut[v * 3 + 2] = gz;

    if (gx < minX) minX = gx;
    if (gy < minY) minY = gy;
    if (gz < minZ) minZ = gz;
    if (gx > maxX) maxX = gx;
    if (gy > maxY) maxY = gy;
    if (gz > maxZ) maxZ = gz;

    const nx = batch.normals_f32[v * 3] ?? 0;
    const ny = batch.normals_f32[v * 3 + 1] ?? 0;
    const nz = batch.normals_f32[v * 3 + 2] ?? 1;
    normOut[v * 3] = nx;
    normOut[v * 3 + 1] = convertToYUp ? nz : ny;
    normOut[v * 3 + 2] = convertToYUp ? -ny : nz;
  }

  const pickOut = new Uint32Array(vertCount);
  for (let v = 0; v < vertCount; v++) {
    pickOut[v] = batch.pick_ids_u32[v] ?? batch.pick_ids_u32[0] ?? 1;
  }

  const posBytes = posOut.byteLength;
  const normBytes = normOut.byteLength;
  const pickBytes = pickOut.byteLength;
  const idxBytes = batch.indices_u32.byteLength;
  const totalBinRaw = posBytes + normBytes + pickBytes + idxBytes;
  const totalBinPadded = Math.ceil(totalBinRaw / 4) * 4;

  const jsonObj = {
    asset: { version: '2.0', generator: 'nimer-render' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    materials: [
      {
        name: batch.material_id,
        pbrMetallicRoughness: {
          baseColorFactor: batch.material_color ?? [0.85, 0.86, 0.88, 1.0],
          metallicFactor: batch.metalness ?? 0.05,
          roughnessFactor: batch.roughness ?? 0.8,
        },
      },
    ],
    meshes: [
      {
        name: batch.storey_id,
        primitives: [
          {
            attributes: { POSITION: 0, NORMAL: 1, _PICK_ID: 2 },
            indices: 3,
            material: 0,
            extras: { material_id: batch.material_id },
          },
        ],
      },
    ],
    buffers: [{ byteLength: totalBinPadded }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBytes },
      { buffer: 0, byteOffset: posBytes, byteLength: normBytes },
      { buffer: 0, byteOffset: posBytes + normBytes, byteLength: pickBytes },
      { buffer: 0, byteOffset: posBytes + normBytes + pickBytes, byteLength: idxBytes },
    ],
    accessors: [
      {
        bufferView: 0,
        componentType: 5126,
        count: vertCount,
        type: 'VEC3',
        min: [minX, minY, minZ],
        max: [maxX, maxY, maxZ],
      },
      { bufferView: 1, componentType: 5126, count: vertCount, type: 'VEC3' },
      { bufferView: 2, componentType: 5125, count: vertCount, type: 'SCALAR' },
      { bufferView: 3, componentType: 5125, count: batch.indices_u32.length, type: 'SCALAR' },
    ],
  };

  const jsonBytes = new TextEncoder().encode(JSON.stringify(jsonObj));
  const jsonPaddedLen = Math.ceil(jsonBytes.byteLength / 4) * 4;
  const totalLen = 12 + 8 + jsonPaddedLen + 8 + totalBinPadded;

  const glb = new ArrayBuffer(totalLen);
  const dv = new DataView(glb);
  const u8 = new Uint8Array(glb);

  dv.setUint32(0, GLB_MAGIC, true);
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);

  // JSON chunk
  dv.setUint32(12, jsonPaddedLen, true);
  dv.setUint32(16, CHUNK_JSON, true);
  u8.fill(0x20, 20, 20 + jsonPaddedLen); // pad JSON with spaces per glTF 2.0 spec
  u8.set(jsonBytes, 20);

  // BIN chunk
  const binHeaderOffset = 20 + jsonPaddedLen;
  dv.setUint32(binHeaderOffset, totalBinPadded, true);
  dv.setUint32(binHeaderOffset + 4, CHUNK_BIN, true);
  let cursor = binHeaderOffset + 8;
  u8.set(new Uint8Array(posOut.buffer, posOut.byteOffset, posBytes), cursor);
  cursor += posBytes;
  u8.set(new Uint8Array(normOut.buffer, normOut.byteOffset, normBytes), cursor);
  cursor += normBytes;
  u8.set(new Uint8Array(pickOut.buffer, pickOut.byteOffset, pickBytes), cursor);
  cursor += pickBytes;
  u8.set(new Uint8Array(batch.indices_u32.buffer, batch.indices_u32.byteOffset, idxBytes), cursor);

  return glb;
}

export interface ThreeStage2BackendOptions {
  /** Optional injected `THREE` namespace (or loaded dynamically via `import('three')`). */
  three?: ThreeModule;
  canvas?: HTMLCanvasElement | OffscreenCanvas | null;
  renderer?: THREE_TYPES.WebGLRenderer | null;
}

/**
 * Stage-2 Three.js Adapter Backend (`src/backends/threeBridge.ts`, DESIGN.md §8):
 * "three.js (MIT) carries only the first 3D release, in stage 2, behind the same viewer interface...
 *  Our own 3D passes start in stage 4, and three.js then remains only in tests."
 *
 * Implements the exact same `RenderBackend` contract as `WebGPUBackend` and `WebGL2Backend`,
 * plus `.glb` per-storey loading (`loadStoreyGlb`), BVH raycasting (`raycastBvh`), section
 * clipping planes, and NOAA solar directional lighting so Stage-2 and Stage-4+ passes are
 * 100% interchangeable and cross-tested!
 */
export class ThreeStage2Backend implements RenderBackend {
  readonly kind = 'three-stage2' as const;
  readonly zeroToOneDepth = false;

  private readonly options: ThreeStage2BackendOptions;
  private THREE: ThreeModule | null = null;
  private renderer: THREE_TYPES.WebGLRenderer | null = null;
  private scene: THREE_TYPES.Scene | null = null;
  private perspCamera: THREE_TYPES.PerspectiveCamera | null = null;
  private orthoCamera: THREE_TYPES.OrthographicCamera | null = null;
  private sunLight: THREE_TYPES.DirectionalLight | null = null;
  private ambientLight: THREE_TYPES.HemisphereLight | null = null;

  private readonly meshNodes = new Map<string, { mesh: THREE_TYPES.Mesh; batch: Batch3D }>();
  private readonly loadedStoreys = new Map<string, Batch3D[]>();
  private readonly elementRegistry = new Map<number, ElementIndexEntry>();
  private bvh3d = new Bvh3D([]);
  private width = 800;
  private height = 600;
  private readonly contextLostListeners = new Set<(reason: string) => void>();

  constructor(options: ThreeStage2BackendOptions = {}) {
    this.options = options;
  }

  async init(): Promise<void> {
    this.THREE = this.options.three ?? (await import('three'));
    const THREE = this.THREE;

    this.scene = new THREE.Scene();
    this.scene.up.set(0, 0, 1);

    this.perspCamera = new THREE.PerspectiveCamera(45, this.width / this.height, 0.05, 5000);
    this.perspCamera.up.set(0, 0, 1);

    this.orthoCamera = new THREE.OrthographicCamera(-15, 15, 15, -15, -1000, 5000);
    this.orthoCamera.up.set(0, 0, 1);

    this.sunLight = new THREE.DirectionalLight(0xffffff, 0.95);
    this.sunLight.castShadow = true;
    this.scene.add(this.sunLight);

    this.ambientLight = new THREE.HemisphereLight(0xf8fafc, 0xcbd5e1, 0.35);
    this.ambientLight.up.set(0, 0, 1);
    this.scene.add(this.ambientLight);

    if (this.options.renderer) {
      this.renderer = this.options.renderer;
      this.renderer.localClippingEnabled = true;
    } else if (this.options.canvas && typeof WebGL2RenderingContext !== 'undefined') {
      this.renderer = new THREE.WebGLRenderer({
        canvas: this.options.canvas as HTMLCanvasElement,
        antialias: true,
        stencil: true,
      });
      this.renderer.localClippingEnabled = true;
      this.renderer.shadowMap.enabled = true;
    }
  }

  getThreeScene(): THREE_TYPES.Scene | null {
    return this.scene;
  }

  resize(width: number, height: number, devicePixelRatio = 1): void {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    if (this.renderer) {
      this.renderer.setPixelRatio(devicePixelRatio);
      this.renderer.setSize(this.width, this.height, false);
    }
  }

  /**
   * Stage-2 `.glb` storey loader (`GET /reviews/{id}/model/storeys/{storey}.glb` + element index).
   * Parses the binary `.glb`, builds Three.js meshes AND updates our BVH spatial index,
   * returning a merged `DisplayList` ready for `ViewerEngine`.
   */
  loadStoreyGlb(
    storeyId: string,
    glbBuffer: ArrayBuffer,
    elements: readonly ElementIndexEntry[] = [],
    options?: { convertYUpToZUp?: boolean }
  ): DisplayList {
    const { batches } = parseStoreyGlbToBatches(storeyId, glbBuffer, elements, options);
    this.loadedStoreys.set(storeyId, batches);
    for (const el of elements) {
      this.elementRegistry.set(el.pick_id, el);
    }

    const allBatches: Batch3D[] = [];
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    for (const sb of this.loadedStoreys.values()) {
      for (const b of sb) {
        allBatches.push(b);
        for (let i = 0; i < b.positions_f32.length; i += 3) {
          const x = b.positions_f32[i]!;
          const y = b.positions_f32[i + 1]!;
          const z = b.positions_f32[i + 2]!;
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (z < minZ) minZ = z;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
          if (z > maxZ) maxZ = z;
        }
      }
    }

    if (minX === Infinity) {
      minX = minY = minZ = 0;
      maxX = maxY = maxZ = 1;
    }

    const displayList: DisplayList = {
      version_hash: `glb:${Array.from(this.loadedStoreys.keys()).join('+')}`,
      bounds: { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
      batches_2d: [],
      batches_3d: allBatches,
      elements: Array.from(this.elementRegistry.values()),
    };
    this.syncDisplayList(displayList);
    return displayList;
  }

  /**
   * Fast BVH 3D element raycast matching `ViewerEngine.pickAtScreen` identically across Stage 2 & Stage 4+.
   */
  raycastScreen(
    screenX: number,
    screenY: number,
    camera: CameraController,
    options?: {
      sectionPlanes?: readonly SectionPlane[];
      hiddenPickIds?: ReadonlySet<number>;
      isolatedPickIds?: ReadonlySet<number> | null;
      hiddenStoreys?: ReadonlySet<string>;
    }
  ): PickResult | null {
    const ray = camera.screenToRay(screenX, screenY, false);
    const hit = this.bvh3d.raycastClosest(ray, options);
    if (!hit) return null;
    const element = this.elementRegistry.get(hit.pickId) ?? null;
    return {
      pickId: hit.pickId,
      entityId: element?.entity_id ?? null,
      element,
      worldPoint: hit.point,
      distance: hit.distance,
      primitiveKind: 'mesh3d',
    };
  }

  syncDisplayList(
    displayList: DisplayList,
    _changed2DKeys?: ReadonlySet<string>,
    changed3DKeys?: ReadonlySet<string>
  ): void {
    const { byPickId } = buildElementMap(displayList);
    this.elementRegistry.clear();
    for (const [pid, el] of byPickId) {
      this.elementRegistry.set(pid, el);
    }
    this.bvh3d = new Bvh3D(displayList.batches_3d);

    if (!this.THREE || !this.scene) return;
    const THREE = this.THREE;

    const nextKeys = new Set<string>();
    for (let i = 0; i < displayList.batches_3d.length; i++) {
      const batch = displayList.batches_3d[i]!;
      const key = batchKey3D(batch, i);
      nextKeys.add(key);

      if (changed3DKeys && !changed3DKeys.has(key) && this.meshNodes.has(key)) {
        continue;
      }
      this.removeMeshNode(key);

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(batch.positions_f32, 3));
      geom.setAttribute('normal', new THREE.BufferAttribute(batch.normals_f32, 3));
      if (batch.uvs_f32.length > 0) {
        geom.setAttribute('uv', new THREE.BufferAttribute(batch.uvs_f32, 2));
      }
      geom.setIndex(new THREE.BufferAttribute(batch.indices_u32, 1));

      const col = batch.material_color ?? [0.85, 0.86, 0.88, 1.0];
      const mat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(col[0], col[1], col[2]),
        opacity: col[3],
        transparent: col[3] < 0.999,
        roughness: batch.roughness ?? 0.8,
        metalness: batch.metalness ?? 0.05,
        side: THREE.DoubleSide,
      });

      const mesh = new THREE.Mesh(geom, mat);
      mesh.name = key;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.scene.add(mesh);
      this.meshNodes.set(key, { mesh, batch });
    }

    for (const key of Array.from(this.meshNodes.keys())) {
      if (!nextKeys.has(key)) {
        this.removeMeshNode(key);
      }
    }
  }

  private removeMeshNode(key: string): void {
    const existing = this.meshNodes.get(key);
    if (!existing) return;
    this.scene?.remove(existing.mesh);
    existing.mesh.geometry.dispose();
    if (Array.isArray(existing.mesh.material)) {
      for (const m of existing.mesh.material) m.dispose();
    } else {
      existing.mesh.material.dispose();
    }
    this.meshNodes.delete(key);
  }

  renderFrame(params: RenderFrameParams): BackendFrameStats {
    const stats: BackendFrameStats = {
      backendKind: 'three-stage2',
      executedPasses: params.activePasses.map((p) => p.id),
      drawCalls: 0,
      triangles3D: 0,
      segments2D: 0,
      arcs2D: 0,
      glyphs2D: 0,
      sectionCapDraws: 0,
      shadowPassExecuted: false,
      uploadedBufferCount: this.meshNodes.size,
    };

    if (!this.THREE || !this.scene || !this.perspCamera || !this.orthoCamera) {
      return stats;
    }
    const THREE = this.THREE;
    const camState = params.camera.getState();
    const effStyle = resolveEffectiveStyle(params.stylePreset, params.deviceClass);

    const bg = effStyle.preset.backgroundColor;
    this.scene.background = new THREE.Color(bg[0], bg[1], bg[2]);

    // Section clipping planes (`dot(normal, p) + constant >= 0` matches `THREE.Plane(normal, constant)`)
    const threeClipPlanes = params.sectionPlanes
      .filter((p) => p.enabled)
      .map(
        (p) =>
          new THREE.Plane(
            new THREE.Vector3(p.normal[0], p.normal[1], p.normal[2]).normalize(),
            p.constant
          )
      );

    // Solar light update
    if (this.sunLight) {
      const sunDir: Vec3Tuple = params.solarPosition.directionToSun;
      this.sunLight.position.set(sunDir[0] * 100, sunDir[1] * 100, sunDir[2] * 100);
      this.sunLight.intensity = params.solarConfig.enabled ? params.solarConfig.sunIntensity : 0.7;
      this.sunLight.castShadow =
        params.solarConfig.enabled &&
        params.solarConfig.shadowsEnabled &&
        params.solarPosition.isAboveHorizon;
      stats.shadowPassExecuted = this.sunLight.castShadow;
    }
    if (this.ambientLight) {
      this.ambientLight.intensity = effStyle.softAmbientEnabled
        ? params.solarConfig.ambientIntensity
        : 0.15;
    }

    // Update per-mesh visibility, style material overrides & clipping planes
    for (const { mesh, batch } of this.meshNodes.values()) {
      const storeyHidden = params.hiddenStoreys.has(batch.storey_id);
      mesh.visible = !storeyHidden;
      if (!mesh.visible) continue;

      const mat = mesh.material as THREE_TYPES.MeshStandardMaterial;
      mat.clippingPlanes = threeClipPlanes;
      const origCol = batch.material_color ?? [0.85, 0.86, 0.88, 1.0];
      const overrideCol = effStyle.albedoOverride ?? origCol;
      mat.color.setRGB(overrideCol[0], overrideCol[1], overrideCol[2]);

      const isTargetStorey =
        !params.dimNonTargets ||
        !params.targetStoreyId ||
        batch.storey_id === params.targetStoreyId;
      const dimMult = isTargetStorey ? 1.0 : params.dimOpacity;
      const finalOpacity = origCol[3] * effStyle.alphaMultiplier * dimMult;
      mat.opacity = finalOpacity;
      mat.transparent = finalOpacity < 0.999;

      stats.drawCalls++;
      stats.triangles3D += Math.floor(batch.indices_u32.length / 3);
    }

    const aspect = this.width / this.height;
    let activeCam: THREE_TYPES.Camera;
    if (camState.projection === 'orthographic' || camState.mode === '2d') {
      const halfH = camState.orthoHeight * 0.5;
      const halfW = halfH * aspect;
      this.orthoCamera.left = -halfW;
      this.orthoCamera.right = halfW;
      this.orthoCamera.top = halfH;
      this.orthoCamera.bottom = -halfH;
      this.orthoCamera.near = camState.near;
      this.orthoCamera.far = camState.far;
      this.orthoCamera.position.set(...camState.position);
      this.orthoCamera.up.set(...camState.up);
      this.orthoCamera.lookAt(...camState.target);
      this.orthoCamera.updateProjectionMatrix();
      activeCam = this.orthoCamera;
    } else {
      this.perspCamera.fov = camState.fovYDeg;
      this.perspCamera.aspect = aspect;
      this.perspCamera.near = camState.near;
      this.perspCamera.far = camState.far;
      this.perspCamera.position.set(...camState.position);
      this.perspCamera.up.set(...camState.up);
      this.perspCamera.lookAt(...camState.target);
      this.perspCamera.updateProjectionMatrix();
      activeCam = this.perspCamera;
    }

    if (this.renderer) {
      this.renderer.render(this.scene, activeCam);
    }

    return stats;
  }

  onContextLost(listener: (reason: string) => void): () => void {
    this.contextLostListeners.add(listener);
    return () => this.contextLostListeners.delete(listener);
  }

  simulateContextLoss(reason = 'Simulated Stage-2 WebGL context loss'): void {
    for (const fn of this.contextLostListeners) fn(reason);
  }

  dispose(): void {
    for (const key of Array.from(this.meshNodes.keys())) {
      this.removeMeshNode(key);
    }
    this.loadedStoreys.clear();
    this.elementRegistry.clear();
    this.renderer?.dispose();
    this.contextLostListeners.clear();
  }
}
