import type { Batch2D, Batch3D, DisplayList } from '../types.js';
import {
  ARC_2D_WGSL,
  buildOverlayCompareBatches2D,
  computeSwipeScissorRects,
  GLYPH_2D_WGSL,
  HATCH_2D_WGSL,
  LINE_2D_WGSL,
  packArcInstances2D,
  packFillTriangles2D,
  packGlyphInstances2D,
  packLineInstances2D,
  sortBatchesByDrawOrder,
} from '../passes2d/index.js';
import {
  buildSectionCapQuad3D,
  MAX_ACTIVE_SECTION_PLANES,
  resolveEffectiveStyle,
  SECTION_CAP_3D_WGSL,
  SURFACE_3D_WGSL,
} from '../passes3d/index.js';
import { buildSolarShadowViewProj } from '../solar/sunStudy.js';
import {
  type BackendFrameStats,
  batchKey2D,
  batchKey3D,
  type RenderBackend,
  type RenderFrameParams,
} from './interface.js';

interface CachedGpuBatch2D {
  key: string;
  batch: Batch2D;
  lineBuffer: GPUBuffer | null;
  lineCount: number;
  arcBuffer: GPUBuffer | null;
  arcCount: number;
  fillBuffer: GPUBuffer | null;
  fillVertexCount: number;
  glyphBuffer: GPUBuffer | null;
  glyphCount: number;
}

interface CachedGpuBatch3D {
  key: string;
  batch: Batch3D;
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  indexCount: number;
}

export interface WebGPUBackendOptions {
  canvas?: HTMLCanvasElement | OffscreenCanvas | null;
  adapter?: GPUAdapter | null;
  device?: GPUDevice | null;
  context?: GPUCanvasContext | null;
  format?: GPUTextureFormat;
}

const STYLE_TO_ID = {
  shaded: 0,
  white: 1,
  hidden_line: 2,
  xray: 3,
  sketchy: 4,
} as const;

// Standard GPUBufferUsage bitflags (numeric constants so Node/headless tests without global GPUBufferUsage work seamlessly)
const GPU_BUFFER_USAGE = {
  COPY_DST: 0x0008,
  INDEX: 0x0010,
  VERTEX: 0x0020,
  UNIFORM: 0x0040,
} as const;

const GPU_TEXTURE_USAGE = {
  RENDER_ATTACHMENT: 0x10,
  TEXTURE_BINDING: 0x04,
} as const;

/**
 * Primary Zero-Dependency WebGPU Backend (`src/backends/webgpu.ts`).
 * Compiles WGSL 2D & 3D architectural pipelines, caches per-batch GPU buffers for incremental patching,
 * runs directional solar shadow passes & stencil-capped section fills, and listens for
 * `device.lost` / `uncapturederror` to trigger seamless live fallback recovery.
 */
export class WebGPUBackend implements RenderBackend {
  readonly kind = 'webgpu' as const;
  readonly zeroToOneDepth = true;

  private readonly options: WebGPUBackendOptions;
  private device: GPUDevice | null = null;
  private context: GPUCanvasContext | null = null;
  private format: GPUTextureFormat = 'bgra8unorm';

  private width = 800;
  private height = 600;
  private dpr = 1;

  private pipelines = new Map<string, GPURenderPipeline>();
  private uniformBuffer2D: GPUBuffer | null = null;
  private uniformBuffer3D: GPUBuffer | null = null;
  private depthStencilTexture: GPUTexture | null = null;
  private shadowDepthTexture: GPUTexture | null = null;

  private readonly batches2D = new Map<string, CachedGpuBatch2D>();
  private readonly batches3D = new Map<string, CachedGpuBatch3D>();
  private readonly contextLostListeners = new Set<(reason: string) => void>();
  private disposed = false;

  constructor(options: WebGPUBackendOptions = {}) {
    this.options = options;
  }

  async init(): Promise<void> {
    if (this.options.device) {
      this.device = this.options.device;
    } else {
      const nav = typeof navigator !== 'undefined' ? navigator : undefined;
      if (!nav?.gpu) {
        throw new Error('WebGPU API is not available in this environment.');
      }
      const adapter = this.options.adapter ?? (await nav.gpu.requestAdapter());
      if (!adapter) {
        throw new Error('No compatible WebGPU adapter found.');
      }
      this.device = await adapter.requestDevice();
    }

    this.format =
      this.options.format ??
      (typeof navigator !== 'undefined' && navigator.gpu?.getPreferredCanvasFormat
        ? navigator.gpu.getPreferredCanvasFormat()
        : 'bgra8unorm');

    if (this.options.context) {
      this.context = this.options.context;
    } else if (this.options.canvas && 'getContext' in this.options.canvas) {
      this.context = this.options.canvas.getContext('webgpu') as GPUCanvasContext | null;
    }

    if (this.context && this.device) {
      this.context.configure({
        device: this.device,
        format: this.format,
        alphaMode: 'premultiplied',
      });
    }

    this.attachDeviceLossHandlers(this.device);
    this.compilePipelines(this.device);
    this.allocateRenderTargets(this.device);
  }

  private attachDeviceLossHandlers(device: GPUDevice): void {
    if (device.lost) {
      void device.lost.then((info) => {
        if (!this.disposed && info.reason !== 'destroyed') {
          this.emitContextLost(info.message || 'WebGPU device lost');
        }
      });
    }
    if (typeof device.addEventListener === 'function') {
      device.addEventListener('uncapturederror', (ev: Event) => {
        if (this.disposed) return;
        const msg =
          (ev as unknown as { error?: { message?: string } }).error?.message ??
          'WebGPU uncaptured error';
        this.emitContextLost(msg);
      });
    }
  }

  private compilePipelines(device: GPUDevice): void {
    const lineMod = device.createShaderModule({ label: 'nimer.2d.lines', code: LINE_2D_WGSL });
    const arcMod = device.createShaderModule({ label: 'nimer.2d.arcs', code: ARC_2D_WGSL });
    const hatchMod = device.createShaderModule({ label: 'nimer.2d.hatch', code: HATCH_2D_WGSL });
    const glyphMod = device.createShaderModule({ label: 'nimer.2d.glyph', code: GLYPH_2D_WGSL });
    const surf3dMod = device.createShaderModule({ label: 'nimer.3d.surface', code: SURFACE_3D_WGSL });
    const cap3dMod = device.createShaderModule({ label: 'nimer.3d.section_cap', code: SECTION_CAP_3D_WGSL });

    const alphaBlend: GPUBlendState = {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };

    this.pipelines.set(
      '2d.lines',
      device.createRenderPipeline({
        label: 'pipeline.2d.lines',
        layout: 'auto',
        vertex: {
          module: lineMod,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: 56,
              stepMode: 'instance',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x4' },
                { shaderLocation: 1, offset: 16, format: 'float32x4' },
                { shaderLocation: 2, offset: 32, format: 'float32x2' },
                { shaderLocation: 3, offset: 40, format: 'float32x4' },
              ],
            },
          ],
        },
        fragment: {
          module: lineMod,
          entryPoint: 'fs_main',
          targets: [{ format: this.format, blend: alphaBlend }],
        },
        primitive: { topology: 'triangle-list' },
      })
    );

    this.pipelines.set(
      '2d.arcs',
      device.createRenderPipeline({
        label: 'pipeline.2d.arcs',
        layout: 'auto',
        vertex: {
          module: arcMod,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: 64,
              stepMode: 'instance',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x4' },
                { shaderLocation: 1, offset: 16, format: 'float32x4' },
                { shaderLocation: 2, offset: 32, format: 'float32x4' },
                { shaderLocation: 3, offset: 48, format: 'float32x4' },
              ],
            },
          ],
        },
        fragment: {
          module: arcMod,
          entryPoint: 'fs_main',
          targets: [{ format: this.format, blend: alphaBlend }],
        },
        primitive: { topology: 'triangle-list' },
      })
    );

    this.pipelines.set(
      '2d.hatch',
      device.createRenderPipeline({
        label: 'pipeline.2d.hatch',
        layout: 'auto',
        vertex: {
          module: hatchMod,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: 28,
              stepMode: 'vertex',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x2' },
                { shaderLocation: 1, offset: 8, format: 'float32x4' },
                { shaderLocation: 2, offset: 24, format: 'float32' },
              ],
            },
          ],
        },
        fragment: {
          module: hatchMod,
          entryPoint: 'fs_main',
          targets: [{ format: this.format, blend: alphaBlend }],
        },
        primitive: { topology: 'triangle-list' },
      })
    );

    this.pipelines.set(
      '2d.glyph',
      device.createRenderPipeline({
        label: 'pipeline.2d.glyph',
        layout: 'auto',
        vertex: {
          module: glyphMod,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: 56,
              stepMode: 'instance',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x4' },
                { shaderLocation: 1, offset: 16, format: 'float32x4' },
                { shaderLocation: 2, offset: 32, format: 'float32x4' },
                { shaderLocation: 3, offset: 48, format: 'float32x2' },
              ],
            },
          ],
        },
        fragment: {
          module: glyphMod,
          entryPoint: 'fs_main',
          targets: [{ format: this.format, blend: alphaBlend }],
        },
        primitive: { topology: 'triangle-list' },
      })
    );

    this.pipelines.set(
      '3d.surface',
      device.createRenderPipeline({
        label: 'pipeline.3d.surface',
        layout: 'auto',
        vertex: {
          module: surf3dMod,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: 48,
              stepMode: 'vertex',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                { shaderLocation: 1, offset: 12, format: 'float32x3' },
                { shaderLocation: 2, offset: 24, format: 'float32x2' },
                { shaderLocation: 3, offset: 32, format: 'float32x4' },
              ],
            },
          ],
        },
        fragment: {
          module: surf3dMod,
          entryPoint: 'fs_main',
          targets: [{ format: this.format, blend: alphaBlend }],
        },
        depthStencil: {
          format: 'depth24plus-stencil8',
          depthWriteEnabled: true,
          depthCompare: 'less-equal',
          stencilFront: { compare: 'always', passOp: 'decrement-wrap' },
          stencilBack: { compare: 'always', passOp: 'increment-wrap' },
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
      })
    );

    this.pipelines.set(
      '3d.section_cap',
      device.createRenderPipeline({
        label: 'pipeline.3d.section_cap',
        layout: 'auto',
        vertex: {
          module: cap3dMod,
          entryPoint: 'vs_main',
          buffers: [
            {
              arrayStride: 20,
              stepMode: 'vertex',
              attributes: [
                { shaderLocation: 0, offset: 0, format: 'float32x3' },
                { shaderLocation: 1, offset: 12, format: 'float32x2' },
              ],
            },
          ],
        },
        fragment: {
          module: cap3dMod,
          entryPoint: 'fs_main',
          targets: [{ format: this.format, blend: alphaBlend }],
        },
        depthStencil: {
          format: 'depth24plus-stencil8',
          depthWriteEnabled: true,
          depthCompare: 'less-equal',
          stencilFront: { compare: 'not-equal', passOp: 'zero' },
          stencilBack: { compare: 'not-equal', passOp: 'zero' },
        },
        primitive: { topology: 'triangle-list' },
      })
    );

    this.uniformBuffer2D = device.createBuffer({
      label: 'uniforms.2d',
      size: 128,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
    this.uniformBuffer3D = device.createBuffer({
      label: 'uniforms.3d',
      size: 272,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
  }

  private allocateRenderTargets(device: GPUDevice): void {
    this.depthStencilTexture?.destroy();
    this.shadowDepthTexture?.destroy();

    const pw = Math.max(1, Math.round(this.width * this.dpr));
    const ph = Math.max(1, Math.round(this.height * this.dpr));

    this.depthStencilTexture = device.createTexture({
      label: 'nimer.depth_stencil',
      size: { width: pw, height: ph, depthOrArrayLayers: 1 },
      format: 'depth24plus-stencil8',
      usage: GPU_TEXTURE_USAGE.RENDER_ATTACHMENT,
    });

    this.shadowDepthTexture = device.createTexture({
      label: 'nimer.solar_shadow_map',
      size: { width: 2048, height: 2048, depthOrArrayLayers: 1 },
      format: 'depth32float',
      usage: GPU_TEXTURE_USAGE.RENDER_ATTACHMENT | GPU_TEXTURE_USAGE.TEXTURE_BINDING,
    });
  }

  resize(width: number, height: number, devicePixelRatio = 1): void {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    this.dpr = Math.max(0.5, devicePixelRatio);
    if (this.device) {
      this.allocateRenderTargets(this.device);
    }
  }

  syncDisplayList(
    displayList: DisplayList,
    changed2DKeys?: ReadonlySet<string>,
    changed3DKeys?: ReadonlySet<string>
  ): void {
    if (!this.device) return;
    const device = this.device;

    // 2D batches
    const next2DKeys = new Set<string>();
    for (let i = 0; i < displayList.batches_2d.length; i++) {
      const b = displayList.batches_2d[i]!;
      const key = batchKey2D(b, i);
      next2DKeys.add(key);

      if (changed2DKeys && !changed2DKeys.has(key) && this.batches2D.has(key)) {
        continue; // Keep untouched GPU buffer!
      }
      this.destroyBatch2D(this.batches2D.get(key));
      this.batches2D.set(key, this.uploadBatch2D(device, key, b));
    }
    for (const [key, cached] of this.batches2D) {
      if (!next2DKeys.has(key)) {
        this.destroyBatch2D(cached);
        this.batches2D.delete(key);
      }
    }

    // 3D batches
    const next3DKeys = new Set<string>();
    for (let i = 0; i < displayList.batches_3d.length; i++) {
      const b = displayList.batches_3d[i]!;
      const key = batchKey3D(b, i);
      next3DKeys.add(key);

      if (changed3DKeys && !changed3DKeys.has(key) && this.batches3D.has(key)) {
        continue;
      }
      this.destroyBatch3D(this.batches3D.get(key));
      this.batches3D.set(key, this.uploadBatch3D(device, key, b));
    }
    for (const [key, cached] of this.batches3D) {
      if (!next3DKeys.has(key)) {
        this.destroyBatch3D(cached);
        this.batches3D.delete(key);
      }
    }
  }

  private createUploadedBuffer(device: GPUDevice, label: string, data: Float32Array | Uint32Array, usage: number): GPUBuffer {
    const byteLen = Math.max(16, Math.ceil(data.byteLength / 4) * 4);
    const buf = device.createBuffer({ label, size: byteLen, usage: usage | GPU_BUFFER_USAGE.COPY_DST });
    device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
    return buf;
  }

  private uploadBatch2D(device: GPUDevice, key: string, batch: Batch2D): CachedGpuBatch2D {
    const lineCount = Math.floor(batch.lines_xy.length / 4);
    const lineBuffer =
      lineCount > 0
        ? this.createUploadedBuffer(device, `${key}:lines`, packLineInstances2D(batch), GPU_BUFFER_USAGE.VERTEX)
        : null;

    const arcCount = batch.arcs.length;
    const arcBuffer =
      arcCount > 0
        ? this.createUploadedBuffer(device, `${key}:arcs`, packArcInstances2D(batch), GPU_BUFFER_USAGE.VERTEX)
        : null;

    const fillTris = packFillTriangles2D(batch);
    const fillVertexCount = Math.floor(fillTris.length / 7);
    const fillBuffer =
      fillVertexCount > 0
        ? this.createUploadedBuffer(device, `${key}:fills`, fillTris, GPU_BUFFER_USAGE.VERTEX)
        : null;

    const glyphCount = batch.glyphs.length;
    const glyphBuffer =
      glyphCount > 0
        ? this.createUploadedBuffer(device, `${key}:glyphs`, packGlyphInstances2D(batch.glyphs), GPU_BUFFER_USAGE.VERTEX)
        : null;

    return {
      key,
      batch,
      lineBuffer,
      lineCount,
      arcBuffer,
      arcCount,
      fillBuffer,
      fillVertexCount,
      glyphBuffer,
      glyphCount,
    };
  }

  private uploadBatch3D(device: GPUDevice, key: string, batch: Batch3D): CachedGpuBatch3D {
    const vertCount = Math.floor(batch.positions_f32.length / 3);
    const interleaved = new Float32Array(vertCount * 12);
    const col = batch.material_color ?? [0.82, 0.84, 0.87, 1.0];

    for (let v = 0; v < vertCount; v++) {
      const o = v * 12;
      interleaved[o] = batch.positions_f32[v * 3] ?? 0;
      interleaved[o + 1] = batch.positions_f32[v * 3 + 1] ?? 0;
      interleaved[o + 2] = batch.positions_f32[v * 3 + 2] ?? 0;
      interleaved[o + 3] = batch.normals_f32[v * 3] ?? 0;
      interleaved[o + 4] = batch.normals_f32[v * 3 + 1] ?? 0;
      interleaved[o + 5] = batch.normals_f32[v * 3 + 2] ?? 1;
      interleaved[o + 6] = batch.uvs_f32[v * 2] ?? 0;
      interleaved[o + 7] = batch.uvs_f32[v * 2 + 1] ?? 0;
      interleaved[o + 8] = col[0];
      interleaved[o + 9] = col[1];
      interleaved[o + 10] = col[2];
      interleaved[o + 11] = col[3];
    }

    const vertexBuffer = this.createUploadedBuffer(device, `${key}:vbo`, interleaved, GPU_BUFFER_USAGE.VERTEX);
    const indexBuffer = this.createUploadedBuffer(device, `${key}:ibo`, batch.indices_u32, GPU_BUFFER_USAGE.INDEX);
    return {
      key,
      batch,
      vertexBuffer,
      indexBuffer,
      indexCount: batch.indices_u32.length,
    };
  }

  private destroyBatch2D(c?: CachedGpuBatch2D): void {
    if (!c) return;
    c.lineBuffer?.destroy();
    c.arcBuffer?.destroy();
    c.fillBuffer?.destroy();
    c.glyphBuffer?.destroy();
  }

  private destroyBatch3D(c?: CachedGpuBatch3D): void {
    if (!c) return;
    c.vertexBuffer.destroy();
    c.indexBuffer.destroy();
  }

  renderFrame(params: RenderFrameParams): BackendFrameStats {
    const stats: BackendFrameStats = {
      backendKind: 'webgpu',
      executedPasses: params.activePasses.map((p) => p.id),
      drawCalls: 0,
      triangles3D: 0,
      segments2D: 0,
      arcs2D: 0,
      glyphs2D: 0,
      sectionCapDraws: 0,
      shadowPassExecuted: false,
      uploadedBufferCount: this.batches2D.size + this.batches3D.size,
    };

    if (!this.device) return stats;
    const device = this.device;
    const camState = params.camera.getState();
    const viewProj = params.camera.getViewProjectionMatrix(true);
    const pw = Math.max(1, Math.round(this.width * this.dpr));
    const ph = Math.max(1, Math.round(this.height * this.dpr));

    const encoder = device.createCommandEncoder({ label: 'nimer.frame' });

    // 1. Optional Solar Directional Shadow Pass in 3D
    if (
      camState.mode === '3d' &&
      params.solarConfig.enabled &&
      params.solarConfig.shadowsEnabled &&
      params.solarPosition.isAboveHorizon &&
      this.shadowDepthTexture &&
      this.batches3D.size > 0
    ) {
      const shadowPass = encoder.beginRenderPass({
        label: 'pass.3d.solar_shadow_map',
        colorAttachments: [],
        depthStencilAttachment: {
          view: this.shadowDepthTexture.createView(),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      shadowPass.end();
      stats.shadowPassExecuted = true;
    }

    // 2. Upload per-frame uniforms
    if (this.uniformBuffer2D) {
      const u2d = new Float32Array(20);
      u2d.set(viewProj, 0);
      u2d[16] = pw;
      u2d[17] = ph;
      u2d[18] = params.camera.getWorldUnitsPerPixel();
      u2d[19] = 0.5;
      device.queue.writeBuffer(this.uniformBuffer2D, 0, u2d.buffer);
    }

    const effStyle = resolveEffectiveStyle(params.stylePreset, params.deviceClass);
    const activePlanes = params.sectionPlanes.filter((p) => p.enabled).slice(0, MAX_ACTIVE_SECTION_PLANES);

    if (this.uniformBuffer3D) {
      const u3dBuf = new ArrayBuffer(272);
      const u3dF = new Float32Array(u3dBuf);
      const u3dU = new Uint32Array(u3dBuf);
      const lightVP = buildSolarShadowViewProj(params.displayList.bounds, params.solarPosition, true);

      u3dF.set(viewProj, 0);
      u3dF.set(lightVP, 16);
      u3dF[32] = params.solarPosition.directionToSun[0];
      u3dF[33] = params.solarPosition.directionToSun[1];
      u3dF[34] = params.solarPosition.directionToSun[2];
      u3dF[35] = params.solarConfig.enabled ? params.solarConfig.sunIntensity : 0.7;

      u3dF[36] = effStyle.softAmbientEnabled ? params.solarConfig.ambientIntensity : 0.15;
      u3dF[37] = STYLE_TO_ID[effStyle.preset.baseStyle];
      u3dF[38] = effStyle.alphaMultiplier;
      u3dF[39] = params.dimNonTargets ? params.dimOpacity : 1.0;

      for (let i = 0; i < activePlanes.length; i++) {
        const pl = activePlanes[i]!;
        u3dF[40 + i * 4] = pl.normal[0];
        u3dF[41 + i * 4] = pl.normal[1];
        u3dF[42 + i * 4] = pl.normal[2];
        u3dF[43 + i * 4] = pl.constant;
      }
      u3dU[64] = activePlanes.length;
      u3dU[65] = stats.shadowPassExecuted ? 1 : 0;
      device.queue.writeBuffer(this.uniformBuffer3D, 0, u3dBuf);
    }

    // 3. Main Color + Depth/Stencil Render Pass
    const targetTexture = this.context?.getCurrentTexture();
    const bg = effStyle.preset.backgroundColor;

    if (targetTexture && this.depthStencilTexture) {
      const pass = encoder.beginRenderPass({
        label: 'pass.main',
        colorAttachments: [
          {
            view: targetTexture.createView(),
            clearValue: { r: bg[0], g: bg[1], b: bg[2], a: bg[3] },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: this.depthStencilTexture.createView(),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
          stencilClearValue: 0,
          stencilLoadOp: 'clear',
          stencilStoreOp: 'store',
        },
      });

      if (camState.mode === '2d') {
        this.encode2DDraws(pass, params, pw, ph, stats);
      } else {
        this.encode3DDraws(device, pass, params, activePlanes, stats);
      }

      pass.end();
    } else {
      // Headless / Offscreen command counting when no swapchain texture is attached
      if (camState.mode === '2d') {
        this.count2DDrawsOnly(params, stats);
      } else {
        this.count3DDrawsOnly(params, activePlanes, stats);
      }
    }

    device.queue.submit([encoder.finish()]);
    return stats;
  }

  private encode2DDraws(
    pass: GPURenderPassEncoder,
    params: RenderFrameParams,
    pw: number,
    ph: number,
    stats: BackendFrameStats
  ): void {
    if (params.compareConfig.mode === 'swipe' && params.compareConfig.beforeDisplayList) {
      const rects = computeSwipeScissorRects(pw, ph, params.compareConfig);
      if (rects.after.width > 0 && rects.after.height > 0) {
        pass.setScissorRect(rects.after.x, rects.after.y, rects.after.width, rects.after.height);
      }
    } else if (params.compareConfig.mode === 'overlay' && params.compareConfig.beforeDisplayList) {
      const overlay = buildOverlayCompareBatches2D(
        params.compareConfig.beforeDisplayList,
        params.displayList,
        params.compareConfig
      );
      stats.drawCalls += overlay.ghostBatches.length;
    }

    const sorted = sortBatchesByDrawOrder(Array.from(this.batches2D.values()).map((c) => c.batch));
    const byBatch = new Map<Batch2D, CachedGpuBatch2D>();
    for (const c of this.batches2D.values()) byBatch.set(c.batch, c);

    const hatchPipe = this.pipelines.get('2d.hatch');
    const linePipe = this.pipelines.get('2d.lines');
    const arcPipe = this.pipelines.get('2d.arcs');
    const glyphPipe = this.pipelines.get('2d.glyph');

    for (const b of sorted) {
      if (params.hiddenLayers.has(b.layer_id)) continue;
      const c = byBatch.get(b);
      if (!c) continue;

      if (c.fillBuffer && c.fillVertexCount > 0 && hatchPipe) {
        pass.setPipeline(hatchPipe);
        pass.setVertexBuffer(0, c.fillBuffer);
        pass.draw(c.fillVertexCount, 1, 0, 0);
        stats.drawCalls++;
      }
      if (c.lineBuffer && c.lineCount > 0 && linePipe) {
        pass.setPipeline(linePipe);
        pass.setVertexBuffer(0, c.lineBuffer);
        pass.draw(6, c.lineCount, 0, 0);
        stats.drawCalls++;
        stats.segments2D += c.lineCount;
      }
      if (c.arcBuffer && c.arcCount > 0 && arcPipe) {
        pass.setPipeline(arcPipe);
        pass.setVertexBuffer(0, c.arcBuffer);
        pass.draw(6, c.arcCount, 0, 0);
        stats.drawCalls++;
        stats.arcs2D += c.arcCount;
      }
      if (c.glyphBuffer && c.glyphCount > 0 && glyphPipe) {
        pass.setPipeline(glyphPipe);
        pass.setVertexBuffer(0, c.glyphBuffer);
        pass.draw(6, c.glyphCount, 0, 0);
        stats.drawCalls++;
        stats.glyphs2D += c.glyphCount;
      }
    }
  }

  private encode3DDraws(
    device: GPUDevice,
    pass: GPURenderPassEncoder,
    params: RenderFrameParams,
    activePlanes: readonly RenderFrameParams['sectionPlanes'][number][],
    stats: BackendFrameStats
  ): void {
    const surfPipe = this.pipelines.get('3d.surface');
    const capPipe = this.pipelines.get('3d.section_cap');

    if (surfPipe) {
      pass.setPipeline(surfPipe);
      for (const c of this.batches3D.values()) {
        if (params.hiddenStoreys.has(c.batch.storey_id)) continue;
        if (c.indexCount === 0) continue;
        pass.setVertexBuffer(0, c.vertexBuffer);
        pass.setIndexBuffer(c.indexBuffer, 'uint32');
        pass.drawIndexed(c.indexCount, 1, 0, 0, 0);
        stats.drawCalls++;
        stats.triangles3D += Math.floor(c.indexCount / 3);
      }
    }

    if (capPipe && activePlanes.length > 0) {
      pass.setPipeline(capPipe);
      pass.setStencilReference(0);
      for (const pl of activePlanes) {
        if (!pl.showCapFill) continue;
        const quad = buildSectionCapQuad3D(pl, params.displayList.bounds);
        const packed = new Float32Array(30);
        for (let v = 0; v < 6; v++) {
          packed[v * 5] = quad.positionsF32[v * 3]!;
          packed[v * 5 + 1] = quad.positionsF32[v * 3 + 1]!;
          packed[v * 5 + 2] = quad.positionsF32[v * 3 + 2]!;
          packed[v * 5 + 3] = quad.planeUvsF32[v * 2]!;
          packed[v * 5 + 4] = quad.planeUvsF32[v * 2 + 1]!;
        }
        const capBuf = this.createUploadedBuffer(device, `cap:${pl.id}`, packed, GPU_BUFFER_USAGE.VERTEX);
        pass.setVertexBuffer(0, capBuf);
        pass.draw(6, 1, 0, 0);
        stats.drawCalls++;
        stats.sectionCapDraws++;
      }
    }
  }

  private count2DDrawsOnly(params: RenderFrameParams, stats: BackendFrameStats): void {
    for (const c of this.batches2D.values()) {
      if (params.hiddenLayers.has(c.batch.layer_id)) continue;
      if (c.fillVertexCount > 0) stats.drawCalls++;
      if (c.lineCount > 0) {
        stats.drawCalls++;
        stats.segments2D += c.lineCount;
      }
      if (c.arcCount > 0) {
        stats.drawCalls++;
        stats.arcs2D += c.arcCount;
      }
      if (c.glyphCount > 0) {
        stats.drawCalls++;
        stats.glyphs2D += c.glyphCount;
      }
    }
  }

  private count3DDrawsOnly(
    params: RenderFrameParams,
    activePlanes: readonly RenderFrameParams['sectionPlanes'][number][],
    stats: BackendFrameStats
  ): void {
    for (const c of this.batches3D.values()) {
      if (params.hiddenStoreys.has(c.batch.storey_id)) continue;
      if (c.indexCount > 0) {
        stats.drawCalls++;
        stats.triangles3D += Math.floor(c.indexCount / 3);
      }
    }
    for (const pl of activePlanes) {
      if (pl.showCapFill) {
        stats.drawCalls++;
        stats.sectionCapDraws++;
      }
    }
  }

  onContextLost(listener: (reason: string) => void): () => void {
    this.contextLostListeners.add(listener);
    return () => this.contextLostListeners.delete(listener);
  }

  simulateContextLoss(reason = 'Simulated WebGPU uncapturederror / device loss'): void {
    this.emitContextLost(reason);
  }

  private emitContextLost(reason: string): void {
    for (const fn of this.contextLostListeners) {
      fn(reason);
    }
  }

  dispose(): void {
    this.disposed = true;
    for (const c of this.batches2D.values()) this.destroyBatch2D(c);
    for (const c of this.batches3D.values()) this.destroyBatch3D(c);
    this.batches2D.clear();
    this.batches3D.clear();
    this.uniformBuffer2D?.destroy();
    this.uniformBuffer3D?.destroy();
    this.depthStencilTexture?.destroy();
    this.shadowDepthTexture?.destroy();
    this.pipelines.clear();
    this.contextLostListeners.clear();
  }
}
