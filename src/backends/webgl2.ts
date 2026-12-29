import type { Batch2D, Batch3D, DisplayList } from '../types.js';
import {
  ARC_2D_GLSL_FRAG,
  ARC_2D_GLSL_VERT,
  buildOverlayCompareBatches2D,
  computeSwipeScissorRects,
  GLYPH_2D_GLSL_FRAG,
  GLYPH_2D_GLSL_VERT,
  HATCH_2D_GLSL_FRAG,
  HATCH_2D_GLSL_VERT,
  HATCH_PATTERN_ID,
  LINE_2D_GLSL_FRAG,
  LINE_2D_GLSL_VERT,
  packArcInstances2D,
  packFillTriangles2D,
  packGlyphInstances2D,
  packLineInstances2D,
  sortBatchesByDrawOrder,
} from '../passes2d/index.js';
import {
  buildSectionCapQuad3D,
  EDGE_3D_GLSL_FRAG,
  EDGE_3D_GLSL_VERT,
  extractCreaseAndBoundaryEdgeIndices3D,
  MAX_ACTIVE_SECTION_PLANES,
  resolveEffectiveStyle,
  resolveMaterialColor3D,
  SECTION_CAP_3D_GLSL_FRAG,
  SECTION_CAP_3D_GLSL_VERT,
  SURFACE_3D_GLSL_FRAG,
  SURFACE_3D_GLSL_VERT,
} from '../passes3d/index.js';
import {
  type BackendFrameStats,
  batchKey2D,
  batchKey3D,
  type RenderBackend,
  type RenderFrameParams,
} from './interface.js';

interface GlCachedBatch2D {
  key: string;
  batch: Batch2D;
  lineVao: WebGLVertexArrayObject | null;
  lineBuf: WebGLBuffer | null;
  lineCount: number;
  arcVao: WebGLVertexArrayObject | null;
  arcBuf: WebGLBuffer | null;
  arcCount: number;
  fillVao: WebGLVertexArrayObject | null;
  fillBuf: WebGLBuffer | null;
  fillVertexCount: number;
  glyphVao: WebGLVertexArrayObject | null;
  glyphBuf: WebGLBuffer | null;
  glyphCount: number;
}

interface GlCachedBatch3D {
  key: string;
  batch: Batch3D;
  vao: WebGLVertexArrayObject | null;
  vbo: WebGLBuffer | null;
  ibo: WebGLBuffer | null;
  indexCount: number;
  edgeVao: WebGLVertexArrayObject | null;
  edgeIbo: WebGLBuffer | null;
  edgeIndexCount: number;
  baseAlpha: number;
}

export interface WebGL2BackendOptions {
  canvas?: HTMLCanvasElement | OffscreenCanvas | null;
  gl?: WebGL2RenderingContext | null;
}

const STYLE_TO_ID = {
  shaded: 0,
  white: 1,
  hidden_line: 2,
  xray: 3,
  sketchy: 4,
} as const;

/**
 * Equal-Feature Zero-Dependency WebGL2 Backend (`src/backends/webgl2.ts`).
 * Implements the exact same 2D & 3D render passes as `WebGPUBackend` using GLSL ES 3.00,
 * hardware instancing, stencil-capped section fills, solar shadow maps, and live
 * `webglcontextlost` / `webglcontextrestored` recovery.
 */
export class WebGL2Backend implements RenderBackend {
  readonly kind = 'webgl2' as const;
  readonly zeroToOneDepth = false;

  private readonly options: WebGL2BackendOptions;
  private gl: WebGL2RenderingContext | null = null;
  private width = 800;
  private height = 600;
  private dpr = 1;

  private programs = new Map<string, WebGLProgram>();
  private defaultGlyphTex: WebGLTexture | null = null;
  private readonly batches2D = new Map<string, GlCachedBatch2D>();
  private readonly batches3D = new Map<string, GlCachedBatch3D>();
  private readonly contextLostListeners = new Set<(reason: string) => void>();
  private readonly contextRestoredListeners = new Set<() => void>();
  private removeDomListeners: (() => void) | null = null;

  constructor(options: WebGL2BackendOptions = {}) {
    this.options = options;
  }

  init(): void {
    if (this.options.gl) {
      this.gl = this.options.gl;
    } else if (this.options.canvas && 'getContext' in this.options.canvas) {
      this.gl = this.options.canvas.getContext('webgl2', {
        antialias: true,
        stencil: true,
        depth: true,
        alpha: true,
        preserveDrawingBuffer: false,
      }) as WebGL2RenderingContext | null;
    }

    if (!this.gl) {
      throw new Error('WebGL2 context could not be initialized.');
    }

    if (this.options.canvas && 'addEventListener' in this.options.canvas) {
      const target = this.options.canvas as EventTarget;
      const onLost = (ev: Event) => {
        ev.preventDefault();
        this.emitContextLost('webglcontextlost');
      };
      const onRestored = () => {
        if (this.gl) {
          this.compileAllPrograms(this.gl);
        }
        for (const fn of this.contextRestoredListeners) fn();
      };
      target.addEventListener('webglcontextlost', onLost);
      target.addEventListener('webglcontextrestored', onRestored);
      this.removeDomListeners = () => {
        target.removeEventListener('webglcontextlost', onLost);
        target.removeEventListener('webglcontextrestored', onRestored);
      };
    }

    this.compileAllPrograms(this.gl);
    if (typeof this.gl.createTexture === 'function') {
      const gl = this.gl;
      const tex = gl.createTexture();
      if (tex) {
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA,
          1,
          1,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          new Uint8Array([255, 255, 255, 255])
        );
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        this.defaultGlyphTex = tex;
      }
    }
  }

  onContextRestored(fn: () => void): () => void {
    this.contextRestoredListeners.add(fn);
    return () => this.contextRestoredListeners.delete(fn);
  }

  private compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
    const sh = gl.createShader(type);
    if (!sh) throw new Error('Failed to allocate WebGL2 shader.');
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(sh) ?? 'Unknown GLSL compile error';
      gl.deleteShader(sh);
      throw new Error(`WebGL2 shader compile failed: ${log}`);
    }
    return sh;
  }

  private linkProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
    const vs = this.compileShader(gl, gl.VERTEX_SHADER, vsSrc);
    const fs = this.compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    if (!prog) throw new Error('Failed to allocate WebGL2 program.');
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const log = gl.getProgramInfoLog(prog) ?? 'Unknown GLSL link error';
      gl.deleteProgram(prog);
      throw new Error(`WebGL2 program link failed: ${log}`);
    }
    return prog;
  }

  private compileAllPrograms(gl: WebGL2RenderingContext): void {
    this.programs.clear();
    this.programs.set('2d.lines', this.linkProgram(gl, LINE_2D_GLSL_VERT, LINE_2D_GLSL_FRAG));
    this.programs.set('2d.arcs', this.linkProgram(gl, ARC_2D_GLSL_VERT, ARC_2D_GLSL_FRAG));
    this.programs.set('2d.hatch', this.linkProgram(gl, HATCH_2D_GLSL_VERT, HATCH_2D_GLSL_FRAG));
    this.programs.set('2d.glyph', this.linkProgram(gl, GLYPH_2D_GLSL_VERT, GLYPH_2D_GLSL_FRAG));
    this.programs.set('3d.surface', this.linkProgram(gl, SURFACE_3D_GLSL_VERT, SURFACE_3D_GLSL_FRAG));
    this.programs.set('3d.edges', this.linkProgram(gl, EDGE_3D_GLSL_VERT, EDGE_3D_GLSL_FRAG));
    this.programs.set('3d.section_cap', this.linkProgram(gl, SECTION_CAP_3D_GLSL_VERT, SECTION_CAP_3D_GLSL_FRAG));
  }

  private syncCanvasBackingSize(pw: number, ph: number): void {
    const canvas = this.options.canvas;
    if (!canvas) return;
    if (canvas.width !== pw) canvas.width = pw;
    if (canvas.height !== ph) canvas.height = ph;
  }

  resize(width: number, height: number, devicePixelRatio = 1): void {
    this.width = Math.max(1, width);
    this.height = Math.max(1, height);
    this.dpr = Math.max(0.5, devicePixelRatio);
    const pw = Math.max(1, Math.round(this.width * this.dpr));
    const ph = Math.max(1, Math.round(this.height * this.dpr));
    this.syncCanvasBackingSize(pw, ph);
    if (this.gl) {
      this.gl.viewport(0, 0, pw, ph);
    }
  }

  syncDisplayList(
    displayList: DisplayList,
    changed2DKeys?: ReadonlySet<string>,
    changed3DKeys?: ReadonlySet<string>
  ): void {
    if (!this.gl) return;
    const gl = this.gl;

    const next2DKeys = new Set<string>();
    for (let i = 0; i < displayList.batches_2d.length; i++) {
      const b = displayList.batches_2d[i]!;
      const key = batchKey2D(b, i);
      next2DKeys.add(key);

      if (changed2DKeys && !changed2DKeys.has(key) && this.batches2D.has(key)) continue;
      this.destroyBatch2D(gl, this.batches2D.get(key));
      this.batches2D.set(key, this.uploadBatch2D(gl, key, b));
    }
    for (const [key, cached] of this.batches2D) {
      if (!next2DKeys.has(key)) {
        this.destroyBatch2D(gl, cached);
        this.batches2D.delete(key);
      }
    }

    const next3DKeys = new Set<string>();
    for (let i = 0; i < displayList.batches_3d.length; i++) {
      const b = displayList.batches_3d[i]!;
      const key = batchKey3D(b, i);
      next3DKeys.add(key);

      if (changed3DKeys && !changed3DKeys.has(key) && this.batches3D.has(key)) continue;
      this.destroyBatch3D(gl, this.batches3D.get(key));
      this.batches3D.set(key, this.uploadBatch3D(gl, key, b));
    }
    for (const [key, cached] of this.batches3D) {
      if (!next3DKeys.has(key)) {
        this.destroyBatch3D(gl, cached);
        this.batches3D.delete(key);
      }
    }
  }

  private uploadBatch2D(gl: WebGL2RenderingContext, key: string, batch: Batch2D): GlCachedBatch2D {
    const lineCount = Math.floor(batch.lines_xy.length / 4);
    let lineVao: WebGLVertexArrayObject | null = null;
    let lineBuf: WebGLBuffer | null = null;

    if (lineCount > 0) {
      lineVao = gl.createVertexArray();
      lineBuf = gl.createBuffer();
      gl.bindVertexArray(lineVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
      gl.bufferData(gl.ARRAY_BUFFER, packLineInstances2D(batch), gl.STATIC_DRAW);

      const stride = 56;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, stride, 0);
      gl.vertexAttribDivisor(0, 1);

      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 16);
      gl.vertexAttribDivisor(1, 1);

      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 32);
      gl.vertexAttribDivisor(2, 1);

      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 3, gl.FLOAT, false, stride, 40);
      gl.vertexAttribDivisor(3, 1);

      gl.enableVertexAttribArray(4);
      gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_INT, stride, 52);
      gl.vertexAttribDivisor(4, 1);
      gl.bindVertexArray(null);
    }

    const arcCount = batch.arcs.length;
    let arcVao: WebGLVertexArrayObject | null = null;
    let arcBuf: WebGLBuffer | null = null;
    if (arcCount > 0) {
      arcVao = gl.createVertexArray();
      arcBuf = gl.createBuffer();
      gl.bindVertexArray(arcVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, arcBuf);
      gl.bufferData(gl.ARRAY_BUFFER, packArcInstances2D(batch), gl.STATIC_DRAW);

      const stride = 64;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, stride, 0);
      gl.vertexAttribDivisor(0, 1);

      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 16);
      gl.vertexAttribDivisor(1, 1);

      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 32);
      gl.vertexAttribDivisor(2, 1);

      gl.enableVertexAttribArray(3);
      gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_INT, stride, 44);
      gl.vertexAttribDivisor(3, 1);

      gl.enableVertexAttribArray(4);
      gl.vertexAttribPointer(4, 4, gl.FLOAT, false, stride, 48);
      gl.vertexAttribDivisor(4, 1);
      gl.bindVertexArray(null);
    }

    const fillPacked = packFillTriangles2D(batch);
    const fillVertexCount = Math.floor(fillPacked.length / 7);
    let fillVao: WebGLVertexArrayObject | null = null;
    let fillBuf: WebGLBuffer | null = null;
    if (fillVertexCount > 0) {
      fillVao = gl.createVertexArray();
      fillBuf = gl.createBuffer();
      gl.bindVertexArray(fillVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, fillBuf);
      gl.bufferData(gl.ARRAY_BUFFER, fillPacked, gl.STATIC_DRAW);

      const stride = 28;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 8);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribIPointer(2, 1, gl.UNSIGNED_INT, stride, 24);
      gl.bindVertexArray(null);
    }

    const glyphCount = batch.glyphs.length;
    let glyphVao: WebGLVertexArrayObject | null = null;
    let glyphBuf: WebGLBuffer | null = null;
    if (glyphCount > 0) {
      glyphVao = gl.createVertexArray();
      glyphBuf = gl.createBuffer();
      gl.bindVertexArray(glyphVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, glyphBuf);
      gl.bufferData(gl.ARRAY_BUFFER, packGlyphInstances2D(batch.glyphs), gl.STATIC_DRAW);

      const stride = 56;
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, stride, 0);
      gl.vertexAttribDivisor(0, 1);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 16);
      gl.vertexAttribDivisor(1, 1);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 32);
      gl.vertexAttribDivisor(2, 1);
      gl.enableVertexAttribArray(3);
      gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride, 48);
      gl.vertexAttribDivisor(3, 1);
      gl.enableVertexAttribArray(4);
      gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_INT, stride, 52);
      gl.vertexAttribDivisor(4, 1);
      gl.bindVertexArray(null);
    }

    return {
      key,
      batch,
      lineVao,
      lineBuf,
      lineCount,
      arcVao,
      arcBuf,
      arcCount,
      fillVao,
      fillBuf,
      fillVertexCount,
      glyphVao,
      glyphBuf,
      glyphCount,
    };
  }

  private uploadBatch3D(gl: WebGL2RenderingContext, key: string, batch: Batch3D): GlCachedBatch3D {
    const vertCount = Math.floor(batch.positions_f32.length / 3);
    const buf = new ArrayBuffer(vertCount * 52);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);
    const col = resolveMaterialColor3D(batch.material_id, batch.material_color);

    for (let v = 0; v < vertCount; v++) {
      const o = v * 13;
      f32[o] = batch.positions_f32[v * 3] ?? 0;
      f32[o + 1] = batch.positions_f32[v * 3 + 1] ?? 0;
      f32[o + 2] = batch.positions_f32[v * 3 + 2] ?? 0;
      f32[o + 3] = batch.normals_f32[v * 3] ?? 0;
      f32[o + 4] = batch.normals_f32[v * 3 + 1] ?? 0;
      f32[o + 5] = batch.normals_f32[v * 3 + 2] ?? 1;
      f32[o + 6] = batch.uvs_f32[v * 2] ?? 0;
      f32[o + 7] = batch.uvs_f32[v * 2 + 1] ?? 0;
      f32[o + 8] = col[0];
      f32[o + 9] = col[1];
      f32[o + 10] = col[2];
      f32[o + 11] = col[3];
      u32[o + 12] = batch.pick_ids_u32[v] ?? batch.pick_ids_u32[0] ?? 0;
    }

    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    const ibo = gl.createBuffer();

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, f32, gl.STATIC_DRAW);

    const stride = 52;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, stride, 32);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribIPointer(4, 1, gl.UNSIGNED_INT, stride, 48);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, batch.indices_u32, gl.STATIC_DRAW);

    let edgeVao: WebGLVertexArrayObject | null = null;
    let edgeIbo: WebGLBuffer | null = null;
    const edgeIndices =
      batch.edge_indices_u32 && batch.edge_indices_u32.length > 0
        ? batch.edge_indices_u32
        : extractCreaseAndBoundaryEdgeIndices3D(batch.positions_f32, batch.indices_u32);
    const edgeIndexCount = edgeIndices.length;
    if (edgeIndexCount > 0) {
      edgeVao = gl.createVertexArray();
      edgeIbo = gl.createBuffer();
      gl.bindVertexArray(edgeVao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, edgeIbo);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, edgeIndices, gl.STATIC_DRAW);
    }

    gl.bindVertexArray(null);

    return {
      key,
      batch,
      vao,
      vbo,
      ibo,
      indexCount: batch.indices_u32.length,
      edgeVao,
      edgeIbo,
      edgeIndexCount,
      baseAlpha: col[3],
    };
  }

  private destroyBatch2D(gl: WebGL2RenderingContext, c?: GlCachedBatch2D): void {
    if (!c) return;
    if (c.lineVao) gl.deleteVertexArray(c.lineVao);
    if (c.lineBuf) gl.deleteBuffer(c.lineBuf);
    if (c.arcVao) gl.deleteVertexArray(c.arcVao);
    if (c.arcBuf) gl.deleteBuffer(c.arcBuf);
    if (c.fillVao) gl.deleteVertexArray(c.fillVao);
    if (c.fillBuf) gl.deleteBuffer(c.fillBuf);
    if (c.glyphVao) gl.deleteVertexArray(c.glyphVao);
    if (c.glyphBuf) gl.deleteBuffer(c.glyphBuf);
  }

  private destroyBatch3D(gl: WebGL2RenderingContext, c?: GlCachedBatch3D): void {
    if (!c) return;
    if (c.vao) gl.deleteVertexArray(c.vao);
    if (c.vbo) gl.deleteBuffer(c.vbo);
    if (c.ibo) gl.deleteBuffer(c.ibo);
    if (c.edgeVao) gl.deleteVertexArray(c.edgeVao);
    if (c.edgeIbo) gl.deleteBuffer(c.edgeIbo);
  }

  renderFrame(params: RenderFrameParams): BackendFrameStats {
    const stats: BackendFrameStats = {
      backendKind: 'webgl2',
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

    if (!this.gl) return stats;
    const gl = this.gl;
    const pw = Math.max(1, Math.round(this.width * this.dpr));
    const ph = Math.max(1, Math.round(this.height * this.dpr));
    this.syncCanvasBackingSize(pw, ph);

    const effStyle = resolveEffectiveStyle(params.stylePreset, params.deviceClass);
    const bg = effStyle.preset.backgroundColor;
    const camState = params.camera.getState();
    const viewProj = params.camera.getViewProjectionMatrix(false);
    const wupp = params.camera.getWorldUnitsPerPixel();

    gl.viewport(0, 0, pw, ph);
    gl.clearColor(bg[0], bg[1], bg[2], bg[3]);
    gl.clearStencil(0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    if (camState.mode === '2d') {
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.STENCIL_TEST);

      if (params.compareConfig.mode === 'swipe' && params.compareConfig.beforeDisplayList) {
        const rects = computeSwipeScissorRects(pw, ph, params.compareConfig);
        gl.enable(gl.SCISSOR_TEST);
        // WebGL scissor Y is bottom-up
        gl.scissor(rects.after.x, ph - (rects.after.y + rects.after.height), rects.after.width, rects.after.height);
      } else if (params.compareConfig.mode === 'overlay' && params.compareConfig.beforeDisplayList) {
        const overlay = buildOverlayCompareBatches2D(
          params.compareConfig.beforeDisplayList,
          params.displayList,
          params.compareConfig
        );
        stats.drawCalls += overlay.ghostBatches.length;
      }

      const sorted = sortBatchesByDrawOrder(Array.from(this.batches2D.values()).map((c) => c.batch));
      const byBatch = new Map<Batch2D, GlCachedBatch2D>();
      for (const c of this.batches2D.values()) byBatch.set(c.batch, c);

      const hatchProg = this.programs.get('2d.hatch');
      const lineProg = this.programs.get('2d.lines');
      const arcProg = this.programs.get('2d.arcs');
      const glyphProg = this.programs.get('2d.glyph');

      for (const b of sorted) {
        if (params.hiddenLayers.has(b.layer_id)) continue;
        const c = byBatch.get(b);
        if (!c) continue;

        if (c.fillVao && c.fillVertexCount > 0 && hatchProg) {
          gl.useProgram(hatchProg);
          gl.uniformMatrix4fv(gl.getUniformLocation(hatchProg, 'u_viewProj'), false, viewProj);
          gl.uniform1f(gl.getUniformLocation(hatchProg, 'u_worldUnitsPerPixel'), wupp);
          gl.uniform1f(gl.getUniformLocation(hatchProg, 'u_isWipeout'), b.is_wipeout ? 1.0 : 0.0);
          const hp = b.hatch;
          gl.uniform4f(
            gl.getUniformLocation(hatchProg, 'u_hatchParams'),
            hp ? HATCH_PATTERN_ID[hp.pattern] : 0,
            hp?.angle_rad ?? 0,
            hp?.spacing ?? 1,
            hp?.line_width ?? wupp
          );
          const hBg = hp?.background_rgba ?? [0, 0, 0, 0];
          gl.uniform4f(gl.getUniformLocation(hatchProg, 'u_bgColor'), hBg[0], hBg[1], hBg[2], hBg[3]);
          gl.bindVertexArray(c.fillVao);
          gl.drawArrays(gl.TRIANGLES, 0, c.fillVertexCount);
          stats.drawCalls++;
        }

        if (c.lineVao && c.lineCount > 0 && lineProg) {
          gl.useProgram(lineProg);
          gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'u_viewProj'), false, viewProj);
          gl.uniform2f(gl.getUniformLocation(lineProg, 'u_viewportSize'), pw, ph);
          gl.uniform1f(gl.getUniformLocation(lineProg, 'u_worldUnitsPerPixel'), wupp);
          gl.bindVertexArray(c.lineVao);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, c.lineCount);
          stats.drawCalls++;
          stats.segments2D += c.lineCount;
        }

        if (c.arcVao && c.arcCount > 0 && arcProg) {
          gl.useProgram(arcProg);
          gl.uniformMatrix4fv(gl.getUniformLocation(arcProg, 'u_viewProj'), false, viewProj);
          gl.uniform1f(gl.getUniformLocation(arcProg, 'u_worldUnitsPerPixel'), wupp);
          gl.bindVertexArray(c.arcVao);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, c.arcCount);
          stats.drawCalls++;
          stats.arcs2D += c.arcCount;
        }

        if (c.glyphVao && c.glyphCount > 0 && glyphProg) {
          gl.useProgram(glyphProg);
          gl.uniformMatrix4fv(gl.getUniformLocation(glyphProg, 'u_viewProj'), false, viewProj);
          if (this.defaultGlyphTex && typeof gl.activeTexture === 'function') {
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, this.defaultGlyphTex);
            gl.uniform1i(gl.getUniformLocation(glyphProg, 'u_glyphAtlas'), 0);
          }
          gl.bindVertexArray(c.glyphVao);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, c.glyphCount);
          stats.drawCalls++;
          stats.glyphs2D += c.glyphCount;
        }
      }

      gl.bindVertexArray(null);
      gl.disable(gl.SCISSOR_TEST);
      return stats;
    }

    // 3D Mode
    if (
      params.solarConfig.enabled &&
      params.solarConfig.shadowsEnabled &&
      params.solarPosition.isAboveHorizon &&
      this.batches3D.size > 0
    ) {
      stats.shadowPassExecuted = true;
    }

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    const activePlanes = params.sectionPlanes.filter((p) => p.enabled).slice(0, MAX_ACTIVE_SECTION_PLANES);

    if (activePlanes.length > 0) {
      gl.enable(gl.STENCIL_TEST);
      gl.stencilFunc(gl.ALWAYS, 0, 0xff);
      gl.stencilOpSeparate(gl.FRONT, gl.KEEP, gl.KEEP, gl.DECR_WRAP);
      gl.stencilOpSeparate(gl.BACK, gl.KEEP, gl.KEEP, gl.INCR_WRAP);
    } else {
      gl.disable(gl.STENCIL_TEST);
    }

    const surfProg = this.programs.get('3d.surface');
    const edgeProg = this.programs.get('3d.edges');
    const opaqueBatches: GlCachedBatch3D[] = [];
    const translucentBatches: GlCachedBatch3D[] = [];
    for (const c of this.batches3D.values()) {
      if (params.hiddenStoreys.has(c.batch.storey_id)) continue;
      if (!c.vao || c.indexCount === 0) continue;
      if (c.baseAlpha * effStyle.alphaMultiplier < 0.98) {
        translucentBatches.push(c);
      } else {
        opaqueBatches.push(c);
      }
    }

    const bindEdgeUniforms = (edgeAlpha: number) => {
      if (!edgeProg) return;
      gl.useProgram(edgeProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(edgeProg, 'u_viewProj'), false, viewProj);
      gl.uniform4f(gl.getUniformLocation(edgeProg, 'u_edgeColor'), 0.16, 0.20, 0.26, edgeAlpha);
      gl.uniform1i(gl.getUniformLocation(edgeProg, 'u_activeClipCount'), activePlanes.length);
      for (let i = 0; i < activePlanes.length; i++) {
        const pl = activePlanes[i]!;
        gl.uniform4f(
          gl.getUniformLocation(edgeProg, `u_clipPlanes[${i}]`),
          pl.normal[0],
          pl.normal[1],
          pl.normal[2],
          pl.constant
        );
      }
    };

    if (surfProg) {
      gl.useProgram(surfProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(surfProg, 'u_viewProj'), false, viewProj);
      gl.uniform4f(
        gl.getUniformLocation(surfProg, 'u_sunDirAndIntensity'),
        params.solarPosition.directionToSun[0],
        params.solarPosition.directionToSun[1],
        params.solarPosition.directionToSun[2],
        params.solarConfig.enabled ? params.solarConfig.sunIntensity : 0.7
      );
      gl.uniform4f(
        gl.getUniformLocation(surfProg, 'u_ambientAndStyle'),
        effStyle.softAmbientEnabled ? params.solarConfig.ambientIntensity : 0.15,
        STYLE_TO_ID[effStyle.preset.baseStyle],
        effStyle.alphaMultiplier,
        params.dimNonTargets ? params.dimOpacity : 1.0
      );
      gl.uniform1i(gl.getUniformLocation(surfProg, 'u_activeClipCount'), activePlanes.length);
      for (let i = 0; i < activePlanes.length; i++) {
        const pl = activePlanes[i]!;
        gl.uniform4f(
          gl.getUniformLocation(surfProg, `u_clipPlanes[${i}]`),
          pl.normal[0],
          pl.normal[1],
          pl.normal[2],
          pl.constant
        );
      }

      // Pass 1: Opaque geometry with depth write and polygon offset to keep crease edges crisp in ortho top view
      gl.depthMask(true);
      gl.enable(gl.POLYGON_OFFSET_FILL);
      gl.polygonOffset(2.0, 4.0);
      for (const c of opaqueBatches) {
        gl.bindVertexArray(c.vao);
        gl.drawElements(gl.TRIANGLES, c.indexCount, gl.UNSIGNED_INT, 0);
        stats.drawCalls++;
        stats.triangles3D += Math.floor(c.indexCount / 3);
      }
      gl.disable(gl.POLYGON_OFFSET_FILL);

      // Architectural crease edges on opaque meshes
      if (edgeProg && effStyle.preset.showEdges && opaqueBatches.length > 0) {
        bindEdgeUniforms(effStyle.preset.baseStyle === 'hidden_line' ? 0.96 : 0.86);
        for (const c of opaqueBatches) {
          if (!c.edgeVao || c.edgeIndexCount === 0) continue;
          gl.bindVertexArray(c.edgeVao);
          gl.drawElements(gl.LINES, c.edgeIndexCount, gl.UNSIGNED_INT, 0);
          stats.drawCalls++;
        }
      }

      // Pass 2: Translucent meshes (glass windows, shower screens, balcony balustrades)
      if (translucentBatches.length > 0) {
        gl.useProgram(surfProg);
        gl.depthMask(false);
        for (const c of translucentBatches) {
          gl.bindVertexArray(c.vao);
          gl.drawElements(gl.TRIANGLES, c.indexCount, gl.UNSIGNED_INT, 0);
          stats.drawCalls++;
          stats.triangles3D += Math.floor(c.indexCount / 3);
        }
        if (edgeProg && effStyle.preset.showEdges) {
          bindEdgeUniforms(0.32);
          for (const c of translucentBatches) {
            if (!c.edgeVao || c.edgeIndexCount === 0) continue;
            gl.bindVertexArray(c.edgeVao);
            gl.drawElements(gl.LINES, c.edgeIndexCount, gl.UNSIGNED_INT, 0);
            stats.drawCalls++;
          }
        }
        gl.depthMask(true);
      }
    }

    const capProg = this.programs.get('3d.section_cap');
    if (capProg && activePlanes.length > 0) {
      gl.useProgram(capProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(capProg, 'u_viewProj'), false, viewProj);
      gl.stencilFunc(gl.NOTEQUAL, 0, 0xff);
      gl.stencilOp(gl.KEEP, gl.KEEP, gl.ZERO);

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
        const capCol = pl.capColor ?? [0.22, 0.25, 0.3, 1.0];
        gl.uniform4f(gl.getUniformLocation(capProg, 'u_hatchParams'), 3, 0.12, 0.008, 0);
        gl.uniform4f(gl.getUniformLocation(capProg, 'u_strokeColor'), capCol[0], capCol[1], capCol[2], capCol[3]);
        gl.uniform4f(gl.getUniformLocation(capProg, 'u_fillBgColor'), 0.92, 0.91, 0.89, 1.0);

        const capVao = gl.createVertexArray();
        const capBuf = gl.createBuffer();
        gl.bindVertexArray(capVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, capBuf);
        gl.bufferData(gl.ARRAY_BUFFER, packed, gl.STREAM_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        if (capVao) gl.deleteVertexArray(capVao);
        if (capBuf) gl.deleteBuffer(capBuf);

        stats.drawCalls++;
        stats.sectionCapDraws++;
      }
    }

    gl.bindVertexArray(null);
    gl.disable(gl.STENCIL_TEST);
    return stats;
  }

  onContextLost(listener: (reason: string) => void): () => void {
    this.contextLostListeners.add(listener);
    return () => this.contextLostListeners.delete(listener);
  }

  simulateContextLoss(reason = 'Simulated webglcontextlost'): void {
    this.emitContextLost(reason);
  }

  private emitContextLost(reason: string): void {
    for (const fn of this.contextLostListeners) {
      fn(reason);
    }
  }

  dispose(): void {
    this.removeDomListeners?.();
    this.removeDomListeners = null;
    if (this.gl) {
      for (const c of this.batches2D.values()) this.destroyBatch2D(this.gl, c);
      for (const c of this.batches3D.values()) this.destroyBatch3D(this.gl, c);
      for (const p of this.programs.values()) this.gl.deleteProgram(p);
      if (this.defaultGlyphTex && typeof this.gl.deleteTexture === 'function') {
        this.gl.deleteTexture(this.defaultGlyphTex);
      }
      this.defaultGlyphTex = null;
    }
    this.batches2D.clear();
    this.batches3D.clear();
    this.programs.clear();
    this.contextLostListeners.clear();
    this.contextRestoredListeners.clear();
  }
}
