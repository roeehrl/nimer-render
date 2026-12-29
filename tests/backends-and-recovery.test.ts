import { describe, expect, it } from 'vitest';
import * as THREE from 'three';
import {
  buildGlbFromBatch3D,
  type DisplayList,
  ThreeStage2Backend,
  ViewerEngine,
  WebGL2Backend,
  WebGPUBackend,
} from '../src/index.js';

function createMockWebGPUEnvironment() {
  const calls = {
    shaders: [] as string[],
    pipelines: [] as string[],
    buffersCreated: [] as string[],
    buffersDestroyed: [] as string[],
    bindGroupsCreated: 0,
    bindGroupsBound: 0,
    draws: 0,
    indexedDraws: 0,
    renderPasses: [] as string[],
    submits: 0,
  };

  let uncapturedHandler: ((ev: Event) => void) | null = null;
  let resolveLost!: (info: { reason: string; message: string }) => void;
  const lostPromise = new Promise<{ reason: string; message: string }>((res) => {
    resolveLost = res;
  });

  const makeTexture = (label = 'swapchain') => ({
    label,
    createView: () => ({ label: `${label}:view` }),
    destroy: () => {},
  });

  const device = {
    lost: lostPromise,
    addEventListener: (type: string, fn: (ev: Event) => void) => {
      if (type === 'uncapturederror') uncapturedHandler = fn;
    },
    createShaderModule: (desc: { label?: string; code: string }) => {
      calls.shaders.push(desc.label ?? 'unnamed');
      return { label: desc.label };
    },
    createRenderPipeline: (desc: { label?: string }) => {
      calls.pipelines.push(desc.label ?? 'unnamed');
      return { label: desc.label, getBindGroupLayout: () => ({ label: `${desc.label}:bgl0` }) };
    },
    createBindGroup: () => {
      calls.bindGroupsCreated++;
      return { id: calls.bindGroupsCreated };
    },
    createSampler: () => ({ label: 'sampler' }),
    createBuffer: (desc: { label?: string; size: number }) => {
      const lbl = desc.label ?? 'buf';
      calls.buffersCreated.push(lbl);
      return {
        label: lbl,
        size: desc.size,
        destroy: () => {
          calls.buffersDestroyed.push(lbl);
        },
      };
    },
    createTexture: (desc: { label?: string }) => makeTexture(desc.label),
    queue: {
      writeBuffer: () => {},
      writeTexture: () => {},
      submit: () => {
        calls.submits++;
      },
    },
    createCommandEncoder: () => ({
      beginRenderPass: (desc: { label?: string }) => {
        calls.renderPasses.push(desc.label ?? 'pass');
        return {
          setPipeline: () => {},
          setBindGroup: () => {
            calls.bindGroupsBound++;
          },
          setVertexBuffer: () => {},
          setIndexBuffer: () => {},
          setScissorRect: () => {},
          setStencilReference: () => {},
          draw: () => {
            calls.draws++;
          },
          drawIndexed: () => {
            calls.indexedDraws++;
          },
          end: () => {},
        };
      },
      finish: () => ({}),
    }),
  } as unknown as GPUDevice;

  const context = {
    configure: () => {},
    getCurrentTexture: () => makeTexture('canvas_tex'),
  } as unknown as GPUCanvasContext;

  return {
    device,
    context,
    calls,
    triggerUncapturedError(message = 'GPU device hung') {
      uncapturedHandler?.({ error: { message } } as unknown as Event);
    },
    triggerDeviceLost(message = 'GPU reset') {
      resolveLost({ reason: 'unknown', message });
    },
  };
}

function createMockWebGL2Context() {
  const calls = {
    compiledShaders: 0,
    linkedPrograms: 0,
    vaosCreated: 0,
    buffersCreated: 0,
    buffersDeleted: 0,
    drawArrays: 0,
    drawArraysInstanced: 0,
    drawElements: 0,
    stencilOps: 0,
    scissors: 0,
  };

  let idCounter = 1;
  const gl = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    ARRAY_BUFFER: 0x8892,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4,
    STREAM_DRAW: 0x88e0,
    FLOAT: 0x1406,
    UNSIGNED_INT: 0x1405,
    TRIANGLES: 0x0004,
    LINES: 0x0001,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    STENCIL_BUFFER_BIT: 0x0400,
    BLEND: 0x0be2,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    DEPTH_TEST: 0x0b71,
    STENCIL_TEST: 0x0b90,
    SCISSOR_TEST: 0x0c11,
    POLYGON_OFFSET_FILL: 0x8037,
    LEQUAL: 0x0203,
    ALWAYS: 0x0207,
    NOTEQUAL: 0x0205,
    KEEP: 0x1e00,
    ZERO: 0,
    FRONT: 0x0404,
    BACK: 0x0405,
    INCR_WRAP: 0x8507,
    DECR_WRAP: 0x8508,

    createShader: () => ({ id: idCounter++ }),
    shaderSource: () => {},
    compileShader: () => {
      calls.compiledShaders++;
    },
    getShaderParameter: () => true,
    getShaderInfoLog: () => '',
    deleteShader: () => {},

    createProgram: () => ({ id: idCounter++ }),
    attachShader: () => {},
    linkProgram: () => {
      calls.linkedPrograms++;
    },
    getProgramParameter: () => true,
    getProgramInfoLog: () => '',
    useProgram: () => {},
    deleteProgram: () => {},
    getUniformLocation: (_p: unknown, name: string) => ({ name }),
    uniformMatrix4fv: () => {},
    uniform1f: () => {},
    uniform1i: () => {},
    uniform2f: () => {},
    uniform4f: () => {},

    createVertexArray: () => {
      calls.vaosCreated++;
      return { id: idCounter++ };
    },
    bindVertexArray: () => {},
    deleteVertexArray: () => {},

    createBuffer: () => {
      calls.buffersCreated++;
      return { id: idCounter++ };
    },
    bindBuffer: () => {},
    bufferData: () => {},
    deleteBuffer: () => {
      calls.buffersDeleted++;
    },

    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    vertexAttribIPointer: () => {},
    vertexAttribDivisor: () => {},

    viewport: () => {},
    clearColor: () => {},
    clearStencil: () => {},
    clear: () => {},
    enable: () => {},
    disable: () => {},
    blendFunc: () => {},
    depthFunc: () => {},
    depthMask: () => {},
    polygonOffset: () => {},
    stencilFunc: () => {},
    stencilOp: () => {
      calls.stencilOps++;
    },
    stencilOpSeparate: () => {
      calls.stencilOps++;
    },
    scissor: () => {
      calls.scissors++;
    },

    drawArrays: () => {
      calls.drawArrays++;
    },
    drawArraysInstanced: () => {
      calls.drawArraysInstanced++;
    },
    drawElements: () => {
      calls.drawElements++;
    },
  } as unknown as WebGL2RenderingContext;

  return { gl, calls };
}

function createSampleArchitecturalDisplayList(): DisplayList {
  // Simple Z-up architectural room box (wall W1 on storey F0) + 2D plan lines/arcs
  const positions = new Float32Array([
    0, 0, 0,
    4, 0, 0,
    4, 0, 3,
    0, 0, 3,
  ]);
  const normals = new Float32Array([
    0, -1, 0,
    0, -1, 0,
    0, -1, 0,
    0, -1, 0,
  ]);
  const uvs = new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]);
  const indices = new Uint32Array([0, 1, 2, 0, 2, 3]);
  const picks = new Uint32Array([101, 101, 101, 101]);

  return {
    version_hash: 'v1',
    bounds: { min: [0, 0, 0], max: [4, 4, 3] },
    batches_2d: [
      {
        batch_id: '2d:walls',
        layer_id: 'A-WALL',
        style: 'continuous',
        lines_xy: new Float32Array([0, 0, 4, 0, 4, 0, 4, 4]),
        line_colors: new Float32Array([0.1, 0.1, 0.1, 1, 0.1, 0.1, 0.1, 1]),
        line_widths: new Float32Array([2, 2]),
        dash_params: new Float32Array(8),
        arcs: [
          {
            center: [1.0, 0.0],
            radius_x: 0.8,
            radius_y: 0.8,
            rotation_rad: 0,
            start_angle_rad: 0,
            end_angle_rad: Math.PI * 0.5,
            stroke_width: 1.5,
            world_space_width: false,
            color_rgba: [0, 0.4, 0.8, 1],
            pick_id: 102,
          },
        ],
        triangles_xy: new Float32Array([0, 0, 4, 0, 4, 4]),
        triangle_colors: new Float32Array([0.9, 0.9, 0.9, 1]),
        glyphs: [],
        pick_ids: new Uint32Array([101, 101, 101]),
      },
    ],
    batches_3d: [
      {
        batch_id: '3d:f0:concrete',
        storey_id: 'F0',
        material_id: 'concrete_structural',
        material_color: [0.8, 0.82, 0.84, 1],
        cut_hatch: 'concrete',
        positions_f32: positions,
        normals_f32: normals,
        uvs_f32: uvs,
        indices_u32: indices,
        edge_indices_u32: new Uint32Array([0, 1, 1, 2, 2, 3, 3, 0]),
        pick_ids_u32: picks,
      },
    ],
    elements: [
      {
        pick_id: 101,
        entity_id: 'wall-w1',
        label: 'W1',
        kind: 'wall',
        storey_id: 'F0',
        bbox: { min: [0, -0.1, 0], max: [4, 0.1, 3] },
        source: 'drawing',
        locked: false,
      },
      {
        pick_id: 102,
        entity_id: 'door-d1',
        label: 'D1',
        kind: 'door',
        storey_id: 'F0',
        bbox: { min: [1, 0, 0], max: [1.8, 0.8, 2.1] },
        source: 'drawing',
        locked: false,
      },
    ],
  };
}

describe('Unified ViewerEngine, Equal WebGPU/WebGL2 Backends, Context Recovery & Three.js Bridge', () => {
  it('compiles WGSL pipelines on WebGPU, records 3D + section + shadow passes, and idles at 0% work', async () => {
    const gpuEnv = createMockWebGPUEnvironment();
    let queuedFrameCb: ((ts: number) => void) | null = null;

    const viewer = new ViewerEngine({
      preferredBackend: 'auto',
      createWebGPUBackend: () =>
        new WebGPUBackend({ device: gpuEnv.device, context: gpuEnv.context }),
      schedulerHooks: {
        requestFrame: (cb) => {
          queuedFrameCb = cb;
          return 1;
        },
        cancelFrame: () => {
          queuedFrameCb = null;
        },
      },
    });

    const notice = await viewer.init();
    expect(notice.mode).toBe('webgpu');
    expect(gpuEnv.calls.pipelines.length).toBe(8);

    const dl = createSampleArchitecturalDisplayList();
    viewer.setDisplayList(dl, false);
    viewer.setSectionPlanes([
      { id: 'sec-z', normal: [0, 0, -1], constant: 1.5, enabled: true, showCapFill: true },
    ]);

    // Multiple mutations coalesce into a single pending frame!
    expect(viewer.scheduler.frameCount).toBe(0);
    expect(queuedFrameCb).not.toBeNull();

    const stats = viewer.renderNow(1000);
    expect(stats?.backendKind).toBe('webgpu');
    expect(stats?.shadowPassExecuted).toBe(true);
    expect(stats?.triangles3D).toBe(2);
    expect(stats?.sectionCapDraws).toBe(1);
    expect(gpuEnv.calls.bindGroupsCreated).toBeGreaterThanOrEqual(3);
    expect(gpuEnv.calls.bindGroupsBound).toBeGreaterThanOrEqual(3);
    expect(viewer.scheduler.frameCount).toBe(1);

    // Strictly idle after flush: 0% CPU/GPU work when nothing changes!
    expect(viewer.scheduler.isIdle).toBe(true);
    expect(viewer.renderNow(1016, false)).toBe(stats);
    expect(viewer.scheduler.frameCount).toBe(1);

    viewer.dispose();
  });

  it('incrementally patches DisplayList without destroying untouched GPU batch buffers', async () => {
    const gpuEnv = createMockWebGPUEnvironment();
    const viewer = new ViewerEngine({
      createWebGPUBackend: () =>
        new WebGPUBackend({ device: gpuEnv.device, context: gpuEnv.context }),
    });
    await viewer.init();

    const dl = createSampleArchitecturalDisplayList();
    viewer.setDisplayList(dl);
    const destroyedBefore = gpuEnv.calls.buffersDestroyed.length;

    // Add a new 3D batch on F1 without touching '3d:f0:concrete' or '2d:walls'
    viewer.applyDisplayListPatch({
      base_version_hash: 'v1',
      next_version_hash: 'v2',
      upsert_batches_3d: [
        {
          ...dl.batches_3d[0]!,
          batch_id: '3d:f1:concrete',
          storey_id: 'F1',
        },
      ],
    });

    // Untouched F0 and 2D buffers were NOT destroyed!
    expect(gpuEnv.calls.buffersDestroyed.length).toBe(destroyedBefore);
    expect(viewer.getDisplayList().batches_3d.length).toBe(2);
    viewer.dispose();
  });

  it('keeps HTML/Offscreen canvas backing-store pixels synced with CSS size and DPR on resize', async () => {
    const glCanvas = { width: 300, height: 150 } as HTMLCanvasElement;
    const glCtx = createMockWebGL2Context();
    const glBackend = new WebGL2Backend({ canvas: glCanvas, gl: glCtx.gl });
    glBackend.init();
    glBackend.resize(800, 600, 2);
    expect(glCanvas.width).toBe(1600);
    expect(glCanvas.height).toBe(1200);
    glBackend.dispose();

    const gpuCanvas = { width: 300, height: 150 } as HTMLCanvasElement;
    const gpuEnv = createMockWebGPUEnvironment();
    const gpuBackend = new WebGPUBackend({
      canvas: gpuCanvas,
      device: gpuEnv.device,
      context: gpuEnv.context,
    });
    await gpuBackend.init();
    gpuBackend.resize(800, 600, 2);
    expect(gpuCanvas.width).toBe(1600);
    expect(gpuCanvas.height).toBe(1200);
    gpuBackend.dispose();
  });

  it('recovers seamlessly from WebGPU uncapturederror onto WebGL2 at exact same camera, selection, and section cut', async () => {
    const gpuEnv = createMockWebGPUEnvironment();
    const glEnv = createMockWebGL2Context();

    const viewer = new ViewerEngine({
      preferredBackend: 'auto',
      createWebGPUBackend: () =>
        new WebGPUBackend({ device: gpuEnv.device, context: gpuEnv.context }),
      createWebGL2Backend: () => new WebGL2Backend({ gl: glEnv.gl }),
    });

    await viewer.init();
    expect(viewer.getBackendKind()).toBe('webgpu');

    viewer.setDisplayList(createSampleArchitecturalDisplayList());
    viewer.camera.setState({
      mode: '3d',
      projection: 'perspective',
      position: [12.5, -9.25, 6.75],
      target: [2.0, 0.0, 1.5],
      fovYDeg: 52,
    });
    viewer.setSelection(['wall-w1']);
    viewer.setStyle('sketchy');
    viewer.setSectionPlanes([
      { id: 'cut1', normal: [-1, 0, 0], constant: 2.5, enabled: true, showCapFill: true },
    ]);
    viewer.renderNow(100);

    let recoveredNoticeMode = '';
    const recoveryDone = new Promise<void>((resolve) => {
      viewer.onContextRecovered((n) => {
        recoveredNoticeMode = n.mode;
        resolve();
      });
    });

    // Simulate fatal WebGPU uncapturederror mid-session
    gpuEnv.triggerUncapturedError('Simulated GPU driver reset');
    await recoveryDone;

    expect(recoveredNoticeMode).toBe('webgl2');
    expect(viewer.getBackendKind()).toBe('webgl2');
    expect(viewer.getRecoveryCount()).toBe(1);

    // Zero lost work: camera, selection, style, and section plane are preserved identically!
    const camAfter = viewer.camera.getState();
    expect(camAfter.position).toEqual([12.5, -9.25, 6.75]);
    expect(camAfter.target).toEqual([2.0, 0.0, 1.5]);
    expect(camAfter.fovYDeg).toBe(52);
    expect(viewer.getSelection()).toEqual(['wall-w1']);
    expect(viewer.getStylePreset().baseStyle).toBe('sketchy');
    expect(viewer.getEffectiveSectionPlanes()).toHaveLength(1);

    // And WebGL2 rendered the recovered frame with GLSL programs, VAOs, and stencil section caps!
    expect(glEnv.calls.linkedPrograms).toBe(7);
    expect(glEnv.calls.drawElements).toBeGreaterThanOrEqual(1);
    expect(glEnv.calls.stencilOps).toBeGreaterThanOrEqual(1);

    // Switch to 2D mode on recovered WebGL2 and verify 2D instanced lines & analytical arcs execute
    viewer.camera.setState({ mode: '2d', target: [2, 2, 0], orthoHeight: 10 });
    const stats2d = viewer.renderNow(200, true);
    expect(stats2d?.segments2D).toBe(2);
    expect(stats2d?.arcs2D).toBe(1);
    expect(glEnv.calls.drawArraysInstanced).toBeGreaterThanOrEqual(2);

    viewer.dispose();
  });

  it('cross-tests ThreeStage2Backend (.glb storey + BVH raycast) interchangeably with WebGPU & WebGL2', async () => {
    const sample = createSampleArchitecturalDisplayList();
    const glbBuffer = buildGlbFromBatch3D(sample.batches_3d[0]!, { convertZUpToYUp: true });

    const stage2Backend = new ThreeStage2Backend({ three: THREE });
    const stage2Viewer = new ViewerEngine({
      preferredBackend: 'custom',
      customBackend: stage2Backend,
      initialCamera: {
        mode: '3d',
        projection: 'perspective',
        position: [2, -6, 1.5],
        target: [2, 0, 1.5],
        up: [0, 0, 1],
      },
    });
    await stage2Viewer.init();
    stage2Viewer.resize(800, 600);

    const loadedList = stage2Backend.loadStoreyGlb('F0', glbBuffer, sample.elements, {
      convertYUpToZUp: true,
    });
    stage2Viewer.setDisplayList(loadedList);
    const s2Stats = stage2Viewer.renderNow(100, true);
    expect(s2Stats?.backendKind).toBe('three-stage2');
    expect(s2Stats?.triangles3D).toBe(2);

    // Compare center-screen 3D raycast pick between Three.js backend and WebGPU backend!
    const gpuEnv = createMockWebGPUEnvironment();
    const stage4Viewer = new ViewerEngine({
      createWebGPUBackend: () =>
        new WebGPUBackend({ device: gpuEnv.device, context: gpuEnv.context }),
      initialCamera: stage2Viewer.camera.getState(),
    });
    await stage4Viewer.init();
    stage4Viewer.resize(800, 600);
    stage4Viewer.setDisplayList(sample);

    const hitStage2 = stage2Viewer.pickAtScreen(400, 300);
    const hitStage4 = stage4Viewer.pickAtScreen(400, 300);

    expect(hitStage2?.entityId).toBe('wall-w1');
    expect(hitStage4?.entityId).toBe('wall-w1');
    expect(hitStage2?.worldPoint[0]).toBeCloseTo(hitStage4!.worldPoint[0], 3);
    expect(hitStage2?.worldPoint[1]).toBeCloseTo(hitStage4!.worldPoint[1], 3);
    expect(hitStage2?.worldPoint[2]).toBeCloseTo(hitStage4!.worldPoint[2], 3);

    // Section plane clipping clips away Z > 1.0, so picking at Z = 1.5 misses on BOTH backends identically!
    const clipPlane = [
      { id: 'clip-low', normal: [0, 0, -1] as [number, number, number], constant: 1.0, enabled: true, showCapFill: true },
    ];
    stage2Viewer.setSectionPlanes(clipPlane);
    stage4Viewer.setSectionPlanes(clipPlane);

    expect(stage2Viewer.pickAtScreen(400, 300)).toBeNull();
    expect(stage4Viewer.pickAtScreen(400, 300)).toBeNull();

    stage2Viewer.dispose();
    stage4Viewer.dispose();
  });
});
