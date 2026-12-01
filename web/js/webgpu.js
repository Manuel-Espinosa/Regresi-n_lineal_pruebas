// Entrenador WebGPU. Su equivalente en Python es regresion/entrenador.py.
const SHADER_NAMES = ["residual", "gradient", "update"];
// Trabajo máximo (filas x parámetros) por envío, para no disparar el watchdog de la GPU.
const WORK_PER_SUBMIT = 2e8;
const sources = new Map();

async function loadShader(name) {
  if (!sources.has(name)) {
    const response = await fetch(new URL(`../../shaders/${name}.wgsl`, import.meta.url));
    if (!response.ok) throw new Error(`No se pudo cargar el shader ${name} (HTTP ${response.status}).`);
    sources.set(name, await response.text());
  }
  return sources.get(name);
}

export async function initWebGPU() {
  if (!globalThis.navigator?.gpu) {
    throw new Error("Este navegador no expone WebGPU (navigator.gpu). Usa Chrome o Edge actualizados, desde localhost o HTTPS.");
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("WebGPU no encontró ninguna GPU. Revisa que la aceleración por hardware esté activada (chrome://gpu).");
  // GPUAdapterInfo no se serializa solo con JSON.stringify: se copian sus campos.
  const { vendor = "", architecture = "", device: gpuName = "", description = "", isFallbackAdapter } = adapter.info || {};
  if (isFallbackAdapter || adapter.isFallbackAdapter) {
    throw new Error("El navegador solo ofrece un adaptador fallback (CPU). Activa la aceleración por GPU.");
  }
  const device = await requestDevice(adapter);
  return { adapter, device, info: { vendor, architecture, device: gpuName, description } };
}

// Sin requiredLimits el dispositivo se queda en 128 MiB por buffer aunque la GPU admita más.
export function requestDevice(adapter) {
  return adapter.requestDevice({ requiredLimits: {
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
  } });
}

async function scoped(device, work) {
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  let result, failure;
  try { result = await work(); } catch (e) { failure = e; }
  const validation = await device.popErrorScope();
  const memory = await device.popErrorScope();
  const gpuError = memory || validation;
  if (gpuError) throw new Error(`Error de GPU: ${gpuError.message}`);
  if (failure) throw failure;
  return result;
}

/** data = {x: Float32Array (n*d, por filas), y: Float32Array (n), n, d} */
export async function createTrainer(device, data, { learningRate, workgroupSize = 256 }) {
  const { x, y, n, d } = data;
  const wg = workgroupSize;
  const limits = device.limits;
  if (!Number.isInteger(Math.log2(wg)) || wg < 2 || wg > limits.maxComputeInvocationsPerWorkgroup) {
    throw new Error(`Tamaño de workgroup no válido: ${wg}.`);
  }
  const chunks = Math.ceil(n / wg);
  const largest = Math.max(x.byteLength, (d + 1) * chunks * 4);
  const allowed = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  if (largest > allowed) {
    throw new Error(`Los datos necesitan un buffer de ${largest} bytes y esta GPU admite ${allowed}.`);
  }
  if (chunks > limits.maxComputeWorkgroupsPerDimension) {
    throw new Error("Demasiadas filas para este tamaño de workgroup.");
  }

  const buffers = [];
  const createBuffer = (size, usage) => {
    const buffer = device.createBuffer({ size, usage });
    buffers.push(buffer);
    return buffer;
  };
  const destroy = () => buffers.forEach(b => b.destroy());

  try {
    return await scoped(device, async () => {
      const codes = await Promise.all(SHADER_NAMES.map(loadShader));
      let start = performance.now();
      const pipelines = await Promise.all(codes.map(code => device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: device.createShaderModule({ code: code.replaceAll("__WG__", String(wg)) }), entryPoint: "main" },
      })));
      const compileMs = performance.now() - start;

      start = performance.now();
      const { STORAGE, COPY_DST, COPY_SRC, UNIFORM, MAP_READ } = GPUBufferUsage;
      const xBuf = createBuffer(x.byteLength, STORAGE | COPY_DST);
      const yBuf = createBuffer(y.byteLength, STORAGE | COPY_DST);
      const wBuf = createBuffer(d * 4, STORAGE | COPY_SRC);
      const bBuf = createBuffer(4, STORAGE | COPY_SRC);
      const rBuf = createBuffer(n * 4, STORAGE);
      const partialBuf = createBuffer((d + 1) * chunks * 4, STORAGE);
      const paramBuf = createBuffer(16, UNIFORM | COPY_DST);
      const params = new ArrayBuffer(16);
      new Uint32Array(params, 0, 3).set([n, d, chunks]);
      new Float32Array(params, 12, 1)[0] = learningRate;
      device.queue.writeBuffer(xBuf, 0, x);
      device.queue.writeBuffer(yBuf, 0, y);
      device.queue.writeBuffer(paramBuf, 0, params);
      device.queue.submit([]);
      await device.queue.onSubmittedWorkDone();
      const uploadMs = performance.now() - start;

      const bindings = [
        [xBuf, yBuf, wBuf, bBuf, rBuf, paramBuf],
        [xBuf, rBuf, partialBuf, paramBuf],
        [wBuf, bBuf, partialBuf, paramBuf],
      ];
      const sizes = [[chunks, 1], [chunks, Math.ceil((d + 1) / 4)], [Math.ceil((d + 1) / 64), 1]];
      const stages = pipelines.map((pipeline, i) => ({
        pipeline,
        size: sizes[i],
        group: device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: bindings[i].map((buffer, binding) => ({ binding, resource: { buffer } })),
        }),
      }));
      const readW = createBuffer(d * 4, COPY_DST | MAP_READ);
      const readB = createBuffer(4, COPY_DST | MAP_READ);
      const perSubmit = Math.max(1, Math.floor(WORK_PER_SUBMIT / (n * (d + 1))));

      return {
        compileMs,
        uploadMs,
        /** Ejecuta las épocas y devuelve los ms hasta que la GPU termina. */
        train: epochs => scoped(device, async () => {
          const begin = performance.now();
          for (let done = 0; done < epochs; done += perSubmit) {
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            for (let e = done; e < Math.min(epochs, done + perSubmit); e++) {
              for (const stage of stages) {
                pass.setPipeline(stage.pipeline);
                pass.setBindGroup(0, stage.group);
                pass.dispatchWorkgroups(...stage.size);
              }
            }
            pass.end();
            device.queue.submit([encoder.finish()]);
          }
          await device.queue.onSubmittedWorkDone();
          return performance.now() - begin;
        }),
        read: () => scoped(device, async () => {
          const begin = performance.now();
          const encoder = device.createCommandEncoder();
          encoder.copyBufferToBuffer(wBuf, 0, readW, 0, d * 4);
          encoder.copyBufferToBuffer(bBuf, 0, readB, 0, 4);
          device.queue.submit([encoder.finish()]);
          await Promise.all([readW.mapAsync(GPUMapMode.READ), readB.mapAsync(GPUMapMode.READ)]);
          const weights = Array.from(new Float32Array(readW.getMappedRange()));
          const bias = new Float32Array(readB.getMappedRange())[0];
          readW.unmap();
          readB.unmap();
          return { weights, bias, downloadMs: performance.now() - begin };
        }),
        destroy,
      };
    });
  } catch (error) {
    destroy();
    throw error;
  }
}
