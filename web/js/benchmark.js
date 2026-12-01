// Protocolo común: una corrida de calentamiento y `reps` corridas medidas.
import { createTrainer } from "./webgpu.js";
import { createTfjsTrainer } from "./tfjs.js";
import { metrics } from "./datos.js";

export const IMPLEMENTATIONS = {
  "webgpu-wgsl": (ctx, data, options) => createTrainer(ctx.device, data, options),
  "tfjs-webgpu": (ctx, data, options) => createTfjsTrainer("webgpu", data, options),
  "tfjs-webgl": (ctx, data, options) => createTfjsTrainer("webgl", data, options),
};

async function runOnce(factory, ctx, data, options) {
  const start = performance.now();
  const trainer = await factory(ctx, data, options);
  try {
    const trainMs = await trainer.train(options.epochs);
    const model = await trainer.read();
    return {
      compileMs: trainer.compileMs, uploadMs: trainer.uploadMs, trainMs,
      msPerEpoch: trainMs / options.epochs, downloadMs: model.downloadMs,
      totalMs: performance.now() - start, weights: model.weights, bias: model.bias,
    };
  } finally {
    trainer.destroy();
  }
}

export async function measure(name, ctx, train, test, options) {
  const factory = IMPLEMENTATIONS[name];
  const warmup = await runOnce(factory, ctx, train, options);
  const runs = [];
  for (let i = 0; i < options.reps; i++) {
    const { weights, bias, ...times } = await runOnce(factory, ctx, train, options);
    runs.push({ run: i + 1, ...times, ...metrics(test, { weights, bias }), weights, bias });
  }
  return { warmupMs: warmup.totalMs, coldCompileMs: warmup.compileMs, runs };
}

/** MSE de prueba cada cierto número de épocas (corrida aparte, sin medir tiempo). */
export async function convergence(name, ctx, train, test, options, points = 20) {
  const trainer = await IMPLEMENTATIONS[name](ctx, train, options);
  const curve = [];
  try {
    const step = Math.max(1, Math.ceil(options.epochs / points));
    for (let done = 0; done < options.epochs;) {
      const epochs = Math.min(step, options.epochs - done);
      await trainer.train(epochs);
      done += epochs;
      curve.push({ epoch: done, mse: metrics(test, await trainer.read()).mse });
    }
  } finally {
    trainer.destroy();
  }
  return curve;
}
