// Baseline TensorFlow.js: mismo descenso de gradiente, con backend webgpu o webgl.
const BASE = "https://cdn.jsdelivr.net/npm/@tensorflow";
const SCRIPTS = [`${BASE}/tfjs@4.22.0/dist/tf.min.js`, `${BASE}/tfjs-backend-webgpu@4.22.0/dist/tf-backend-webgpu.min.js`];
let loading = null;

function addScript(src) {
  return new Promise((resolve, reject) => {
    const script = Object.assign(document.createElement("script"), { src, onload: resolve });
    script.onerror = () => reject(new Error(`No se pudo descargar ${src} (se necesita internet).`));
    document.head.append(script);
  });
}

export async function loadTfjs(backend) {
  loading ??= (async () => { for (const src of SCRIPTS) await addScript(src); })().catch(e => { loading = null; throw e; });
  await loading;
  const tf = globalThis.tf;
  if (!(await tf.setBackend(backend))) throw new Error(`TensorFlow.js no pudo iniciar el backend ${backend}.`);
  await tf.ready();
  return tf;
}

export async function createTfjsTrainer(backend, { x, y, n, d }, { learningRate }) {
  const tf = await loadTfjs(backend);
  let start = performance.now();
  const X = tf.tensor2d(x, [n, d]), Y = tf.tensor2d(y, [n, 1]);
  const w = tf.variable(tf.zeros([d, 1])), b = tf.variable(tf.scalar(0));
  const destroy = () => tf.dispose([X, Y, w, b]);
  // TF.js sube los datos al usarlos: una suma mínima fuerza la transferencia.
  for (const tensor of [X, Y]) {
    const probe = tf.tidy(() => tensor.sum());
    await probe.data();
    probe.dispose();
  }
  const uploadMs = performance.now() - start;
  return {
    compileMs: null,
    uploadMs,
    async train(epochs) {
      const begin = performance.now();
      for (let e = 0; e < epochs; e++) {
        tf.tidy(() => {
          const r = X.matMul(w).add(b).sub(Y);
          // X^T r se calcula como (r^T X)^T para no transponer X en cada época.
          const gradW = r.transpose().matMul(X).transpose().div(n);
          w.assign(w.sub(gradW.mul(learningRate)));
          b.assign(b.sub(r.mean().mul(learningRate)));
        });
        if ((e + 1) % 25 === 0) await b.data();
      }
      await Promise.all([w.data(), b.data()]);
      return performance.now() - begin;
    },
    async read() {
      const begin = performance.now();
      const [weights, bias] = await Promise.all([w.data(), b.data()]);
      return { weights: Array.from(weights), bias: bias[0], downloadMs: performance.now() - begin };
    },
    destroy,
  };
}
