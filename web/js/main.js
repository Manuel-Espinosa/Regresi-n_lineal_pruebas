import { parseNumericCsv, synthetic } from "./datos.js";
import { initWebGPU } from "./webgpu.js";
import { IMPLEMENTATIONS, measure, convergence } from "./benchmark.js";

const $ = id => document.getElementById(id);
const status = text => { $("status").textContent = text; };
const mean = values => values.reduce((a, b) => a + b, 0) / values.length;
const std = values => Math.sqrt(mean(values.map(v => (v - mean(values)) ** 2)));
let lastResult = null, busy = false, context = null;

async function getContext() {
  if (context) return context;
  context = await initWebGPU();
  context.device.lost.then(() => { context = null; });
  return context;
}

function settings() {
  const options = {
    epochs: Number($("epochs").value), learningRate: Number($("lr").value),
    reps: Number($("reps").value), workgroupSize: Number($("wg").value),
  };
  if (!(Number.isInteger(options.epochs) && options.epochs > 0 && options.learningRate > 0
        && Number.isInteger(options.reps) && options.reps > 0)) {
    throw new Error("Épocas, learning rate y repeticiones deben ser positivos.");
  }
  const implementations = Object.keys(IMPLEMENTATIONS).filter(name => $(name).checked);
  if (!implementations.length) throw new Error("Selecciona al menos una implementación.");
  return { options, implementations };
}

async function readCsv(id) {
  const file = $(id).files?.[0];
  if (!file) throw new Error("Selecciona los CSV de entrenamiento y de prueba.");
  return parseNumericCsv(await file.text());
}

async function csvCases() {
  const train = await readCsv("trainFile"), test = await readCsv("testFile");
  if (train.d !== test.d) throw new Error("Entrenamiento y prueba deben tener igual número de columnas.");
  const name = $("trainFile").files[0].name.replace(/(_train)?\.csv$/i, "");
  return [{ dataset: name, n: train.n, d: train.d, load: () => [train, test] }];
}

function syntheticCases() {
  const list = id => {
    const values = $(id).value.split(",").map(v => Number(v.trim()));
    if (!values.every(v => Number.isInteger(v) && v > 0)) throw new Error("N y D: enteros positivos separados por comas.");
    return values;
  };
  const ns = list("ns"), ds = list("ds");
  return ns.flatMap(n => ds.map(d => ({
    dataset: "sintetico", n, d,
    load: () => [synthetic(n, d), synthetic(Math.min(n, 10000), d, 42, n)],
  })));
}

function summary(results) {
  return results.map(r => r.error
    ? `${r.implementation.padEnd(12)} ${r.dataset} N=${r.n} D=${r.d}  ERROR: ${r.error}`
    : `${r.implementation.padEnd(12)} ${r.dataset} N=${r.n} D=${r.d}  `
      + `${mean(r.runs.map(x => x.msPerEpoch)).toFixed(3)} ± ${std(r.runs.map(x => x.msPerEpoch)).toFixed(3)} ms/época  `
      + `MSE ${mean(r.runs.map(x => x.mse)).toFixed(6)}  R² ${mean(r.runs.map(x => x.r2)).toFixed(6)}`
  ).join("\n");
}

async function run(getCases) {
  if (busy) return;
  busy = true;
  document.querySelectorAll("button").forEach(b => { b.disabled = true; });
  try {
    lastResult = null;
    $("results").textContent = "Aún no hay resultados.";
    const { options, implementations } = settings();
    const cases = await getCases();
    status("Solicitando la GPU…");
    // TF.js WebGL puede correr aunque no haya WebGPU.
    const ctx = implementations.includes("webgpu-wgsl") ? await getContext() : await getContext().catch(() => null);
    lastResult = {
      source: "navegador", date: new Date().toISOString(),
      environment: { userAgent: navigator.userAgent, adapterInfo: ctx?.info ?? null, cpuThreads: navigator.hardwareConcurrency },
      ...options, results: [], convergence: [],
    };
    for (const item of cases) {
      status(`Preparando datos N=${item.n} D=${item.d}…`);
      await new Promise(resolve => setTimeout(resolve, 20));
      const [train, test] = item.load();
      for (const implementation of implementations) {
        const id = { implementation, dataset: item.dataset, n: item.n, d: item.d };
        status(`${implementation}: ${item.dataset} N=${item.n} D=${item.d}…`);
        try {
          lastResult.results.push({ ...id, ...(await measure(implementation, ctx, train, test, options)) });
          // Una curva por implementación y dataset (en sintéticos, solo el primer caso).
          if (!lastResult.convergence.some(c => c.implementation === implementation && c.dataset === item.dataset)) {
            lastResult.convergence.push({ ...id, curve: await convergence(implementation, ctx, train, test, options) });
          }
        } catch (error) {
          lastResult.results.push({ ...id, error: error.message });
        }
        $("results").textContent = summary(lastResult.results);
      }
    }
    const failed = lastResult.results.filter(r => r.error).length;
    status(failed
      ? `Terminado con ${failed} caso(s) con error (ver resultados). Descarga el JSON.`
      : "Experimento finalizado. Descarga el JSON.");
  } catch (error) {
    status(`Error: ${error.message}`);
  } finally {
    busy = false;
    document.querySelectorAll("button").forEach(b => { b.disabled = false; });
    $("download").disabled = !lastResult;
  }
}

$("run").addEventListener("click", () => run(csvCases));
$("sweep").addEventListener("click", () => run(syntheticCases));
$("download").addEventListener("click", () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(lastResult, null, 2)], { type: "application/json" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: `resultados_navegador_${Date.now()}.json` });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

if (!navigator.gpu) status("Aviso: este navegador no expone WebGPU. Usa Chrome o Edge actualizados desde http://localhost.");
