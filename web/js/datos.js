// Datos como matrices planas fp32. El generador sintético es idéntico al de regresion/datos.py.
export function parseNumericCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  if (!lines[0]) throw new Error("El CSV está vacío.");
  const width = lines[0].split(",").length;
  if (width < 2) throw new Error("El CSV necesita al menos una predictora y la columna y.");
  const n = lines.length, d = width - 1;
  const x = new Float32Array(n * d), y = new Float32Array(n);
  for (let r = 0; r < n; r++) {
    const cells = lines[r].split(",");
    if (cells.length !== width) throw new Error(`CSV inválido: la fila ${r + 1} tiene otro número de columnas.`);
    for (let c = 0; c < width; c++) {
      const value = cells[c].trim() === "" ? NaN : Number(cells[c]);
      if (!Number.isFinite(value)) {
        throw new Error(`CSV inválido en la fila ${r + 1}: solo se admiten números, sin encabezado.`);
      }
      if (c < d) x[r * d + c] = value; else y[r] = value;
    }
  }
  return { x, y, n, d };
}

// Hash entero (murmur3 fmix32) -> uniforme con media 0 y varianza ~1.
function uniform(index) {
  let h = index >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h = (h ^ (h >>> 16)) >>> 0;
  return ((h >>> 8) / 16777216 - 0.5) * 3.4641016151377544;
}

/** y = X·w* + 0.5 + 0.1·ruido. offset desplaza las filas (para el conjunto de prueba). */
export function synthetic(n, d, seed = 42, offset = 0) {
  const x = new Float32Array(n * d), y = new Float32Array(n);
  const truth = new Float64Array(d);
  for (let j = 0; j < d; j++) truth[j] = uniform(seed * 1000003 + j) / Math.sqrt(d);
  for (let r = 0; r < n; r++) {
    const base = seed * 7919 + 4096 + (offset + r) * (d + 1);
    let target = 0.5;
    for (let j = 0; j < d; j++) {
      const value = Math.fround(uniform(base + j));
      x[r * d + j] = value;
      target += value * truth[j];
    }
    y[r] = target + 0.1 * uniform(base + d);
  }
  return { x, y, n, d };
}

export function metrics({ x, y, n, d }, { weights, bias }) {
  let abs = 0, square = 0, sum = 0, sumSquare = 0;
  for (let r = 0; r < n; r++) {
    let p = bias;
    for (let j = 0; j < d; j++) p += x[r * d + j] * weights[j];
    const error = p - y[r];
    abs += Math.abs(error);
    square += error * error;
    sum += y[r];
    sumSquare += y[r] * y[r];
  }
  const mse = square / n, variance = sumSquare / n - (sum / n) ** 2;
  return { mae: abs / n, mse, rmse: Math.sqrt(mse), r2: variance > 0 ? 1 - mse / variance : null };
}
