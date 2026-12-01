export function parseNumericCsv(text) {
  const lines = text.trim().split(/\\r?\\n/);
  if (lines.length < 2) throw new Error("El CSV está vacío o no contiene filas.");
  const rows = lines.map((line, i) => line.split(",").map(Number));
  const width = rows[0].length;
  if (!width || rows.some(r => r.length !== width || r.some(v => !Number.isFinite(v)))) {
    throw new Error("CSV inválido: se esperaban únicamente valores numéricos finitos y el mismo número de columnas.");
  }
  return rows;
}
