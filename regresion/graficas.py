"""Tablas, gráficas, speedup y punto de quiebre a partir de los JSON de resultados."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .cli import correr

PROPUESTA = "webgpu-wgsl"


def cargar(rutas):
    filas, curvas = {}, {}
    for ruta in rutas:
        datos = json.loads(ruta.read_text("utf-8"))
        if "source" not in datos:
            print(f"Se omite {ruta}: no es un resultado de benchmark.")
            continue
        for r in datos["results"]:
            if "error" in r:
                continue
            clave = (r["implementation"], r["dataset"], r["n"], r["d"])
            fila = {"implementation": clave[0], "dataset": clave[1], "n": clave[2], "d": clave[3],
                    "epochs": datos["epochs"], "learningRate": datos["learningRate"],
                    "warmupMs": r["warmupMs"], "compileMs": r["coldCompileMs"]}
            for campo in ("msPerEpoch", "uploadMs", "trainMs", "downloadMs", "totalMs", "mse", "r2"):
                valores = [c[campo] for c in r["runs"] if c[campo] is not None]
                fila[campo] = float(np.mean(valores)) if valores else None
            fila["msPerEpochStd"] = float(np.std([c["msPerEpoch"] for c in r["runs"]]))
            filas[clave] = fila  # el último archivo gana si el caso se repite
        for c in datos["convergence"]:
            curvas[(c["implementation"], c["dataset"], c["n"], c["d"])] = (datos["epochs"], c["curve"])
    if not filas:
        raise ValueError("Los archivos no contienen resultados válidos.")
    return list(filas.values()), curvas


def escribir_csv(ruta: Path, filas: list[dict]) -> None:
    if filas:
        with ruta.open("w", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=filas[0])
            escritor.writeheader()
            escritor.writerows(filas)


def speedups(filas):
    """S = T_ref / T_webgpu, por época y con transferencia incluida (carga+entrenamiento+lectura)."""
    por_caso = {(f["implementation"], f["dataset"], f["n"], f["d"]): f for f in filas}
    salida = []
    total = lambda f: f["uploadMs"] + f["trainMs"] + f["downloadMs"]
    for f in filas:
        base = por_caso.get((PROPUESTA, f["dataset"], f["n"], f["d"]))
        # wgpu-python usa los mismos shaders: no es una referencia contra la que comparar.
        if base is None or f is base or f["implementation"] == "wgpu-python":
            continue
        if (base["epochs"], base["learningRate"]) != (f["epochs"], f["learningRate"]):
            print(f"Sin speedup para {f['implementation']} {f['dataset']}: épocas o lr distintos.")
            continue
        salida.append({"reference": f["implementation"], "dataset": f["dataset"], "n": f["n"], "d": f["d"],
                       "speedupPerEpoch": f["msPerEpoch"] / base["msPerEpoch"],
                       "speedupWithTransfer": total(f) / total(base)})
    return sorted(salida, key=lambda s: (s["reference"], s["dataset"], s["d"], s["n"]))


def quiebre(tabla):
    """Menor N sintético desde el cual WebGPU gana (con transferencia) en todos los N mayores."""
    grupos = {}
    for s in tabla:
        if s["dataset"] == "sintetico":
            grupos.setdefault((s["reference"], s["d"]), []).append((s["n"], s["speedupWithTransfer"]))
    salida = []
    for (referencia, d), puntos in sorted(grupos.items()):
        desde = None
        for n, s in sorted(puntos, reverse=True):
            if s <= 1:
                break
            desde = n
        salida.append({"reference": referencia, "d": d, "breakEvenN": desde,
                       "testedN": " ".join(str(n) for n, _ in sorted(puntos))})
    return salida


def graficar(filas, curvas, carpeta: Path) -> None:
    sinteticos = [f for f in filas if f["dataset"] == "sintetico"]
    for d in sorted({f["d"] for f in sinteticos}):
        figura, eje = plt.subplots(figsize=(7, 4.5))
        for nombre in sorted({f["implementation"] for f in sinteticos}):
            puntos = sorted((f for f in sinteticos if f["d"] == d and f["implementation"] == nombre),
                            key=lambda f: f["n"])
            if puntos:
                eje.errorbar([f["n"] for f in puntos], [f["msPerEpoch"] for f in puntos],
                             yerr=[f["msPerEpochStd"] for f in puntos], marker="o", capsize=3, label=nombre)
        eje.set(xscale="log", yscale="log", xlabel="Filas (N)", ylabel="ms por época", title=f"D = {d}")
        eje.grid(True, alpha=0.3)
        eje.legend()
        figura.tight_layout()
        figura.savefig(carpeta / f"tiempo_D{d}.png", dpi=200)
        plt.close(figura)
    for caso in sorted({k[1:] for k in curvas}):
        figura, eje = plt.subplots(figsize=(7, 4.5))
        for (nombre, *resto), (_, curva) in sorted(curvas.items()):
            if tuple(resto) == caso:
                eje.plot([p["epoch"] for p in curva], [p["mse"] for p in curva], marker=".", label=nombre)
        dataset, n, d = caso
        eje.set(yscale="log", xlabel="Época", ylabel="MSE de prueba", title=f"{dataset} (N={n}, D={d})")
        eje.grid(True, alpha=0.3)
        eje.legend()
        figura.tight_layout()
        figura.savefig(carpeta / f"convergencia_{dataset}_N{n}_D{d}.png", dpi=200)
        plt.close(figura)


def ejecutar() -> None:
    p = argparse.ArgumentParser(prog="python -m regresion.graficas", description=__doc__)
    p.add_argument("json", nargs="+", type=Path, help="resultados del navegador y de Python")
    p.add_argument("--salida", type=Path, default=Path("resultados/graficas"))
    args = p.parse_args()
    filas, curvas = cargar(args.json)
    args.salida.mkdir(parents=True, exist_ok=True)
    tabla = speedups(filas)
    escribir_csv(args.salida / "resumen.csv", filas)
    escribir_csv(args.salida / "speedup.csv", tabla)
    escribir_csv(args.salida / "punto_quiebre.csv", quiebre(tabla))
    graficar(filas, curvas, args.salida)
    print(f"Tablas y gráficas en {args.salida}")


if __name__ == "__main__":
    correr(ejecutar)
