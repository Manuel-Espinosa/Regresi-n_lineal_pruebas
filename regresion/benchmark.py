"""Benchmark en Python: PyTorch (baseline) y wgpu, con datos reales y sintéticos."""
import argparse
import datetime
import platform
from pathlib import Path

import numpy as np

from .cli import DATASETS, correr, guardar_json, positivo
from .datos import leer_csv, sintetico
from .protocolo import convergencia, medir

IMPLEMENTACIONES = ("torch-cpu", "torch-cuda", "wgpu-python")


def enteros(texto: str) -> list[int]:
    return [positivo(int)(v) for v in texto.split(",") if v.strip()]


def argumentos():
    p = argparse.ArgumentParser(prog="python -m regresion.benchmark", description=__doc__)
    p.add_argument("--impl", nargs="+", choices=IMPLEMENTACIONES, default=["torch-cpu", "torch-cuda"])
    p.add_argument("--datasets", nargs="*", default=["california", "appliances"])
    p.add_argument("--n", type=enteros, default=enteros("1000,10000,100000,1000000"))
    p.add_argument("--d", type=enteros, default=enteros("2,10,50,100"))
    p.add_argument("--sin-sinteticos", action="store_true")
    p.add_argument("--epocas", type=positivo(int), default=300)
    p.add_argument("--lr", type=positivo(float), default=0.03)
    p.add_argument("--reps", type=positivo(int), default=5)
    p.add_argument("--workgroup", type=positivo(int), default=256)
    p.add_argument("--adaptador", help="GPU para wgpu-python")
    p.add_argument("--json", type=Path, default=Path("resultados/resultados_python.json"))
    return p.parse_args()


def preparar(nombre: str, args, entorno: dict):
    """Devuelve la función filas -> entrenador de una implementación."""
    if nombre == "wgpu-python":
        from .entrenador import Entrenador, crear_dispositivo, elegir_adaptador
        adaptador = elegir_adaptador(args.adaptador)
        entorno["adapterInfo"] = {k: adaptador.info[k] for k in ("vendor", "device", "description", "backend_type")}
        device = crear_dispositivo(adaptador)
        return lambda filas: Entrenador(device, filas, args.lr, args.workgroup)
    try:
        import torch

        from .torch_base import EntrenadorTorch
    except ImportError as error:
        raise RuntimeError("Falta PyTorch: pip install -r requirements-torch.txt") from error
    dispositivo = nombre.split("-")[1]
    entorno["torch"] = torch.__version__
    entorno["torchThreads"] = torch.get_num_threads()
    if dispositivo == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch no detecta CUDA.")
        entorno["cudaDevice"] = torch.cuda.get_device_name()
    return lambda filas: EntrenadorTorch(dispositivo, filas, args.lr)


def casos(args):
    for nombre in args.datasets:
        train = leer_csv(DATASETS / f"{nombre}_train.csv")
        test = leer_csv(DATASETS / f"{nombre}_test.csv")
        yield nombre, len(train), train.shape[1] - 1, train, test
    if not args.sin_sinteticos:
        for n in args.n:
            for d in args.d:
                yield "sintetico", n, d, sintetico(n, d), sintetico(min(n, 10000), d, 42, n)


def ejecutar() -> None:
    args = argumentos()
    entorno = {"platform": platform.platform(), "python": platform.python_version(),
               "cpu": platform.processor(), "numpy": np.__version__}
    fabricas = {}
    for nombre in args.impl:
        try:
            fabricas[nombre] = preparar(nombre, args, entorno)
        except RuntimeError as error:
            print(f"Se omite {nombre}: {error}")
    if not fabricas:
        raise RuntimeError("Ninguna implementación disponible.")

    salida = {"source": "python", "date": datetime.datetime.now(datetime.UTC).isoformat(),
              "environment": entorno, "epochs": args.epocas, "learningRate": args.lr,
              "reps": args.reps, "workgroupSize": args.workgroup, "results": [], "convergence": []}
    curvas = set()
    for dataset, n, d, train, test in casos(args):
        for nombre, fabrica in fabricas.items():
            caso = {"implementation": nombre, "dataset": dataset, "n": n, "d": d}
            try:
                r = medir(fabrica, train, test, args.epocas, args.reps)
                salida["results"].append({**caso, **r})
                ms = [c["msPerEpoch"] for c in r["runs"]]
                print(f"{nombre:12} {dataset} N={n} D={d}: {np.mean(ms):.3f} ± {np.std(ms):.3f} ms/época  "
                      f"MSE {r['runs'][-1]['mse']:.6f}", flush=True)
                if (nombre, dataset) not in curvas:
                    curvas.add((nombre, dataset))
                    salida["convergence"].append(
                        {**caso, "curve": convergencia(fabrica, train, test, args.epocas)})
            except (RuntimeError, ValueError, MemoryError) as error:
                salida["results"].append({**caso, "error": str(error)})
                print(f"{nombre:12} {dataset} N={n} D={d}: ERROR {error}", flush=True)
    guardar_json(args.json, salida)


if __name__ == "__main__":
    correr(ejecutar)
