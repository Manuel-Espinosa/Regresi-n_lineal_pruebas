"""Entrena con CSV usando los shaders WGSL, sin navegador. python -m regresion --help"""
import argparse
from pathlib import Path

import numpy as np

from .cli import DATASETS, correr, guardar_json, positivo
from .datos import leer_csv
from .entrenador import Entrenador, crear_dispositivo, elegir_adaptador, entrenar_cpu, metricas, wgpu
from .protocolo import medir


def argumentos():
    p = argparse.ArgumentParser(prog="python -m regresion", description=__doc__)
    p.add_argument("dataset", nargs="?", default="california",
                   help="usa datasets/<nombre>_train.csv y _test.csv (por defecto: california)")
    p.add_argument("--train", type=Path, help="CSV de entrenamiento propio (requiere --test)")
    p.add_argument("--test", type=Path, help="CSV de prueba propio (requiere --train)")
    p.add_argument("--epocas", type=positivo(int), default=300)
    p.add_argument("--lr", type=positivo(float), default=0.03)
    p.add_argument("--reps", type=positivo(int), default=5)
    p.add_argument("--workgroup", type=positivo(int), default=256, help="potencia de 2")
    p.add_argument("--adaptador", help="texto del nombre o fabricante, p. ej. nvidia o amd")
    p.add_argument("--permitir-cpu", action="store_true", help="acepta renderizadores por CPU")
    p.add_argument("--listar-adaptadores", action="store_true")
    p.add_argument("--verificar", action="store_true", help="compara con una referencia en CPU")
    p.add_argument("--json", type=Path, help="guarda los resultados en este archivo")
    args = p.parse_args()
    if bool(args.train) != bool(args.test):
        p.error("--train y --test van juntos")
    return args


def ejecutar() -> None:
    args = argumentos()
    if args.listar_adaptadores:
        for a in wgpu.gpu.enumerate_adapters_sync():
            i = a.info
            print(f"{i['adapter_type']:14} {i['backend_type']:7} {i['device']}")
        return

    ruta_train = args.train or DATASETS / f"{args.dataset}_train.csv"
    ruta_test = args.test or DATASETS / f"{args.dataset}_test.csv"
    train, test = leer_csv(ruta_train), leer_csv(ruta_test)
    if train.shape[1] != test.shape[1]:
        raise ValueError("Entrenamiento y prueba deben tener igual número de columnas.")

    adaptador = elegir_adaptador(args.adaptador, args.permitir_cpu)
    info = {k: adaptador.info[k] for k in
            ("vendor", "device", "description", "adapter_type", "backend_type")}
    print(f"Adaptador: {info['device']} ({info['adapter_type']}, {info['backend_type']})")
    device = crear_dispositivo(adaptador)
    resultado = medir(lambda filas: Entrenador(device, filas, args.lr, args.workgroup),
                      train, test, args.epocas, args.reps)
    device.destroy()

    for c in resultado["runs"]:
        print(f"Corrida {c['run']}: {c['trainMs']:8.2f} ms  MAE {c['mae']:.6f}  "
              f"MSE {c['mse']:.6f}  R² {c['r2']:.6f}")
    tiempos = [c["trainMs"] for c in resultado["runs"]]
    print(f"Entrenamiento: {np.mean(tiempos):.2f} ± {np.std(tiempos):.2f} ms")
    if args.verificar:
        ref = metricas(test, entrenar_cpu(train, args.epocas, args.lr))
        print(f"Referencia CPU:       MAE {ref['mae']:.6f}  MSE {ref['mse']:.6f}  R² {ref['r2']:.6f}")
    if args.json:
        guardar_json(args.json, {
            "dataset": str(args.train) if args.train else args.dataset,
            "adapterInfo": info, "epochs": args.epocas, "learningRate": args.lr,
            "workgroupSize": args.workgroup, "trainRows": len(train), "testRows": len(test),
            "features": train.shape[1] - 1, **resultado,
        })


if __name__ == "__main__":
    correr(ejecutar)
