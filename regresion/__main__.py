"""CLI: python -m regresion --help"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from .datos import leer_csv
from .entrenador import elegir_adaptador, entrenar, entrenar_cpu, metricas, wgpu

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def positivo(tipo):
    def convertir(texto):
        valor = tipo(texto)
        if not (valor > 0 and math.isfinite(valor)):
            raise argparse.ArgumentTypeError("debe ser un número positivo")
        return valor
    return convertir


def argumentos():
    p = argparse.ArgumentParser(prog="python -m regresion", description=__doc__)
    p.add_argument("dataset", nargs="?", default="california",
                   help="usa datasets/<nombre>_train.csv y _test.csv (por defecto: california)")
    p.add_argument("--train", type=Path, help="CSV de entrenamiento propio (requiere --test)")
    p.add_argument("--test", type=Path, help="CSV de prueba propio (requiere --train)")
    p.add_argument("--epocas", type=positivo(int), default=300)
    p.add_argument("--lr", type=positivo(float), default=0.03)
    p.add_argument("--reps", type=positivo(int), default=5)
    p.add_argument("--adaptador", help="texto del nombre o fabricante, p. ej. nvidia o amd")
    p.add_argument("--permitir-cpu", action="store_true", help="acepta renderizadores por CPU")
    p.add_argument("--listar-adaptadores", action="store_true")
    p.add_argument("--verificar", action="store_true", help="compara con una referencia en CPU")
    p.add_argument("--json", type=Path, help="guarda los resultados en este archivo")
    args = p.parse_args()
    if bool(args.train) != bool(args.test):
        p.error("--train y --test van juntos")
    return args


def ejecutar(args) -> None:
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
    device = adaptador.request_device_sync()

    entrenar(device, train, args.epocas, args.lr)  # calentamiento, no se mide
    corridas = []
    for i in range(args.reps):
        modelo = entrenar(device, train, args.epocas, args.lr)
        m = metricas(test, modelo)
        corridas.append({"run": i + 1, **modelo, "weights": modelo["weights"].tolist(), **m})
        print(f"Corrida {i + 1}: {modelo['elapsedMs']:8.2f} ms  "
              f"MAE {m['mae']:.6f}  MSE {m['mse']:.6f}  RMSE {m['rmse']:.6f}")
    device.destroy()

    tiempos = [c["elapsedMs"] for c in corridas]
    print(f"Tiempo: {np.mean(tiempos):.2f} ± {np.std(tiempos):.2f} ms")
    if args.verificar:
        ref = metricas(test, entrenar_cpu(train, args.epocas, args.lr))
        print(f"Referencia CPU: MAE {ref['mae']:.6f}  MSE {ref['mse']:.6f}  RMSE {ref['rmse']:.6f}")

    if args.json:
        resultado = {
            "dataset": args.dataset if not args.train else str(args.train),
            "adapterInfo": info,
            "epochs": args.epocas, "learningRate": args.lr, "repetitions": args.reps,
            "trainRows": len(train), "testRows": len(test), "features": train.shape[1] - 1,
            "meanTrainingMs": float(np.mean(tiempos)),
            "stdTrainingMs": float(np.std(tiempos)),
            **{f"mean{k.upper()}": float(np.mean([c[k] for c in corridas]))
               for k in ("mae", "mse", "rmse")},
            "runs": corridas,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(resultado, indent=2, allow_nan=False), "utf-8")
        print(f"Resultados guardados en {args.json}")


def main() -> None:
    try:
        ejecutar(argumentos())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
