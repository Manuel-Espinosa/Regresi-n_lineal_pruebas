"""Utilidades compartidas por los comandos."""
import argparse
import json
import math
import sys
from pathlib import Path

DATASETS = Path(__file__).resolve().parent.parent / "datasets"


def positivo(tipo):
    def convertir(texto):
        valor = tipo(texto)
        if not (valor > 0 and math.isfinite(valor)):
            raise argparse.ArgumentTypeError("debe ser un número positivo")
        return valor
    return convertir


def guardar_json(ruta: Path, datos: dict) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, indent=2, allow_nan=False), "utf-8")
    print(f"Resultados guardados en {ruta}")


def correr(funcion) -> None:
    try:
        funcion()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Error: {error}")
