"""Lectura de CSV numéricos sin encabezado: predictoras y, en la última columna, y."""
from pathlib import Path

import numpy as np


def leer_csv(ruta: Path) -> np.ndarray:
    try:
        filas = np.loadtxt(ruta, delimiter=",", ndmin=2, dtype=np.float64, comments=None)
    except ValueError as error:
        raise ValueError(f"{ruta}: CSV inválido (solo números, sin encabezado): {error}") from error
    if filas.shape[0] < 1 or filas.shape[1] < 2:
        raise ValueError(f"{ruta}: se necesita al menos una fila y dos columnas.")
    if not np.isfinite(filas).all():
        raise ValueError(f"{ruta}: contiene valores no finitos.")
    return filas
