"""Datos como matrices (n, d+1): predictoras y, en la última columna, y."""
from pathlib import Path

import numpy as np


def leer_csv(ruta: Path) -> np.ndarray:
    try:
        filas = np.loadtxt(ruta, delimiter=",", ndmin=2, dtype=np.float32, comments=None)
    except ValueError as error:
        raise ValueError(f"{ruta}: CSV inválido (solo números, sin encabezado): {error}") from error
    if filas.shape[0] < 1 or filas.shape[1] < 2:
        raise ValueError(f"{ruta}: se necesita al menos una fila y dos columnas.")
    if not np.isfinite(filas).all():
        raise ValueError(f"{ruta}: contiene valores no finitos.")
    return filas


def _uniforme(indices: np.ndarray) -> np.ndarray:
    """Hash entero (murmur3 fmix32) -> uniforme con media 0 y varianza ~1."""
    h = indices.astype(np.uint32)
    h = (h ^ (h >> np.uint32(16))) * np.uint32(0x85EBCA6B)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
    h ^= h >> np.uint32(16)
    return ((h >> np.uint32(8)) / 16777216 - 0.5) * 3.4641016151377544


def sintetico(n: int, d: int, semilla: int = 42, desplazamiento: int = 0) -> np.ndarray:
    """Idéntico a synthetic() de web/js/datos.js: y = X·w* + 0.5 + 0.1·ruido."""
    verdad = _uniforme(semilla * 1000003 + np.arange(d, dtype=np.int64)) / np.sqrt(d)
    filas = np.empty((n, d + 1), np.float32)
    bloque = max(1, 1_000_000 // (d + 1))
    for inicio in range(0, n, bloque):
        r = np.arange(inicio, min(n, inicio + bloque), dtype=np.int64)
        base = semilla * 7919 + 4096 + (desplazamiento + r) * (d + 1)
        valores = _uniforme(base[:, None] + np.arange(d + 1))
        x = valores[:, :d].astype(np.float32)
        objetivo = np.full(len(r), 0.5)
        for j in range(d):  # mismo orden de suma que en JavaScript
            objetivo += x[:, j].astype(np.float64) * verdad[j]
        filas[r, :d] = x
        filas[r, d] = objetivo + 0.1 * valores[:, d]
    return filas
