"""Igual que web/js/benchmark.js: calentamiento, corridas medidas y convergencia."""
import math
import time

from .entrenador import metricas


def _una_corrida(fabrica, filas, epocas: int) -> dict:
    inicio = time.perf_counter()
    entrenador = fabrica(filas)
    try:
        train_ms = entrenador.entrenar(epocas)
        modelo = entrenador.leer()
        return {
            "compileMs": entrenador.compile_ms, "uploadMs": entrenador.upload_ms,
            "trainMs": train_ms, "msPerEpoch": train_ms / epocas,
            "downloadMs": modelo["downloadMs"],
            "totalMs": (time.perf_counter() - inicio) * 1000,
            "weights": modelo["weights"].tolist(), "bias": modelo["bias"],
        }
    finally:
        entrenador.destruir()


def medir(fabrica, train, test, epocas: int, reps: int) -> dict:
    calentamiento = _una_corrida(fabrica, train, epocas)
    corridas = []
    for i in range(reps):
        c = _una_corrida(fabrica, train, epocas)
        corridas.append({"run": i + 1, **c, **metricas(test, c)})
    return {"warmupMs": calentamiento["totalMs"], "coldCompileMs": calentamiento["compileMs"],
            "runs": corridas}


def convergencia(fabrica, train, test, epocas: int, puntos: int = 20) -> list[dict]:
    entrenador = fabrica(train)
    curva, hechas = [], 0
    try:
        paso = max(1, math.ceil(epocas / puntos))
        while hechas < epocas:
            tramo = min(paso, epocas - hechas)
            entrenador.entrenar(tramo)
            hechas += tramo
            curva.append({"epoch": hechas, "mse": metricas(test, entrenador.leer())["mse"]})
    finally:
        entrenador.destruir()
    return curva
