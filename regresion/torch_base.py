"""Baseline PyTorch (fp32): mismo descenso de gradiente, en CPU o CUDA."""
import time

import numpy as np
import torch


class EntrenadorTorch:
    compile_ms = None

    def __init__(self, dispositivo: str, filas: np.ndarray, lr: float):
        if dispositivo == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch no detecta CUDA.")
        self.dispositivo, self.lr, self.n = dispositivo, lr, len(filas)
        inicio = time.perf_counter()
        self.x = torch.tensor(filas[:, :-1], dtype=torch.float32, device=dispositivo)
        self.y = torch.tensor(filas[:, -1], dtype=torch.float32, device=dispositivo)
        self._sincronizar()
        self.upload_ms = (time.perf_counter() - inicio) * 1000
        self.w = torch.zeros(self.x.shape[1], device=dispositivo)
        self.b = torch.zeros((), device=dispositivo)

    def _sincronizar(self):
        if self.dispositivo == "cuda":
            torch.cuda.synchronize()

    def entrenar(self, epocas: int) -> float:
        inicio = time.perf_counter()
        for _ in range(epocas):
            r = self.x @ self.w + self.b - self.y
            self.w -= self.lr * (self.x.T @ r) / self.n
            self.b -= self.lr * r.mean()
        self._sincronizar()
        return (time.perf_counter() - inicio) * 1000

    def leer(self) -> dict:
        inicio = time.perf_counter()
        pesos, sesgo = self.w.cpu().numpy().copy(), float(self.b.cpu())
        return {"weights": pesos, "bias": sesgo, "downloadMs": (time.perf_counter() - inicio) * 1000}

    def destruir(self) -> None:
        del self.x, self.y, self.w, self.b
        if self.dispositivo == "cuda":
            torch.cuda.empty_cache()
