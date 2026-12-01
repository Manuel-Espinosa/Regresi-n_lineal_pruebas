"""Equivalente en Python de web/js/webgpu.js; usa los mismos shaders."""
import math
import struct
import time
from pathlib import Path

import numpy as np
import wgpu

SHADERS = Path(__file__).resolve().parent.parent / "shaders"
# Trabajo máximo (filas x parámetros) por envío, para no disparar el watchdog de la GPU.
TRABAJO_POR_ENVIO = 2e8


def elegir_adaptador(nombre: str | None = None, permitir_cpu: bool = False):
    """GPU dedicada antes que integrada y Vulkan antes que otros backends."""
    candidatos = list(wgpu.gpu.enumerate_adapters_sync())
    if nombre:
        candidatos = [
            a for a in candidatos
            if nombre.lower() in f"{a.info['vendor']} {a.info['device']}".lower()
        ]
    if not permitir_cpu:
        candidatos = [a for a in candidatos if a.info["adapter_type"] != "CPU"]
    if not candidatos:
        raise RuntimeError(
            "No se encontró una GPU compatible. Revisa --listar-adaptadores "
            "o usa --permitir-cpu (sus tiempos no son de GPU)."
        )
    tipos = {"DiscreteGPU": 0, "IntegratedGPU": 1, "Unknown": 2, "CPU": 3}
    preferidos = {"Vulkan": 0, "Metal": 0, "D3D12": 0}
    return min(
        candidatos,
        key=lambda a: (tipos.get(a.info["adapter_type"], 2), preferidos.get(a.info["backend_type"], 1)),
    )


def crear_dispositivo(adaptador):
    """Pide los límites de buffer de la GPU; los de defecto se quedan en 128 MiB."""
    nombres = ("max-buffer-size", "max-storage-buffer-binding-size")
    return adaptador.request_device_sync(
        required_limits={n: adaptador.limits[n] for n in nombres}
    )


class Entrenador:
    def __init__(self, device, filas: np.ndarray, lr: float, workgroup: int = 256):
        n, f = filas.shape[0], filas.shape[1] - 1
        limites = device.limits
        if workgroup < 2 or workgroup & (workgroup - 1) \
                or workgroup > limites["max-compute-invocations-per-workgroup"]:
            raise ValueError(f"Tamaño de workgroup no válido: {workgroup}.")
        chunks = math.ceil(n / workgroup)
        mayor = max(n * f * 4, (f + 1) * chunks * 4)
        permitido = min(limites["max-buffer-size"], limites["max-storage-buffer-binding-size"])
        if mayor > permitido:
            raise ValueError(f"Los datos necesitan un buffer de {mayor} bytes y la GPU admite {permitido}.")
        if chunks > limites["max-compute-workgroups-per-dimension"]:
            raise ValueError("Demasiadas filas para este tamaño de workgroup.")
        self.device, self.d = device, f
        self.por_envio = max(1, int(TRABAJO_POR_ENVIO // (n * (f + 1))))

        inicio = time.perf_counter()
        pipelines = []
        for nombre in ("residual", "gradient", "update"):
            codigo = (SHADERS / f"{nombre}.wgsl").read_text("utf-8").replace("__WG__", str(workgroup))
            modulo = device.create_shader_module(code=codigo)
            pipelines.append(device.create_compute_pipeline(
                layout="auto", compute={"module": modulo, "entry_point": "main"}))
        self.compile_ms = (time.perf_counter() - inicio) * 1000

        x = np.ascontiguousarray(filas[:, :f], dtype=np.float32)
        y = np.ascontiguousarray(filas[:, f], dtype=np.float32)
        uso = wgpu.BufferUsage
        inicio = time.perf_counter()

        def buffer(tamano, usage, datos=None):
            b = device.create_buffer(size=tamano, usage=usage | uso.COPY_DST)
            if datos is not None:
                device.queue.write_buffer(b, 0, datos)
            return b

        x_buf = buffer(x.nbytes, uso.STORAGE, x)
        y_buf = buffer(y.nbytes, uso.STORAGE, y)
        self.w_buf = buffer(f * 4, uso.STORAGE | uso.COPY_SRC)
        self.b_buf = buffer(4, uso.STORAGE | uso.COPY_SRC)
        r_buf = buffer(n * 4, uso.STORAGE)
        parcial = buffer((f + 1) * chunks * 4, uso.STORAGE)
        # Struct Params de los shaders: n, f, chunks, lr.
        params = buffer(16, uso.UNIFORM, struct.pack("<3If", n, f, chunks, lr))
        device.queue.submit([])
        device.queue.on_submitted_work_done_sync()
        self.upload_ms = (time.perf_counter() - inicio) * 1000
        self.buffers = [x_buf, y_buf, self.w_buf, self.b_buf, r_buf, parcial, params]

        enlaces = [
            [x_buf, y_buf, self.w_buf, self.b_buf, r_buf, params],
            [x_buf, r_buf, parcial, params],
            [self.w_buf, self.b_buf, parcial, params],
        ]
        grupos = [(chunks, 1), (chunks, math.ceil((f + 1) / 4)), (math.ceil((f + 1) / 64), 1)]
        self.etapas = [
            (p, device.create_bind_group(layout=p.get_bind_group_layout(0), entries=[
                {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                for i, b in enumerate(lista)
            ]), tamano)
            for p, lista, tamano in zip(pipelines, enlaces, grupos)
        ]

    def entrenar(self, epocas: int) -> float:
        """Ejecuta las épocas y devuelve los ms hasta que la GPU termina."""
        inicio = time.perf_counter()
        for hechas in range(0, epocas, self.por_envio):
            encoder = self.device.create_command_encoder()
            paso = encoder.begin_compute_pass()
            for _ in range(min(self.por_envio, epocas - hechas)):
                for pipeline, grupo, tamano in self.etapas:
                    paso.set_pipeline(pipeline)
                    paso.set_bind_group(0, grupo)
                    paso.dispatch_workgroups(*tamano)
            paso.end()
            self.device.queue.submit([encoder.finish()])
        self.device.queue.on_submitted_work_done_sync()
        return (time.perf_counter() - inicio) * 1000

    def leer(self) -> dict:
        inicio = time.perf_counter()
        pesos = np.frombuffer(self.device.queue.read_buffer(self.w_buf), np.float32).copy()
        sesgo = float(np.frombuffer(self.device.queue.read_buffer(self.b_buf), np.float32)[0])
        return {"weights": pesos, "bias": sesgo, "downloadMs": (time.perf_counter() - inicio) * 1000}

    def destruir(self) -> None:
        for b in self.buffers:
            b.destroy()


def entrenar_cpu(filas: np.ndarray, epocas: int, lr: float) -> dict:
    """Referencia en CPU (float64) para validar el resultado de la GPU."""
    x, y = filas[:, :-1].astype(np.float64), filas[:, -1].astype(np.float64)
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(epocas):
        residuo = x @ w + b - y
        w -= lr * (x.T @ residuo) / len(y)
        b -= lr * residuo.mean()
    return {"weights": w, "bias": float(b)}


def metricas(filas: np.ndarray, modelo: dict) -> dict:
    y = filas[:, -1].astype(np.float64)
    error = filas[:, :-1] @ np.asarray(modelo["weights"], np.float64) + modelo["bias"] - y
    mse = float(np.mean(error**2))
    varianza = float(np.var(y))
    return {"mae": float(np.mean(np.abs(error))), "mse": mse, "rmse": math.sqrt(mse),
            "r2": 1 - mse / varianza if varianza > 0 else None}
