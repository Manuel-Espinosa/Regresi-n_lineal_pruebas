"""Equivalente en Python de web/js/webgpu.js; usa los mismos shaders."""
import math
import struct
import time
from pathlib import Path

import numpy as np
import wgpu

SHADERS = Path(__file__).resolve().parent.parent / "shaders"
WG_SIZE = 256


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
    return min(
        candidatos,
        key=lambda a: (tipos.get(a.info["adapter_type"], 2), a.info["backend_type"] != "Vulkan"),
    )


def entrenar(device, filas: np.ndarray, epocas: int, lr: float) -> dict:
    n, f = filas.shape[0], filas.shape[1] - 1
    x = np.ascontiguousarray(filas[:, :f], dtype=np.float32)
    y = np.ascontiguousarray(filas[:, f], dtype=np.float32)
    chunks = math.ceil(n / WG_SIZE)
    uso = wgpu.BufferUsage

    def buffer(datos, usage):
        return device.create_buffer_with_data(data=datos, usage=usage)

    x_buf = buffer(x, uso.STORAGE)
    y_buf = buffer(y, uso.STORAGE)
    w_buf = buffer(np.zeros(f, np.float32), uso.STORAGE | uso.COPY_SRC)
    b_buf = buffer(np.zeros(1, np.float32), uso.STORAGE | uso.COPY_SRC)
    parcial_buf = device.create_buffer(size=(f + 1) * chunks * 4, usage=uso.STORAGE)
    # Struct Params de los shaders: n, f, chunks, wg, lr (relleno hasta 32 bytes).
    params_buf = buffer(struct.pack("<4If12x", n, f, chunks, WG_SIZE, lr), uso.UNIFORM)

    def etapa(shader: str, tipos: list[str], buffers: list):
        modulo = device.create_shader_module(code=(SHADERS / shader).read_text("utf-8"))
        layout = device.create_bind_group_layout(entries=[
            {"binding": i, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": t}}
            for i, t in enumerate(tipos)
        ])
        pipeline = device.create_compute_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[layout]),
            compute={"module": modulo, "entry_point": "main"},
        )
        grupo = device.create_bind_group(layout=layout, entries=[
            {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
            for i, b in enumerate(buffers)
        ])
        return pipeline, grupo

    ro, rw, uni = "read-only-storage", "storage", "uniform"
    gradiente = etapa("gradient_partial.wgsl", [ro, ro, ro, rw, uni],
                      [x_buf, y_buf, w_buf, parcial_buf, params_buf])
    actualizacion = etapa("update.wgsl", [rw, rw, ro, uni],
                          [w_buf, b_buf, parcial_buf, params_buf])

    encoder = device.create_command_encoder()
    paso = encoder.begin_compute_pass()
    for _ in range(epocas):
        for (pipeline, grupo), grupos in (
            (gradiente, (chunks, f + 1)),
            (actualizacion, (math.ceil((f + 1) / 64), 1)),
        ):
            paso.set_pipeline(pipeline)
            paso.set_bind_group(0, grupo)
            paso.dispatch_workgroups(*grupos)
    paso.end()
    comandos = encoder.finish()

    inicio = time.perf_counter()
    device.queue.submit([comandos])
    device.queue.on_submitted_work_done_sync()
    ms = (time.perf_counter() - inicio) * 1000

    pesos = np.frombuffer(device.queue.read_buffer(w_buf), np.float32).copy()
    sesgo = float(np.frombuffer(device.queue.read_buffer(b_buf), np.float32)[0])
    for b in (x_buf, y_buf, w_buf, b_buf, parcial_buf, params_buf):
        b.destroy()
    return {"elapsedMs": ms, "weights": pesos, "bias": sesgo}


def entrenar_cpu(filas: np.ndarray, epocas: int, lr: float) -> dict:
    """Referencia en CPU (float64) para validar el resultado de la GPU."""
    x, y = filas[:, :-1], filas[:, -1]
    w, b = np.zeros(x.shape[1]), 0.0
    for _ in range(epocas):
        residuo = x @ w + b - y
        w -= lr * 2 * (x.T @ residuo) / len(y)
        b -= lr * 2 * residuo.sum() / len(y)
    return {"weights": w, "bias": float(b)}


def metricas(filas: np.ndarray, modelo: dict) -> dict:
    pesos = np.asarray(modelo["weights"], np.float64)
    error = filas[:, :-1] @ pesos + modelo["bias"] - filas[:, -1]
    mse = float(np.mean(error**2))
    return {"mae": float(np.mean(np.abs(error))), "mse": mse, "rmse": math.sqrt(mse)}
