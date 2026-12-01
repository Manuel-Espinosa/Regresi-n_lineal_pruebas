FROM python:3.13-slim AS base

# Loader de Vulkan, drivers Mesa (AMD/Intel) y librerías que necesita el driver NVIDIA.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libegl1 libx11-6 libxext6 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib

# Baseline PyTorch (descarga varios GB).
FROM base AS baseline
COPY requirements-torch.txt .
RUN pip install --no-cache-dir -r requirements-torch.txt
COPY . .
ENTRYPOINT ["python", "-m", "regresion.benchmark"]

FROM base AS app
COPY . .
ENTRYPOINT ["python", "-m", "regresion"]
