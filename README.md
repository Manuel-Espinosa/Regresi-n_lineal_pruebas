# Regresión lineal vectorizada con WebGPU

Regresión lineal de lote completo en la GPU con shaders WGSL (reducción paralela por
bloques). Se puede ejecutar de dos formas, con los mismos shaders:

| Forma | Motor | Para qué |
|---|---|---|
| Python (`python -m regresion`) | wgpu-native | Sin navegador, por terminal |
| Interfaz web (`web/`) | WebGPU del navegador | Con un navegador compatible |

No se usa WebGL: WebGL no tiene compute shaders.

## Estructura

```
regresion/   paquete Python (CLI y entrenador)
shaders/     shaders WGSL compartidos
web/         interfaz web (HTML, CSS, JS)
datasets/    CSV de entrenamiento y prueba
scripts/     exportación de datos desde Colab
```

## Sin navegador

Requisitos: Python 3.10 o superior, y una GPU con su driver Vulkan (Linux), DirectX 12
(Windows) o Metal (macOS). Probado en Linux con Vulkan.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m regresion                # california
python -m regresion appliances     # appliances
```

## Con navegador

Requisitos: navegador con WebGPU (`navigator.gpu`), aceleración por GPU activada y la
página servida desde `localhost` o HTTPS.

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Abre <http://localhost:8000/web/>, carga los dos CSV de `datasets/` y pulsa
**Ejecutar WebGPU**.

En Linux, WebGPU puede venir desactivado. En Chrome o Chromium se puede probar con
`google-chrome --enable-unsafe-webgpu --enable-features=Vulkan` (no verificado en este
proyecto). Si el navegador no detecta la GPU, usa la forma sin navegador.

## Docker

Requisitos: Docker con Compose. Para entrenar en GPU NVIDIA, además el driver y el
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
(`sudo nvidia-ctk runtime configure --runtime=docker` y reiniciar Docker).

```bash
# Interfaz web en http://localhost:8000/web/
docker compose up --build web

# Entrenamiento en GPU NVIDIA
docker compose build cli
docker compose run --rm cli california
docker compose run --rm cli appliances --json resultados/appliances.json
```

Con GPU AMD o Intel en Linux (drivers Mesa; no verificado):

```bash
docker run --rm --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" regresion-webgpu california
```

Si tu usuario no es el 1000, antepón `UID=$(id -u) GID=$(id -g)` usando `env`:
`env UID=$(id -u) GID=$(id -g) docker compose run --rm cli california`.

## Correr los CSV

Los comandos sirven igual tras `docker compose run --rm cli` (quitando `python -m regresion`).

```bash
# Parámetros del entrenamiento
python -m regresion california --epocas 500 --lr 0.01 --reps 10

# Validar contra una referencia en CPU y guardar el JSON
python -m regresion appliances --verificar --json resultados/appliances.json

# CSV propios
python -m regresion --train ruta/train.csv --test ruta/test.csv

# Elegir GPU
python -m regresion --listar-adaptadores
python -m regresion california --adaptador nvidia
```

En Docker, los CSV propios se montan como volumen:

```bash
docker compose run --rm -v "$PWD/mis_datos:/datos:ro" cli --train /datos/train.csv --test /datos/test.csv
```

Formato: solo números, separados por comas, **sin encabezado ni columna de índice**;
predictoras estandarizadas y la última columna `y` estandarizada. La normalización se
calcula solo con el conjunto de entrenamiento.

Para regenerar los datos, copia `scripts/colab_exportar_datos.py` en una celda de Google
Colab y guarda los cuatro CSV descargados en `datasets/`.

## Limitaciones antes de publicar resultados

- Es una implementación experimental, no un benchmark final.
- El tiempo mide desde el envío a la GPU hasta que termina; no incluye compilación,
  transferencia ni evaluación.
- Los tiempos de Python y del navegador no son directamente comparables (motores distintos).
- Para comparar con TensorFlow: mismas matrices, inicialización, precisión, épocas y
  learning rate.
