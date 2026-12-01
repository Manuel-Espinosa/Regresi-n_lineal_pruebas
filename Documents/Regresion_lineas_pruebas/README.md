# Regresión lineal vectorizada con WebGPU

## Importante: estado del proyecto
Este paquete es una primera implementación WebGPU experimental para revisión y pruebas. No debe presentarse todavía como benchmark final. El código WGSL realiza reducción paralela por bloques para calcular gradientes de regresión lineal de lote completo. La tasa de aprendizaje se recibe desde la interfaz en la siguiente iteración; actualmente el shader de actualización usa 0.03 fijo para coincidir con la configuración de referencia.

## Requisito previo: exportar datos desde Colab
El notebook anterior generó métricas, pero no exportó las matrices procesadas. Para que WebGPU use exactamente los mismos datos, ejecuta la celda de exportación incluida en `colab_exportar_datos.py` (copiar/pegar en Colab). Descarga los cuatro CSV y colócalos en `datasets/` con estos nombres:
- california_train.csv
- california_test.csv
- appliances_train.csv
- appliances_test.csv

Cada CSV debe contener columnas predictoras estandarizadas y la última columna `y` estandarizada. La partición y normalización se calculan solo con el conjunto de entrenamiento.

## Ejecutar localmente
1. Instala Visual Studio Code y la extensión Live Server, o usa Python:
   `python -m http.server 8000`
2. Abre `http://localhost:8000`.
3. Selecciona el dataset y carga sus CSV de entrenamiento y prueba.
4. Pulsa Ejecutar WebGPU.

El navegador debe soportar WebGPU y mostrar `navigator.gpu`. En Windows, la página debe servirse desde localhost o HTTPS. La GPU compatible debe estar habilitada en el navegador.

## Limitaciones que deben resolverse antes del artículo
- El ejemplo usa el learning rate fijo 0.03 en WGSL.
- Los CSV cargados deben ser datos numéricos estandarizados, sin encabezados adicionales ni columnas de índice.
- Para una comparación rigurosa, TensorFlow debe utilizar las mismas matrices, inicialización de pesos, precisión, épocas y learning rate.
- Medir compilación, transferencia CPU-GPU, ejecución GPU y evaluación por separado.
- Realizar calentamiento y múltiples repeticiones; reportar media y desviación estándar.
- Confirmar compilación WGSL y validar error numérico frente a TensorFlow.
