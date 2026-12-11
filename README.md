# Trabajo práctico 3 - Procesamiento de Imágenes I

**TUIA · UNR · 2026 · Grupo 10**  
Tomas Colombo, Franco Cerana, Juan manuel Ayala y Manuel Ibarbia.

## Estado del trabajo

Está resuelto el problema de detección de carril en video. **Punto 1.a:** detección automática de las dos líneas que delimitan el carril de circulación en `Assets/ruta_1.mp4` y `Assets/ruta_2.mp4`, informando las etapas relevantes del procesamiento. **Punto 1.b:** generación y guardado de ambos videos en `salidas/` con las líneas del carril resaltadas en color azul. El informe completo está en `informe_TP3.md`; antes de la entrega debe exportarse a PDF.

## Requisitos

- Python 3.12 (probado con 3.12.10).
- NumPy 1.26.4.
- OpenCV Python 4.10.0.84 (`opencv-python`) con soporte GUI para la ventana interactiva de etapas (si se ejecuta únicamente en modo `--no-display`, también es compatible con `opencv-python-headless==4.10.0.84`).

En PowerShell, desde la raíz del repositorio, crear el entorno **fuera** de este para mantener la restricción de formatos de la entrega:

```powershell
python -m venv ../entorno_tp3
../entorno_tp3/Scripts/python -m pip install numpy==1.26.4 opencv-python==4.10.0.84
```

En Linux/macOS reemplazar `../entorno_tp3/Scripts/python` por `../entorno_tp3/bin/python`.

## Ejecutar la detección y generación de videos

*(Si el archivo principal tiene otro nombre distinto de `main.py`, reemplazarlo en los comandos siguientes).*

```powershell
../entorno_tp3/Scripts/python main.py
```

De forma predeterminada procesa `Assets/ruta_1.mp4` y `Assets/ruta_2.mp4`, guarda los videos resultantes en `salidas/` (`ruta_1_procesada.mp4` y `ruta_2_procesada.mp4`, agregando sufijos numéricos si ya existen), abre una ventana con la grilla `3 × 3` de etapas y métricas por cuadro, e imprime el informe cuantitativo en la terminal cada segundo de video.

Opciones disponibles por línea de comandos:

- **Elegir videos específicos y carpeta de salida:**

```powershell
../entorno_tp3/Scripts/python main.py Assets/ruta_1.mp4 --output-dir salidas
```

- **Iniciar pausado en el primer cuadro** (útil para inspeccionar las etapas cuadro a cuadro):

```powershell
../entorno_tp3/Scripts/python main.py --start-paused
```

- **Ejecutar sin ventana gráfica** (procesa y guarda los videos e informa las etapas únicamente en la terminal; no puede combinarse con `--start-paused`):

```powershell
../entorno_tp3/Scripts/python main.py --no-display
```

Controles en la ventana interactiva: `espacio` pausa o reanuda la reproducción, `n` avanza un cuadro mientras está pausado y `q` finaliza la ejecución.

Resumen del procedimiento:

- **Preprocesamiento y ROI (`procesamiento.py`):** conversión a escala de grises, suavizado gaussiano `5 × 5`, detector de bordes Canny (`50`, `150`), máscara poligonal trapezoidal con `cv2.fillPoly` para aislar la calzada y detección de segmentos mediante `cv2.HoughLinesP`.
- **Filtrado y ajuste del carril (`deteccion.py`):** clasificación de segmentos por signo de pendiente (izquierda `< -0.35`, derecha `> 0.35`), proyección a la base del cuadro, agrupación por consistencia espacial y regresión lineal ponderada (`np.polyfit`) para trazar ambos límites en azul `(255, 0, 0)`.
- **Visualización y reporte (`visualizacion.py`):** cálculo de métricas por etapa (`summarize_results`), reporte legible en consola (`format_console_report`) y grilla `3 × 3` con las 8 etapas visuales más el panel de resumen (`make_stage_view`).

## Informe

El informe se edita en `informe_TP3.md` y documenta el planteo del problema, las dificultades encontradas, cada etapa del procesamiento con sus parámetros y las conclusiones. Antes de la entrega, exportarlo a PDF y verificar que las tablas e imágenes incluidas se visualicen correctamente. El PDF es obligatorio para la entrega.

## Organización y continuidad

* `main.py`: script principal de ejecución (lectura/escritura de videos MP4, argumentos CLI, ventana interactiva y reporte por consola).
* `procesamiento.py`: etapas de preprocesamiento (`process_stages`), definición de la ROI poligonal (`roi_vertices`) y extracción de segmentos con `cv2.HoughLinesP`.
* `deteccion.py`: agrupación de segmentos y ajuste de rectas (`fit_side_line`), más el trazado azul de ambos límites (`detect_lane`).
* `visualizacion.py`: métricas por cuadro (`summarize_results`), informe en terminal (`format_console_report`) y vista multipanel `3 × 3` (`make_stage_view`).
* `Assets/ruta_1.mp4` y `Assets/ruta_2.mp4`: videos provistos para el trabajo práctico.
* `salidas/`: carpeta de destino donde se guardan los videos procesados (`ruta_1_procesada.mp4`, `ruta_2_procesada.mp4`).
* `TUIA_PDI_TP3_2026_C2.pdf`: enunciado original; `informe_TP3.md`: informe del trabajo.

Mantener entornos virtuales, cachés (`__pycache__`) y archivos temporales fuera del repositorio; verificar los archivos agregados antes de publicar.
