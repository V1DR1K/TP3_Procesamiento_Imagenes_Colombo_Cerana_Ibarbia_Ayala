# Trabajo Práctico N° 3: Detección de carril en video

El sistema procesa de forma automática los videos `Assets/ruta_1.mp4` y `Assets/ruta_2.mp4`, grabados desde una cámara fija en el interior de un vehículo apuntando al frente, con el objetivo de detectar las dos líneas que delimitan el carril de circulación, informar los resultados de cada etapa relevante del procesamiento y guardar cada video con ambos límites resaltados en color azul.

La solución se organiza de forma modular en el script principal de ejecución y tres módulos especializados: `procesamiento.py`, `deteccion.py` y `visualizacion.py`. Por cada video de entrada se genera un archivo MP4 en `salidas/` (`ruta_1_procesada.mp4` y `ruta_2_procesada.mp4`, agregando sufijos numéricos si ya existen para no sobrescribir resultados previos) y se informan las etapas y métricas tanto en una ventana multipanel interactiva como por terminal.

---

### Problema y dificultades

Detectar las líneas del carril propio de manera estable cuadro a cuadro presenta cuatro dificultades concretas respecto del procesamiento de una imagen aislada:

- **Distractores fuera de la calzada:** la escena incluye cielo, árboles, carteles en altura, guardarraíles y otros vehículos, todos con bordes marcados que generan gran cantidad de segmentos espurios si se aplica la detección sobre todo el cuadro.
- **Líneas discontinuas y carriles adyacentes:** en autopistas o rutas con múltiples carriles, una de las demarcaciones puede ser continua y la otra discontinua (como ocurre en `ruta_1.mp4`), además de coexistir marcas de carriles vecinos que también presentan bordes claros.
- **Variaciones de iluminación y textura del asfalto:** juntas transversales del pavimento, sombras o reflejos sobre la calzada pueden producir segmentos cortos con orientaciones incompatibles con el carril.
- **Consistencia temporal y geométrica en video:** un único segmento ruidoso o la ausencia momentánea de un trazo en líneas punteadas no debe desviar la recta ajustada ni invadir la mitad opuesta del cuadro.

---

### 1. Preprocesamiento y detección de bordes

En `procesamiento.py` (`process_stages`), cada cuadro BGR se prepara antes de buscar líneas rectas:

- **Conversión a escala de grises:** se transforma el cuadro mediante `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` para trabajar sobre intensidad luminosa.
- **Suavizado gaussiano (`5 × 5`):** se aplica `cv2.GaussianBlur(gray, (5, 5), 0)` con el fin de atenuar el ruido de alta frecuencia y la textura fina del asfalto antes de derivar.
- **Detector de bordes de Canny:** se extraen los contornos relevantes con `cv2.Canny(blurred, 50, 150)` (umbrales bajo `50` y alto `150`), aislando las transiciones marcadas entre las líneas claras de demarcación y el pavimento oscuro.

---

### 2. Región de interés (ROI) poligonal

Para descartar todo el entorno ajeno a la calzada frente al vehículo, se define una máscara binaria poligonal con forma de trapecio mediante `cv2.fillPoly` (`roi_vertices` en `procesamiento.py`), rellenada con valor `255` sobre un lienzo negro:

| Vértice del trapecio | Coordenada relativa (`ancho × alto`) | Propósito |
|---|---|---|
| Inferior izquierdo | `(0.08 × W, H - 1)` | Cubre la base izquierda de la calzada evitando los extremos |
| Superior izquierdo | `(0.42 × W, 0.56 × H)` | Se ajusta a la convergencia de perspectiva cerca del horizonte |
| Superior derecho | `(0.58 × W, 0.56 × H)` | Delimita el techo de la zona de búsqueda por debajo del horizonte |
| Inferior derecho | `(0.92 × W, H - 1)` | Cubre la base derecha de la calzada frente al vehículo |

Luego se aplica `cv2.bitwise_and(edges, roi_mask)` para conservar únicamente los bordes de Canny que caen dentro del trapecio de circulación (`roi_edges`).

---

### 3. Detección de segmentos con Transformada de Hough Probabilística

Sobre los bordes filtrados por la ROI (`roi_edges`), se aplica `cv2.HoughLinesP` para obtener segmentos rectos expresados por sus extremos `(x1, y1, x2, y2)`:

| Parámetro | Valor utilizado | Justificación |
|---|---|---|
| `rho` | `1` píxel | Resolución espacial de un píxel en el acumulador |
| `theta` | `π / 180` rad (`1°`) | Resolución angular de un grado |
| `threshold` | `45` votos | Exige suficiente evidencia colineal para descartar ruido corto |
| `lines` | `np.array([])` | Array vacío requerido por la interfaz indicada en la consigna |
| `minLineLength` | `max(30, int(0.04 × H))` | Descarta trazos demasiado breves (juntas transversales o manchas) |
| `maxLineGap` | `max(15, int(0.02 × W))` | Enlaza trazos cercanos pertenecientes a una misma marca discontinua |

Como etapa visual intermedia (`segment_preview`), todos los segmentos devueltos se dibujan en amarillo `(0, 255, 255)` sobre la imagen de bordes enmascarados para verificar que correspondan a las marcas viales.

---

### 4. Filtrado geométrico, agrupación y ajuste del carril

A partir de los segmentos de Hough, el módulo `deteccion.py` (`fit_side_line` y `detect_lane`) resuelve la identificación separada de los límites izquierdo y derecho del carril propio:

1. **Filtrado por pendiente y proyección en la base:**
   - Se descartan segmentos verticales (`dx == 0`) o con pendiente excesiva (`|slope| > 4.0`).
   - Aprovechando la perspectiva de la cámara fija (donde `y` crece hacia abajo), el límite **izquierdo** debe tener pendiente negativa (`slope < -0.35`) y el **derecho** pendiente positiva (`slope > 0.35`).
   - Cada segmento se proyecta hasta la base del cuadro (`y = H - 1`) para obtener su intersección horizontal `x_at_bottom`: se aceptan candidatos entre `0.08 × W` y `0.50 × W` para la izquierda (posición objetivo `0.28 × W`), y entre `0.50 × W` y `0.98 × W` para la derecha (posición objetivo `0.72 × W`).

2. **Agrupación por consistencia espacial y puntuación:**
   - Como una línea discontinua genera múltiples segmentos colineales y pueden coexistir líneas de carriles vecinos, se agrupan los candidatos cuya proyección `x_at_bottom` diste como máximo `0.06 × W` respecto de cada segmento ancla.
   - Cada grupo se puntúa según `longitud_total / (1.0 + 3.0 × distancia_relativa_a_target_x)`, priorizando conjuntos de segmentos largos y cercanos a la ubicación esperada del carril propio.

3. **Regresión lineal ponderada y validación final:**
   - Con los extremos de todos los segmentos del grupo ganador se ajusta una única recta mediante `np.polyfit` de grado `1`, ponderando cada par de puntos por `sqrt(longitud)` para dar mayor peso a los segmentos largos y estables.
   - La recta ajustada se evalúa desde la base (`y_bottom = H - 1`) hasta `y_top = int(0.58 × H)` y se valida que conserve el signo de pendiente correcto, que ambos extremos queden dentro del ancho del cuadro y que la base permanezca en su mitad correspondiente (`x_bottom < W/2` a la izquierda, `x_bottom > W/2` a la derecha).

4. **Marcado de salida y estado de detección:**
   - En `detect_lane`, las rectas válidas se trazan sobre el cuadro original en **color azul** (`(255, 0, 0)` en BGR, grosor `5`), generando `annotated`, que es el cuadro limpio que se guarda en el video MP4 de salida.
   - En paralelo se genera `result_preview`, agregando una barra superior con el estado de detección (`2 limites detectados`, `1 limite detectado` o `No se detectaron limites`) para inspección en pantalla.

---

### 5. Visualización de etapas y reporte cuantitativo

Para cumplir con la consigna de informar y mostrar los resultados de cada etapa relevante, el módulo `visualizacion.py` implementa dos salidas complementarias:

1. **Grilla visual 3 × 3 (`make_stage_view`):** cuando se ejecuta con ventana gráfica, arma un mosaico en tiempo real con 9 paneles titulados y anotados con sus mediciones del cuadro actual:

   | Panel | Contenido mostrado | Dato cuantitativo informado |
   |---|---|---|
   | `1 - Video original` | Cuadro fuente RGB/BGR | Resolución (`ancho × alto` px) |
   | `2 - Escala de grises` | Imagen en luminancia (`gray`) | Media de intensidad (`0–255`) |
   | `3 - Suavizado Gaussiano` | Resultado de `GaussianBlur` (`blurred`) | Tamaño de kernel (`5 × 5`) y media de intensidad |
   | `4 - Bordes Canny` | Mapa binario de bordes (`edges`) | Píxeles de borde y porcentaje sobre el cuadro |
   | `5 - Mascara de la ROI` | Trapecio binario generado con `fillPoly` | Porcentaje de superficie cubierta por la ROI |
   | `6 - Bordes dentro de la ROI` | Intersección `edges` ∩ `roi_mask` | Cantidad de píxeles de borde conservados |
   | `7 - Segmentos HoughP` | Segmentos detectados en amarillo | Cantidad de segmentos y umbral usado (`45`) |
   | `8 - Limites del carril` | Cuadro con líneas azules y barra de estado | Estado de detección y coordenadas `x` en la base |
   | `9 - Resumen de resultados` | Panel textual (`_make_report_panel`) | Síntesis consolidada de todas las métricas del cuadro |

2. **Métricas y reporte en terminal (`summarize_results` y `format_console_report`):** calcula para cada cuadro los valores mínimo, máximo y medio de intensidad en grises y tras el suavizado gaussiano, la cantidad y porcentaje de bordes Canny, el área cubierta por la ROI, los bordes conservados dentro de la máscara, el número de segmentos de HoughP y la posición `x` estimada en la base para ambos límites. El script principal imprime este informe en la terminal en el cuadro `1` y luego periódicamente cada `round(fps)` cuadros (aproximadamente una vez por segundo de video).

---

### Resultados y funcionamiento del sistema

El flujo completo en el script principal (`process_video`) procesa ambos videos (`ruta_1.mp4` y `ruta_2.mp4`) respetando la resolución y la tasa de cuadros por segundo (FPS) originales mediante `cv2.VideoWriter` con códec `mp4v`:

- **Salida en disco (Punto B):** los videos generados en `salidas/` conservan los cuadros originales únicamente con ambas líneas del carril resaltadas en azul (`annotated`), sin superponer paneles ni textos de diagnóstico.
- **Control e inspección interactiva (Punto A):** el script admite `--start-paused` (inicia detenido en el primer cuadro para revisar etapa por etapa, avanzando cuadro a cuadro con `n`, pausando/reanudando con `espacio` y finalizando con `q`), `--no-display` (ejecución sin interfaz gráfica con informe completo en consola) y `--output-dir` para elegir el directorio de salida.

---

### Conclusiones

La combinación de un suavizado gaussiano `5 × 5`, el detector de bordes de Canny y una máscara trapezoidal de región de interés resulta eficaz para reducir el problema de detección a los bordes estrictamente contenidos dentro de la calzada, eliminando la mayor parte de los distractores del entorno sin costo computacional elevado.

El uso de `cv2.HoughLinesP` parametrizado en proporción a la resolución del cuadro, junto con el filtrado por signo de pendiente, la agrupación por proyección en la base y la regresión lineal ponderada (`np.polyfit`), permite unificar trazos discontinuos en una sola recta continua por lado y discriminar el carril propio frente a marcas de carriles vecinos. Además, la integración de la grilla `3 × 3` y las métricas cuantitativas por consola facilita la validación objetiva de cada etapa del pipeline.

Como alcance y limitación del enfoque, los vértices de la ROI (`0.56 × H`) y las zonas objetivo (`0.28 × W` y `0.72 × W`) asumen una cámara fija centrada apuntando al frente y tramos de ruta con curvatura moderada; ante curvas cerradas o cambios bruscos de carril sería necesario reemplazar el ajuste lineal por un modelo polinómico de segundo grado o incorporar seguimiento temporal entre cuadros consecutivos.
