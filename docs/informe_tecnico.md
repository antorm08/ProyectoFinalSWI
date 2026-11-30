# Informe técnico de desarrollo: CommerceAI

**Curso:** Software Inteligente · **Versión:** avance documentado al 24 de noviembre de 2026.

CommerceAI es un prototipo web para analizar operaciones de comercio electrónico. Su objetivo es apoyar decisiones
de logística, catálogo y atención al cliente sin exigir que el usuario ejecute scripts o entrene modelos desde la
interfaz. Este informe cubre las cuatro secciones solicitadas en el
[enunciado del trabajo final](../Enunciado%20Trabajo%20Final.pdf). Los resultados del experimento histórico se
distinguen de los obtenidos con los artefactos de la demo, registrados en la
[auditoría de activación](auditoria_final_modulos.md#activación-en-featurecompletar-modulos-ia).

## 1. Descripción de funcionalidades de la aplicación

El **panel general** (`/`) muestra 30 días de histórico y 14 de pronóstico de pedidos, enlaza las cinco herramientas
y permite consultar cuáles de los archivos de datos y modelos detecta el sistema. La presencia de un archivo no
demuestra por sí sola que un modelo cargue o que sus predicciones sean precisas.

| Requisito del enunciado | Funcionalidad y problema atendido | Entrada y resultado visible |
|---|---|---|
| Predicción de un problema real | **Tiempo de entrega** (`/retrasos`): anticipar cuánto podría tardar un pedido. | Datos del pedido, origen, destino y fecha o contexto de compra → duración en días y, si se ingresa una fecha, fecha aproximada de llegada. |
| Predicción con series temporales | **Pronóstico de demanda** (`/demanda`): estimar el volumen diario para planificar personal y capacidad logística. | Horizonte de 7 a 90 días en la interfaz y nivel de banda → histórico, valores pronosticados en gráfico y tabla, y banda diaria si hay modelo entrenado. |
| Clasificación de imágenes | **Catalogación inteligente** (`/smartretail/catalogacion`, versión actual): sugerir la categoría de un producto fresco (fruta o verdura) a partir de su foto. Versión histórica: **Clasificación visual** de prendas (`/productos`). | Foto del producto o una de las seis fotos de ejemplo → categoría sugerida o aviso de revisión manual, tres alternativas con su puntuación y opción de corregir o rechazar. |
| Clustering | **Segmentación de vendedores** (`/vendedores`): detectar perfiles con diferencias comerciales y logísticas. | Indicadores históricos de vendedores de Olist → tres perfiles con tamaño y métricas promedio, más gráfico y tabla de vendedores. |
| Resumen de un texto extenso | **Resumen de reseñas** (`/resenas`): condensar texto pegado o identificar opiniones recurrentes en muchos comentarios. | Texto libre o selección por vendedor, categoría o toda la plataforma → frases representativas y temas; con Olist también se muestran indicadores, reclamos, elogios y un resumen ejecutivo. |

Por ejemplo, un responsable de operaciones puede consultar la demanda histórica proyectada, revisar el segmento
con mayor retraso y contrastar sus observaciones con las reseñas. Son consultas independientes: el sistema no
encadena automáticamente los modelos ni atribuye una causa a las coincidencias entre ellos.

## 2. Arquitectura del software inteligente

### 2.1 Visión general

```text
Navegador: React + TypeScript
    |  HTTP: parámetros o JSON; multipart para imágenes
    v
FastAPI: rutas /api/* y validación de entradas
    |
    v
Servicios Python: ETA | demanda | imágenes | vendedores | resumen
    |                              |
    v                              v
CSV de Olist (cuando aplica)      Artefactos locales de modelos entrenados
                                   ^
                                   |
                         ml/: preparación, entrenamiento y evaluación
                         sobre Olist o Fashion-MNIST
```

El entrenamiento se realiza fuera de las solicitudes. Al consultar una pantalla, el frontend envía la entrada
a la API, el servicio carga los datos o el artefacto requerido y devuelve el resultado en JSON. El navegador
presenta la respuesta; no ejecuta el modelo. TextRank calcula el resumen al recibir el texto y no depende
de un archivo de pesos.

### 2.2 Frontend (React + TypeScript)

[`frontend/src/`](../frontend/src/) contiene el panel y una pantalla por módulo. React Router gestiona la
navegación; los formularios y el cliente HTTP en [`api/client.ts`](../frontend/src/api/client.ts) reciben las
entradas y conectan las vistas con FastAPI. Recharts representa el pronóstico y la dispersión de vendedores;
Tailwind CSS se usa para la presentación adaptable a escritorio, tableta y móvil. Vite sirve la aplicación en
desarrollo y compila el frontend para su despliegue.

### 2.3 Backend / API (FastAPI)

[`backend/app/main.py`](../backend/app/main.py) registra las rutas HTTP. Los contratos de entrada y salida
se definen con Pydantic para los endpoints que los declaran en [`schemas.py`](../backend/app/schemas.py);
[`services/`](../backend/app/services/) concentra la preparación de entradas, inferencia y armado de resultados.
[`db/olist.py`](../backend/app/db/olist.py) carga los CSV con pandas y conserva los datos en caché por proceso.
La versión actual no necesita una base de datos relacional. La documentación interactiva de la API
está disponible en `http://localhost:8000/docs` cuando el backend está en ejecución.

| Componente | Endpoint principal | Datos o artefactos que usa al atender la consulta |
|---|---|---|
| Panel | `GET /api/health`, `GET /api/demand/forecast` | Estado de archivos y salida del servicio de demanda. |
| Tiempo de entrega | `POST /api/delay/predict-duration` | Datos del formulario y `delivery_regression_experimental.joblib`. |
| Demanda | `GET /api/demand/forecast` | `demand_model.joblib`; sin él, estimación provisional identificada como tal. |
| Imágenes (actual) | `POST /api/smartretail/v1/catalogo/clasificar` | Imagen recibida y `data/smartretail/frescos-v1/` (`modelo.pt`, `evaluacion.json`, `manifest.json`). |
| Imágenes (histórica) | `POST /api/products/classify` | Imagen recibida y `product_cnn.pt`. |
| Vendedores | `GET /api/sellers/clusters`, `POST /api/sellers/assign` | `seller_clusters.csv` para consultar segmentos y `seller_kmeans.joblib` para asignar métricas vía API. |
| Reseñas | `POST /api/reviews/summarize`, consultas `GET /api/reviews/*` | Texto ingresado o CSV de Olist, según el modo. |

El sistema puede ejecutarse en local o mediante [`docker-compose.yml`](../docker-compose.yml), que separa
frontend y API y monta datos y artefactos en modo de solo lectura. Los datasets y los artefactos entrenados
no se versionan en Git; el código por sí solo no reproduce todas las pantallas con resultados entrenados.
La [guía de activación](auditoria_final_modulos.md#preparar-otra-instalación) documenta cómo prepararlos.

### 2.4 Componentes de IA

#### 2.4.1 Tiempo de entrega

**Problema y datos.** Estimar los días transcurridos desde la compra hasta la entrega. De 99.441 pedidos de
Olist se obtuvieron 96.470 pedidos entregados elegibles con fechas válidas. Se construyó una fila por pedido
y se hizo la separación temporal por fecha de compra, teniendo en cuenta cuándo estaba disponible la fecha
real de entrega. El conjunto describe pedidos entregados: no permite estimar si un pedido será cancelado o
no llegará.

**Método.** El `HistGradientBoostingRegressor` de scikit-learn combina árboles para predecir una duración
continua. Usa precio, flete, peso, cantidad de artículos, mes y día de la semana, estado brasileño de origen
y de destino y un indicador de si ambos coinciden. El preprocesamiento codifica las variables categóricas
y trata el peso cero como faltante. El plazo prometido, las reseñas y el resultado final no son entradas
del modelo.

**Evaluación.** MAE de 4,60 días en desarrollo; en la revisión retrospectiva de agosto de 2018, MAE de 3,31
y RMSE de 4,33 días. En esa cohorte el MAE fue menor que el de predecir la mediana histórica (4,59 días),
pero el modelo subestimó las entregas largas y no se ha evaluado en una muestra externa nueva. El MAE
es un error medio, no un margen de error por pedido.

**Integración.** Con fecha de compra, el servicio devuelve la duración y una fecha aproximada de llegada;
sin ella, solicita mes y día de la semana y solo devuelve la duración. Si falta el artefacto aprobado o
no se puede cargar, responde `503` sin inventar una estimación. El endpoint histórico de clasificación de
riesgo de retraso es independiente y no alimenta el formulario. Véanse la
[evaluación](evaluacion_tiempo_entrega.md) y la [evidencia de integración](integracion_tiempo_entrega.md).

#### 2.4.2 Series temporales – serie diaria, SARIMAX, validación (MAE, MASE, cobertura)

**Problema.** Un operador logístico necesita saber cuántos pedidos entrarán cada día de las próximas semanas para
dimensionar almacén, personal de preparación y contratación de transporte. Para esa decisión conviene mostrar
la incertidumbre diaria junto con el pronóstico, sin interpretar la banda como una garantía.

**Datos.** Serie diaria de **pedidos creados** a partir de `order_purchase_timestamp` de Olist, de cualquier estado.
Filtrar por entregados introduciría sesgo de supervivencia: un pedido cancelado también fue demanda.

**La ventana no se fija a mano.** La serie completa son 774 días con 140 sin ningún registro, y el archivo no termina
de golpe sino que se agota: desde el 2018-08-22 los conteos caen 187, 144, 99, 69, 67, 44, 14, 4, 1, 0 cuando el nivel
de agosto era 250-320. Dos reglas la recortan: un *hueco de cobertura* es una racha de días sin pedidos (un cero
rodeado de actividad no es demanda nula), y la *cola truncada* se detecta por caída de la media móvil de 7 días,
retrocediendo después hasta el comienzo del descenso. Resultado: **2017-01-05 a 2018-08-18, 591 días, 97.687 pedidos y
ningún cero**. El recorte importa: con la cola dentro, el error del tramo de prueba subía de 41 a 78 pedidos/día
porque el modelo "predecía" una caída que era de recolección y no de demanda.

**Modelo.** SARIMAX en escala bruta con estacionalidad semanal y exógenas de calendario:

| Elemento | Valor | Función |
|---|---|---|
| Orden no estacional | (2, 1, 2) | Tendencia y memoria corta; `d = 1` por contraste ADF y KPSS |
| Orden estacional | (1, 1, 1)[7] | Ciclo semanal: el lunes se parece al lunes anterior |
| Exógenas | `festivo`, `black_friday`, `black_friday_cola` | Fechas conocidas de antemano, declaradas como tabla |
| Transformación | ninguna | `log1p` se probó y empeoró en las dos familias |

La especificación salió de recorrer **288 combinaciones** sin ningún fallo de ajuste, organizadas en cuatro familias
según escala y uso de exógenas. El AIC filtra dentro de cada familia, que es donde es comparable, y el backtesting
decide entre ellas. **El AIC elige mal**: su ganador pronostica peor que el baseline (relMAE 1,013), porque mide
ajuste dentro de la muestra y no capacidad de pronóstico.

**Validación** (`ml/evaluate_demand.py`): ocho orígenes móviles con ventana expansiva, horizonte de 28 días y paso de
14 (224 predicciones con fechas solapadas), más un tramo reservado de 28 días reutilizado en la activación. La referencia es
**repetir la última semana**, que es exactamente lo que hace la aplicación sin modelo entrenado. La métrica principal
es el **MAE relativo** a ese baseline: vale 1 para él, y por debajo de 1 el modelo aporta.

**Resultados en desarrollo** (8 ventanas de 28 días):

| Modelo | MAE | MASE | relMAE | Gana a / 8 |
|---|---:|---:|---:|---:|
| *Repetir la última semana (baseline)* | 48,67 | 1,476 | 1,000 | 0 |
| **Media por día de la semana** | **40,98** | **1,243** | **0,842** | **6** |
| **SARIMAX(2,1,2)(1,1,1)[7] con calendario** | 42,68 | 1,294 | 0,866 | 5 |
| SARIMA(1,1,1)(1,0,1)[7] | 46,75 | 1,420 | 0,954 | 4 |
| Holt-Winters aditivo | 50,31 | 1,526 | 1,039 | 2 |

![MAE por origen](resultados_demanda/backtest_por_origen.png)

**La banda no sale del modelo, sale de los errores medidos.** El intervalo teórico de statsmodels prometía un 80 % y
cubría el **62 %**; otras especificaciones tenían el defecto contrario, bandas tan anchas que cubrían el 92 % y no
informaban de nada. La banda activa se construye con los cuantiles empíricos del error relativo observado en el
backtesting, por bloques semanales del horizonte. En el tramo reservado la cobertura sube de **46 % a 75 %** frente al
80 % nominal. La mediana del error pasa de +5 % a los pocos días a −23 % a los tres meses, y la banda recoge esa
asimetría; la teórica, simétrica por construcción, no podía.

**Resultados históricos en el tramo reservado** (2018-07-22 a 2018-08-18): MAE 60,99, MASE 1,740, relMAE **1,229**, cobertura del
80 % → **75,0 %**. En esa ventana el modelo pierde contra el baseline por un cambio de nivel real: julio promedia 203
pedidos/día y los dieciocho primeros días de agosto promedian 284, con picos de 370. Una ventana de 28 días no arbitra
entre modelos: en los ocho orígenes de desarrollo el relMAE del mismo modelo va de 0,60 a 1,14. Por eso el criterio de
aceptación juzga la precisión sobre el promedio de las ocho ventanas (0,866 < 1 ✅) y reserva el tramo final para lo
que sí permite observar la cobertura en días que no produjeron la calibración (75 %).

La corrida que generó el artefacto activo obtuvo MAE 46,29 y RMSE 57,54 pedidos/día frente a 49,64 y 63,34
del baseline, con cobertura de 82,14 % para el 80 % nominal. Es el mismo corte, no evidencia nueva de
generalización. Véanse [las métricas del bundle](demanda_metricas.json).

**Integración en la aplicación.** `GET /api/demand/forecast?horizonte=&historico=&nivel=` devuelve el histórico
reciente y el pronóstico; con modelo entrenado cada punto futuro lleva `inferior` y `superior`, y la respuesta incluye el modelo, el ancla
temporal, la ventana de entrenamiento y las métricas medidas. El horizonte está acotado a **90 días** porque la
ventana útil tiene unas 84 semanas, insuficientes para estudiar de forma sólida un patrón anual. El artefacto guarda
la especificación y los parámetros, y el servicio reconstruye el modelo con `SARIMAX(...).smooth(params)` sin
volver a ajustarlo. Si falta un artefacto compatible, usa la última semana de Olist como referencia provisional;
si tampoco dispone del histórico, la demo identifica la serie sintética como tal. Tanto SARIMAX como el modo
provisional sobre Olist parten del **18 de agosto de 2018**, no de la fecha actual. La banda es diaria: sumar sus
extremos no da un intervalo validado del total.

**Limitaciones.** Una regla trivial —la media por día de la semana— pronostica mejor que cualquier SARIMA probado
(0,842 frente a 0,866); no se ha desplegado porque no produce intervalos reconstruibles por el servicio, y darle una
banda empírica es la primera recomendación de trabajo futuro. Queda autocorrelación significativa en el retardo
semanal (Ljung-Box p = 0,011), señal de que el término estacional no agota la estructura de la semana. El Black Friday
de 2017 multiplicó por ocho un día normal y ocurre una sola vez en la serie: la exógena sabe qué día cae, no cuánto
sube. Análisis completo: `docs/evaluacion_demanda.md`.

**Pruebas.** `ml/tests/test_demand.py` (32 casos: construcción de la serie, reglas de ventana, baselines, ausencia de
fuga entre orígenes, métricas y calendario) y `ml/tests/test_demand_api.py` (29 casos: artefacto, banda calibrada,
contrato HTTP y degradación a modo provisional). Ninguna optimiza un SARIMAX. En el frontend, pruebas E2E de la
pantalla en cuatro tamaños con auditoría de accesibilidad.

#### 2.4.3 Clasificación de imágenes – transfer learning (MobileNetV2) y CNN (Fashion-MNIST)

El componente tiene dos versiones. La **actual** es la catalogación de productos frescos de SmartRetail Perú (M3,
`/smartretail/catalogacion`). La **histórica** es la clasificación de prendas de CommerceAI (`/productos`), que se
conserva como regresión. Su descripción completa aparece después de la versión actual.

##### Versión actual: catalogación de productos frescos (SmartRetail M3)

**Problema.** En una bodega, un mercado o un pequeño minimarket peruano, registrar productos sin código de barras
(frutas y verduras a granel) obliga a elegir la categoría a mano. El componente **sugiere la categoría a partir de una
foto** del producto. La sugerencia siempre es revisable: el usuario puede aceptarla, corregirla o rechazarla, y no se
guarda nada. No identifica marcas, variedades, madurez, calidad, precio ni peso.

**Datos.** Grocery Store Dataset (ver §2.5): fotos naturales tomadas con móvil en supermercados, con fondos, luces y
envases reales. Se usan **8 categorías** gruesas: manzana, melón, naranja, pera, mandarina tipo satsuma, pimiento
morrón, papa y tomate. Antes de entrenar se excluyeron por su significado la sandía (estaba dentro de *Melon*) y el
camote (dentro de *Potato*). Se respetan las particiones oficiales: **914 fotos de entrenamiento, 80 de validación y
868 de test**. Una auditoría previa comprobó que no hay archivos duplicados entre particiones, ni por bytes ni por
píxeles, y no encontró casi duplicados (dHash ≤ 4).

**Preprocesado** (`backend/app/services/smartretail/fresh_input.py`, compartido por entrenamiento e inferencia):

1. Comprueba que el archivo sea realmente JPEG o PNG, no solo por su extensión.
2. Corrige la orientación EXIF y convierte a RGB.
3. Rellena la imagen a cuadrado sin deformarla y la escala a **160 × 160 px**.
4. La normaliza con la media y la desviación de ImageNet.

**Modelos comparados** (`ml/smartretail/vision_train.py`, protocolo congelado en `docs/smartretail/vision_protocol.json`):

| Método | Idea | Papel |
|---|---|---|
| Clase mayoritaria | Siempre responde la clase más frecuente en entrenamiento | Línea base mínima |
| Regresión logística de color | Histogramas RGB y medias de color por cuadrante | Comprueba si basta con el color |
| MobileNetV2 con cabeza entrenada | Red convolucional preentrenada en ImageNet, congelada; solo se entrena la última capa (8 salidas) | *Transfer learning* clásico |
| MobileNetV2 con ajuste parcial | Además de la cabeza, reentrena los dos últimos bloques convolucionales | Adapta más la red, con más riesgo de sobreajuste |

MobileNetV2 es una CNN ligera de 2,2 millones de parámetros, pensada para móviles y CPU. Con menos de mil fotos no
es viable entrenar una red desde cero; reutilizar los filtros aprendidos en ImageNet (bordes, texturas y formas) sí lo es.

**Regla de selección, fijada antes de ver el test.** Se elige el mejor F1 macro en **validación**. Para aprobar, el
modelo necesita:

- F1 macro de al menos 0,70;
- un recall de al menos 0,40 en cada clase;
- una mejora de al menos 0,04 sobre la logística de color.

Si el ajuste parcial supera a la cabeza congelada por menos de 0,015, se prefiere la cabeza, que es más simple. El test
solo se usa para informar.

**Resultados.** Se entrenó en dos equipos con el mismo código, los mismos datos (huella verificada) y la misma pareja
Torch 2.14.1 / torchvision 0.29.1 en CPU:

| Método | F1 macro en validación (Intel i5-8300H) | F1 macro en validación (AMD Ryzen 5 3600) | F1 macro en test | Accuracy en test |
|---|---:|---:|---:|---:|
| Clase mayoritaria | 0,054 | 0,054 | 0,060 | 31,8 % |
| Logística de color | 0,338 | 0,338 | 0,454 | 49,5 % |
| MobileNetV2, cabeza entrenada | 0,893 | 0,893 | **0,839** | **86,6 %** |
| MobileNetV2, ajuste parcial | **0,932** | 0,849 | 0,849 / 0,844 | 87,9 % / 87,9 % |

Los dos modelos MobileNetV2 superan ampliamente a las líneas base. La cabeza congelada se reproduce **bit a bit** en
ambos equipos. El ajuste parcial, en cambio, es **inestable**: con tres semillas su F1 en validación fue
0,932 / 0,920 / 0,924 en un equipo y 0,849 / 0,916 / 0,940 en el otro. La causa es que solo hay 80 fotos de validación
(5 por clase en algunas categorías), así que pocas fotos mueven mucho la métrica. Por eso la regla eligió el ajuste
parcial en el primer equipo y la cabeza congelada en el segundo. En test la diferencia entre ambos es mínima (F1 0,849
frente a 0,839). Las cifras por clase que siguen corresponden al modelo instalado en la demo (cabeza congelada):

| Clase | Precisión | Recall | F1 | Fotos de test |
|---|---:|---:|---:|---:|
| Manzana | 0,895 | 0,924 | 0,909 | 276 |
| Melón | 0,951 | 0,907 | 0,928 | 107 |
| Naranja | 0,533 | 0,714 | 0,611 | 56 |
| Pera | 0,802 | 0,750 | 0,775 | 108 |
| Mandarina tipo satsuma | 0,698 | 0,544 | 0,612 | 68 |
| Pimiento morrón | 0,964 | 0,964 | 0,964 | 110 |
| Papa | 0,955 | 0,977 | 0,966 | 43 |
| Tomate | 0,959 | 0,940 | 0,949 | 100 |

La matriz de confusión concentra los errores en dos pares de productos parecidos:

- **Cítricos:** 29 satsumas se clasificaron como naranja y 11 naranjas como satsuma.
- **Pera y manzana:** 24 peras se clasificaron como manzana y 15 manzanas como pera.

La pantalla muestra la matriz completa en **Detalles y evaluación del modelo**.

![Evaluación del modelo en la aplicación](evidencia_catalogacion_frescos/evaluacion-escritorio.png)

**Revisión manual.** Si la puntuación máxima no alcanza un umbral, la API no sugiere categoría (`estado: "revisar"`)
y muestra las tres alternativas. El umbral se eligió **en validación**: es el que deja revisar el menor número de fotos
manteniendo al menos un 90 % de acierto entre las sugerencias aceptadas. En la demo es 0,416:

- **Test:** retiene el 99,4 % de las fotos, con un 86,9 % de acierto.
- **Fotos de productos que no son de las 8 categorías:** solo 12 de 216 bajaron del umbral (por ejemplo, una palta).

Es decir, el umbral **no detecta objetos desconocidos**, y la interfaz lo advierte. Las puntuaciones no están
calibradas. La curva que sigue muestra el compromiso entre cobertura y acierto en test:

| Umbral | Fotos con sugerencia | Acierto entre ellas |
|---:|---:|---:|
| 0,416 (activo) | 99,4 % | 86,9 % |
| 0,70 | 89,5 % | 91,0 % |
| 0,90 | 75,0 % | 94,8 % |

**Integración.** La API está bajo `/api/smartretail/v1/catalogo`:

- `GET /categorias` y `GET /modelo` informan de la taxonomía, las métricas y la matriz.
- `POST /clasificar` recibe la foto como multipart en el campo `imagen` y devuelve `sugerencia` o `revisar`, las tres
  mejores categorías y la cabecera `X-Model-SHA256`.

Límites y errores:

| Caso | Respuesta |
|---|---|
| Foto de más de 5 MiB o de más de 20 megapíxeles | 413 |
| Archivo corrupto o que no es JPEG/PNG | 400 |
| Petición sin el campo `imagen` | 422 |
| Modelo ausente o cuyas huellas no coinciden | 503 (nunca una clase por defecto) |

Antes de cargar el modelo, el backend comprueba la huella SHA-256 de `modelo.pt` y de su informe contra `manifest.json`.
Para servir solo necesita Torch, no torchvision. Una clasificación completa (decodificar y ejecutar el modelo) tarda una
mediana de **14 ms** en CPU con 4 hilos.

![Sugerencia con una foto de ejemplo](evidencia_catalogacion_frescos/resultado-ejemplo-escritorio.png)

**Limitaciones.**

- **No está validado en Perú.** Las fotos de Grocery se tomaron en supermercados suecos. Hay un protocolo opcional para
  evaluar el modelo con fotos de comercios peruanos (apartado final de `docs/smartretail/catalogacion.md`).
- **Taxonomía cerrada y corta.** Faltan productos peruanos habituales como plátano, palta, limón o cebolla.
- **El test ya se había consultado** en un estudio de viabilidad anterior, así que se presenta como "test revisitado"
  y no como evaluación independiente.

Detalle completo: `docs/smartretail/catalogacion.md`.

**Pruebas.**

- `ml/tests/test_smartretail_fresh.py`: 8 pruebas que cubren preprocesado, límites, artefactos manipulados, la API real
  y la paridad con TorchScript.
- `frontend/tests/smartretail-fresh.spec.ts`: 3 casos E2E en 4 tamaños de pantalla, con auditoría de accesibilidad.
  Usan las fotos de ejemplo incluidas en `frontend/public/ejemplos-frescos/`.

##### Versión histórica: clasificación de prendas con Fashion-MNIST (CommerceAI)

**Problema.** En un marketplace, cada vendedor publica productos con una categoría que a menudo falta o es incorrecta.
El componente propone automáticamente la categoría de un producto a partir de su foto, para agilizar el alta en el
catálogo y detectar productos mal categorizados.

**Datos.** Fashion-MNIST (ver §2.5): 70 000 imágenes en gris de 28 × 28 px de productos de Zalando, en 10 categorías
equilibradas: camiseta/top, pantalón, jersey, vestido, abrigo, sandalia, camisa, zapatilla, bolso y botín.

**Modelo.** Red neuronal convolucional (CNN) implementada en PyTorch:

| Capa | Salida | Función |
|---|---|---|
| Entrada | 1 × 28 × 28 | Imagen en gris normalizada (media 0,2860, desviación 0,3530) |
| Conv 3×3 (32) + BatchNorm + ReLU + MaxPool | 32 × 14 × 14 | Bordes y texturas |
| Conv 3×3 (64) + BatchNorm + ReLU + MaxPool | 64 × 7 × 7 | Formas: mangas, cuellos, suelas, asas |
| Flatten + Dropout (0,3) + Dense (128) + ReLU | 128 | Combinación de rasgos; el dropout reduce el sobreajuste |
| Dense (10) + softmax | 10 | Probabilidad de cada categoría |

En total, 421 834 parámetros entrenables. La arquitectura es deliberadamente compacta: entrena en CPU en ~15 min y clasifica
una imagen en ~2 ms (preprocesado incluido, CPU Ryzen 5 3600), suficiente para la resolución de 28 × 28 px.

**Entrenamiento y validación** (`ml/train_products.py`):

- Del conjunto oficial de entrenamiento (60 000) se separa una **validación estratificada de 6 000** imágenes (semilla 42).
  El **test oficial (10 000)** solo se usa una vez, al final, para que la métrica publicada no esté sesgada.
- Optimizador Adam (tasa 0,001, lote 128), con reducción de la tasa a la mitad cuando la validación se estanca.
  **Early stopping**: se conserva la época con mejor accuracy de validación (máximo 20; paciencia 4).
- Aumento de datos: volteo horizontal y pequeñas traslaciones y cambios de escala, para tolerar prendas no centradas.
- El modelo se exporta como TorchScript (`backend/app/models/product_cnn.pt`), con verificación de que el archivo recargado
  reproduce las predicciones. Protocolo, historial y métricas: `docs/clasificacion_productos_metricas.json`.

**Resultados históricos en test** (10 000 imágenes no vistas, no atribuibles a la CNN instalada):

| Métrica | Valor |
|---|---:|
| **Accuracy** | **92,46 %** (objetivo ≥ 91 %) |
| F1 macro | 0,924 |
| Accuracy en validación (época 20 de 20) | 92,77 % |

La versión instalada obtuvo **92,14 % de accuracy**, **0,92138 de precisión macro**, **0,92140 de recall macro**
y **0,92127 de F1 macro**. Su [manifiesto](clasificacion_productos_metricas.json) incluye la matriz de confusión
y el SHA-256 comprobado en la respuesta de FastAPI. Los resultados por clase del párrafo siguiente son históricos.

Las mejores categorías son pantalón (F1 0,994), bolso (0,989) y sandalia (0,986). La más difícil es **camisa** (F1 0,773):
la matriz de confusión muestra que los errores se concentran entre prendas de torso, cuya silueta a 28 × 28 px apenas
difiere (camiseta → camisa: 100 casos; camisa → camiseta: 87; camisa → abrigo: 72). Entre los errores con más confianza
aparecen además etiquetas dudosas del propio dataset.

![Matriz de confusión del experimento histórico en test](resultados_clasificacion_productos/matriz_confusion.png)

**Confianza y aviso de revisión.** La puntuación máxima de softmax no es una probabilidad de acierto calibrada.
La aplicación muestra una advertencia cuando esa puntuación es inferior a **0,70**. En la evaluación histórica,
el 90 % de las predicciones se habría mostrado sin aviso, con un 97 % de acierto en ese subconjunto. Esos porcentajes
no se atribuyen al artefacto actual ni se extrapolan a fotos de catálogo.

**Integración en la aplicación.** El endpoint `POST /api/products/classify` recibe la imagen (multipart, campo `imagen`,
hasta 5 MB) y devuelve la categoría, la confianza, las tres categorías más probables y el indicador `baja_confianza`.
Antes de clasificar, `product_service.preprocess` adapta cualquier foto al formato de Fashion-MNIST:

1. Corrige la orientación EXIF, compone la transparencia sobre blanco y convierte a escala de grises.
2. Estima el fondo con los bordes de la imagen; si es claro la invierte (Fashion-MNIST usa prenda clara sobre negro).
3. **Recorta la imagen a la prenda**, la rellena a cuadrado y la escala a 28 × 28 px, igual que se construyó el dataset.

Los archivos que no son imágenes o están dañados se rechazan (400), igual que los que superan el tamaño (413). Si no se
distingue ninguna prenda (imagen lisa), la API responde 422 en lugar de inventar una categoría.

**Robustez (experimento histórico).** El recorte mejoró la clasificación cuando la prenda ocupaba una parte
pequeña del encuadre. Se usaron 2 000 imágenes de test transformadas para simular fotos (`ml/evaluate_products.py`):

| Escenario | Sin recorte | Con recorte |
|---|---:|---:|
| Foto de catálogo: 280 px, color, fondo blanco | 91,6 % | 92,0 % |
| Prenda ocupando el 33 % del encuadre | 15,2 % | 92,5 % |
| Fondo gris con ruido, prenda al 50 % | 17,5 % | 90,2 % |

**Limitaciones.** El modelo solo conoce siluetas en gris sobre fondo uniforme: fotos con fondos con textura, personas o
varias prendas degradan el resultado. Es un clasificador de conjunto cerrado (cualquier objeto recibe una de las 10
categorías) y no distingue detalles finos como colores o estampados. Análisis completo: `docs/evaluacion_productos.md`.

**Pruebas.** `ml/tests/test_products.py` (24 pruebas: preprocesado, servicio, API, coherencia con el entrenamiento y
modelo real) y pruebas E2E con Playwright de la página de clasificación en cuatro tamaños de pantalla, con auditoría de
accesibilidad.

#### 2.4.4 Clustering – métricas por vendedor, K-Means y Silhouette

**Problema y datos.** Un marketplace puede usar perfiles históricos para identificar vendedores que podrían
necesitar soporte logístico. Se agruparon los artículos de pedidos elegibles por par vendedor–pedido antes
de calcular los indicadores. Esto evita contar varias unidades del mismo pedido como varias experiencias
de entrega. Se exigieron al menos cinco pedidos elegibles por vendedor; quedaron **1.766** vendedores.

**Método.** K-Means agrupa sin etiquetas previas usando cinco variables: número de pedidos, facturación
de artículos, calificación promedio, proporción de entregas tardías y duración promedio de entrega.
Se aplica `log1p` a volumen y facturación para reducir el peso de los valores extremos, y `StandardScaler`
a las cinco variables antes de agrupar. Se compararon valores de k de 2 a 8: **k = 3** obtuvo el mayor
Silhouette (**0,3053**), frente a **0,2515** con los cuatro grupos del enfoque anterior.

| Perfil descriptivo | Vendedores | Rasgo observado |
|---|---:|---|
| Alto volumen | 627 | Mayor volumen medio: 127,27 pedidos. |
| Estables | 837 | Menor tasa media de tardanza (2,53 %) y mayor calificación media (4,38/5). |
| Mayor retraso (etiquetado «Logística problemática» en la aplicación) | 302 | Tasa media de tardanza de 18,24 % y duración media de entrega de 17,37 días. |

**Integración y límites.** El entrenamiento exporta el modelo y la tabla de vendedores como un par. La
interfaz muestra estadísticas de los grupos completos; el gráfico y la tabla detallada se limitan a los
300 vendedores con mayor facturación. La asignación por métricas se ofrece solo en la API. El Silhouette
indica una separación moderada; las etiquetas describen promedios, no clases verificadas ni causas.
En pedidos con varios vendedores, una reseña puede asociarse a más de uno y no sirve para atribuir
responsabilidad individual. Véanse los [perfiles y huellas de los artefactos](activacion_vendedores_metricas.json).

#### 2.4.5 Resumen de texto – TextRank, ejemplos de resúmenes

**Problema.** Un marketplace acumula miles de reseñas y nadie puede leerlas todas. El componente resume **qué reclaman y
qué valoran los clientes** de un vendedor, de una categoría o de toda la plataforma, para que el equipo comercial sepa
dónde actuar (por ejemplo, un vendedor cuyos reclamos hablan sobre todo de productos distintos al anuncio).

**Datos.** `olist_order_reviews_dataset.csv` (Olist, §2.5): 99 224 reseñas reales, de las cuales 40 950 tienen comentario
en portugués. Son textos cortos (mediana de 53 caracteres, 1,2 oraciones útiles por comentario) y muy repetitivos: el
12 % de las oraciones aparecen literalmente en otras reseñas. No hace falta extraer datos de la web: el dataset ya trae
las reseñas, su nota (1–5) y el pedido al que pertenecen, que se une con vendedores y categorías.

**Método** (`backend/app/services/summary_service.py`, sin entrenamiento):

1. **Limpieza y segmentación.** Se corrigen saltos de línea y puntuación pegada (“iguais.Paguei”), se divide en oraciones,
   se descartan las de menos de 3 palabras (“Muito bom”) y se agrupan las que son iguales salvo tildes, mayúsculas o
   puntuación. Cada oración conserva **cuántas reseñas la contienen**.
2. **Reclamos y elogios.** Se separan por la nota real del cliente: reclamos (1–2) y elogios (4–5).
3. **Selección de frases: TextRank ponderado + MMR.** Las oraciones se representan con TF-IDF de n-gramas de caracteres
   (3–5), que toleran faltas de ortografía y variaciones de palabras del portugués. Sobre el grafo de similitud (coseno)
   se calcula PageRank con salto aleatorio proporcional a la frecuencia, de modo que lo que dicen muchos clientes pesa más.
   Después, **MMR** (*Maximal Marginal Relevance*, λ = 0,7) elige frases relevantes pero distintas entre sí, y un umbral
   de similitud (0,6) descarta paráfrasis. Para grupos grandes, solo entran al grafo las 400 oraciones más centrales.
4. **Temas.** Un léxico en portugués y español (insensible a tildes) marca 10 temas: plazo de entrega, pedido no recibido,
   pedido incompleto, fidelidad al anuncio, calidad, atención al cliente, cambios y devoluciones, embalaje, precio y
   satisfacción. Se calcula el porcentaje de reclamos que menciona cada tema y se compara con la media de la plataforma.
5. **Resumen ejecutivo en español**, armado con plantillas a partir de los indicadores (nota media, % de reclamos frente a
   la plataforma, temas principales y el tema que más se desvía de la media). No traduce ni inventa contenido.

**Por qué este enfoque.** Las reseñas están en portugués, son cortas y no existen resúmenes de referencia para entrenar un
modelo supervisado. Un modelo abstractivo (mT5 o un LLM) necesitaría GPU o una API externa y podría inventar afirmaciones.
El enfoque extractivo cita frases reales (con su número de repeticiones), responde en menos de medio segundo en CPU y es
auditable. El servicio mantiene la misma interfaz si en el futuro se sustituye por un modelo abstractivo.

**Evaluación** (`ml/evaluate_reviews.py` → `docs/evaluacion_resumen.md`). Al no haber resúmenes humanos de referencia, se
evaluó de dos formas reproducibles:

- **Los temas se validan con hechos de los pedidos que el texto no conoce.** Entre los reclamos, los marcados como
  *pedido no recibido* corresponden a pedidos que realmente no se habían entregado cuando se escribió la reseña en el
  67,8 % de los casos, frente al 26,1 % del resto (*lift* 2,59). Los marcados como *plazo de entrega* llegaron después
  de la fecha estimada en el 44,9 % de los casos, frente al 21,4 % (*lift* 2,10). Los controles (temas sin relación con
  la entrega) no muestran ese efecto (*lift* 0,15–0,38).
- **El método de resumen se compara con alternativas** sobre 120 grupos (reclamos y elogios de los 60 vendedores con más
  reseñas). Las métricas usan una representación por palabras distinta de la del método:

| Método (5 frases) | Cobertura de contenido ↑ | Reseñas representadas ↑ | Temas principales cubiertos ↑ | Redundancia ↓ |
|---|---:|---:|---:|---:|
| Frases al azar | 0,533 | 12,0 % | 59,9 % | 0,065 |
| Más frecuentes | 0,574 | 15,1 % | 59,3 % | 0,096 |
| Centroide TF-IDF | 0,771 | 18,9 % | 60,1 % | 0,453 |
| TextRank clásico | 0,774 | 18,8 % | 60,4 % | 0,429 |
| **TextRank ponderado + MMR (elegido)** | **0,790** | **20,0 %** | **73,6 %** | 0,305 |

El método elegido supera a TextRank clásico en todas las métricas de cobertura y reduce la redundancia: sin MMR, los cinco
reclamos “más representativos” de la plataforma son cinco formas de escribir “não recebi o produto”. El coste es que elige
frases algo más largas (13,1 frente a 10,7 palabras). Las frases al azar repiten menos solo porque no tienen relación
entre sí, pero cubren mucho menos contenido.

**Ejemplo** (toda la plataforma, 5 frases por sección):

> Se analizaron 99.224 reseñas (40.950 con comentario), con una nota media de 4,1 sobre 5. El 15% son reclamos (nota 1–2)
> y el 77% son elogios (nota 4–5). Los reclamos se concentran en: pedido no recibido (28%), atención al cliente (17%) y
> plazo de entrega (17%). Lo más valorado: plazo de entrega (42%) y calidad y estado del producto (12%).
>
> Reclamos frecuentes: “Não recebi o produto.” (×132) · “Ainda não recebi o produto...” (×73) · “Quero meu dinheiro de
> volta” (×30) · “O produto nao foi entregue.” (×27) · “Produto de péssima qualidade.” (×17)

Para un vendedor con nota media de 2,7, el resumen ejecutivo destaca que “fidelidad al anuncio aparece en el 33 % de sus
reclamos (media: 12 %)”, y las frases elegidas lo confirman (“Comprei o produto não veio o modelo que eu queria”). Más
ejemplos en `docs/evaluacion_resumen.md`, §4.

**Integración en la aplicación.**

| Endpoint | Uso |
|---|---|
| `POST /api/reviews/summarize` | Resume un texto pegado (español o portugués) y lista sus temas |
| `GET /api/reviews/seller/{seller_id}` | Indicadores, temas, reclamos y elogios representativos de un vendedor |
| `GET /api/reviews/category/{categoria}` | Lo mismo para una categoría de producto |
| `GET /api/reviews/overview` | Lo mismo para toda la plataforma |
| `GET /api/reviews/options` | Vendedores y categorías con más reseñas, para los selectores |

Los cuatro endpoints que generan resúmenes aceptan `n_oraciones` (1–15 frases por sección).
Las reseñas se preparan una vez por proceso (~2 s) y después cada
consulta de vendedor o categoría tarda menos de 0,5 s. Sin los CSV de Olist, el resumen de texto pegado sigue funcionando
y los demás endpoints responden 404 con un mensaje claro.
En la auditoría se probó el modo manual con un texto de 7.040 caracteres y se obtuvieron las cinco
oraciones solicitadas en el orden del original. Este flujo cumple el requisito de resumir un texto
extenso aun sin usar las reseñas de Olist.

**Limitaciones.** Las frases se citan en portugués, el idioma original. El léxico de temas no entiende ironía ni
negaciones complejas (por eso se valida con datos de pedidos y se publica una muestra para revisión manual). Las reseñas
de nota 3 cuentan en los totales, pero no en reclamos ni en elogios.

**Pruebas.** `ml/tests/test_reviews.py` (17 pruebas: limpieza, temas en portugués y español, TextRank, MMR, indicadores
por grupo, API y datos reales de Olist) y pruebas E2E con Playwright de la página de reseñas en cuatro tamaños de
pantalla, con auditoría de accesibilidad.
### 2.5 Datos (Olist, Fashion-MNIST, Grocery Store Dataset)

#### Olist

El [conjunto público de Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) reúne pedidos reales
del comercio electrónico brasileño. Se usan seis CSV: pedidos, artículos, reseñas, productos, vendedores
y clientes. Las fechas y estados alimentan ETA y demanda; los artículos y vendedores permiten agregar
indicadores; las reseñas y el catálogo permiten analizar texto por ámbito. La
[validación de Olist](validacion_olist.md) documenta cobertura, cruces y trazabilidad de los archivos.
La siguiente tabla resume la construcción de la serie utilizada por demanda.

| | |
|---|---|
| Origen | Olist Store (2018). *Brazilian E-Commerce Public Dataset by Olist*, Kaggle |
| Licencia | CC BY-NC-SA 4.0 |
| Fichero usado | `olist_orders_dataset.csv` (99.441 pedidos), SHA-256 `8df58ef3…9ecf` |
| Período del archivo | Compras del 2016-09-04 al 2018-10-17; 774 días, 140 sin registros |
| Serie construida | Pedidos creados por día calendario, cualquier estado |
| Ventana utilizada | 2017-01-05 a 2018-08-18: 591 días, 97.687 pedidos, ningún día a cero |
| Partición | 8 orígenes de desarrollo (224 predicciones) + 28 días reservados; calibración sobre 6 orígenes de 90 días |

La ventana se obtiene por regla y no por fechas escritas a mano: se descartan los huecos de cobertura de 2016 y de
comienzos de 2017, y el descenso final del archivo a partir del 2018-08-19 (§2.4.2).


#### Fashion-MNIST

| | |
|---|---|
| Origen | Zalando Research (2017). Xiao, H., Rasul, K. y Vollgraf, R. *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*. arXiv:1708.07747 |
| Licencia | MIT |
| Contenido | 70 000 imágenes de productos del catálogo de Zalando: 60 000 de entrenamiento y 10 000 de test |
| Formato | 28 × 28 px, escala de grises (0–255), producto claro y centrado sobre fondo negro |
| Clases | 10, equilibradas (7 000 imágenes cada una) |
| Obtención | Descarga automática con `torchvision.datasets.FashionMNIST` en `data/fashion_mnist/` (~30 MB, excluido de git) |
| Uso en el proyecto | Componente 3: 54 000 entrenamiento / 6 000 validación (estratificada) / 10 000 test |

Cada imagen se creó recortando la foto original del producto, escalando su lado mayor a 28 px y centrándola; el
preprocesado del backend reproduce ese proceso con las fotos que suben los usuarios (§2.4.3).

#### Grocery Store Dataset

| | |
|---|---|
| Origen | Klasson, M., Zhang, C. y Kjellström, H. (2019). *A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels*. WACV 2019. [Repositorio](https://github.com/marcusklasson/GroceryStoreDataset), revisión `fc80ba9` |
| Licencia | MIT (el repositorio pide citar el artículo) |
| Contenido | 5.421 fotos naturales tomadas con móvil en supermercados (2.640 de entrenamiento, 296 de validación y 2.485 de test), en 81 clases finas y 43 gruesas |
| Formato | JPEG RGB de 348 × 348, 348 × 464 o 464 × 348 px |
| Subconjunto usado | 8 clases gruesas de frutas y verduras: 914 entrenamiento / 80 validación / 868 test (sin sandía ni camote) |
| Obtención | ZIP de 123,5 MB verificado por tamaño y SHA-256 contra `docs/smartretail/sources.json`; se guarda en `data/smartretail/fuentes/`, fuera de Git |
| Pesos iniciales | MobileNetV2 `IMAGENET1K_V2` de torchvision (14,3 MB), también verificados por huella |

Solo se versionan en Git seis fotos del test oficial, como ejemplos de la interfaz, con su licencia
(`frontend/public/ejemplos-frescos/LICENSE`).

## 3. Público objetivo

El público principal son los **equipos de operaciones, catálogo y experiencia del cliente de empresas de comercio
electrónico y marketplaces**. La interfaz permite consultar los módulos sin conocimientos de programación;
interpretar las métricas y decidir qué acción tomar sigue siendo responsabilidad del usuario.

| Público | Uso previsto | Condición o límite |
|---|---|---|
| Marketplaces y comercios electrónicos | Revisar cargas de trabajo, sugerir categorías y priorizar problemas que aparecen en reseñas. | Deben validar los modelos con datos propios antes de aplicarlos a la operación actual. |
| Operadores logísticos | Evaluar escenarios de capacidad y contrastar tiempos estimados según pedido y trayecto. | ETA no es un compromiso de entrega y el pronóstico de la demo parte de datos de 2018. |
| Vendedores y pymes | Revisar categorías de prendas y resumir sus propios comentarios pegando texto. | La clasificación cubre diez categorías; el módulo de segmentos describe los vendedores de Olist. |
| Universidades, centros de investigación y entidades públicas | Usar el prototipo para docencia o análisis exploratorio del caso brasileño. | Los datos no representan todo el comercio electrónico ni sustentan por sí solos decisiones de política pública. |

El prototipo no está dirigido principalmente al comprador final: no hace seguimiento de pedidos en tiempo real
ni se integra con tiendas o transportistas.

## 4. Ventajas frente a otros softwares existentes

La ventaja de CommerceAI es **reunir tareas distintas en una interfaz y hacer visibles sus límites**,
no superar a todos los productos especializados. La siguiente comparación es funcional; no se realizó una
prueba directa de rendimiento, coste o precisión contra productos comerciales.

| Alternativa | Ventaja concreta de CommerceAI en el escenario del proyecto | Qué no sustituye |
|---|---|---|
| Hojas de cálculo (p. ej., Excel) para reportes de pedidos | Integra el pronóstico con calendario, la banda diaria y los segmentos sin que el usuario reproduzca los scripts ni combine tablas manualmente en cada consulta. | La flexibilidad de una hoja para resolver consultas puntuales o trabajar con archivos propios. |
| Paneles de tienda (p. ej., Shopify Analytics) para seguimiento de ventas | En el mismo entorno de demostración, combina predicción de entrega, segmentación de vendedores, sugerencia visual y extracción de citas de reseñas. | La conexión de un panel nativo con ventas, clientes y eventos de una tienda activa. |
| APIs generalistas de etiquetado visual (p. ej., Cloud Vision) | Propone clases específicas del catálogo de ropa del prototipo y muestra tres opciones con aviso de baja confianza, usando inferencia local sin invocar una API externa. | La cobertura de objetos de propósito general; tampoco se ha probado que su precisión sea mayor sobre fotos comerciales. |

Además, el código versionado y los manifiestos permiten rastrear qué método y artefacto sustentan los resultados.
El resumen extractivo muestra citas en el idioma original, lo que permite contrastarlas con las reseñas
en lugar de depender solo de una interpretación generada. Las comparaciones cuantitativas válidas son las
de cada evaluación: por ejemplo, el resumen mejoró la cobertura temática frente a TextRank clásico
(73,6 % frente a 60,4 % en 120 grupos), mientras que en demanda la media histórica por día de la semana
superó a SARIMAX en los ocho orígenes de desarrollo tomados en conjunto. No hay evidencia de superioridad
general ni de ahorro operativo medido.

## 5. Estado del avance y trabajo futuro

Las cinco capacidades del enunciado están implementadas en la interfaz. La
[auditoría de activación](auditoria_final_modulos.md#verificación-final) documenta la ejecución de los
flujos con datos y artefactos de la demo: **178 pruebas de Python y 53 subpruebas**, compilación de
frontend y **108 pruebas de Playwright** aprobadas. Es evidencia de integración en el entorno auditado,
no de fiabilidad en producción ni de corrección sobre cualquier entrada.

| Módulo | Evidencia para el informe y la exposición |
|---|---|
| Tiempo de entrega | [Predicción con fecha](evidencia_tiempo_entrega/prediccion-con-fecha-escritorio.png) y [evaluación retrospectiva](evaluacion_tiempo_entrega.md). |
| Demanda | [Gráfico y tabla de la banda](evidencia_demanda/banda-y-tabla-escritorio.png) (captura de referencia) y [métricas del modelo de la demo](demanda_metricas.json). |
| Imágenes | Actual: [sugerencia con foto de ejemplo](evidencia_catalogacion_frescos/resultado-ejemplo-escritorio.png), [revisión manual](evidencia_catalogacion_frescos/revision-manual-escritorio.png) y [evaluación](smartretail/catalogacion.md). Histórica: [aviso de revisión](evidencia_clasificacion_productos/baja-confianza-escritorio.png) y [métricas de la CNN](clasificacion_productos_metricas.json). |
| Vendedores | [Perfiles, Silhouette y hashes de los dos artefactos](activacion_vendedores_metricas.json). |
| Texto | [Resumen de texto pegado](evidencia_resumen_resenas/texto-escritorio.png) y [comparación de métodos](evaluacion_resumen.md). |

Antes de la entrega conviene agregar los datos de portada del equipo, obtener una captura de la
segmentación con los artefactos verificados y repetir la demo en el equipo de exposición. Para pasar
del prototipo a un piloto real, las prioridades son evaluar ETA con datos nuevos y entregas largas,
probar el promedio por día de semana con bandas sobre demanda reciente, evaluar la CNN con fotos reales
de catálogo, medir la estabilidad de los segmentos en otro período y revisar los resúmenes con usuarios.
